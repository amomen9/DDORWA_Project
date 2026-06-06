"""
Helper_parallel.py - Cross-setting parallel execution engine.

Contents
--------
_run_pending_parallel - Run all pending (setting × rep) tasks in one pool,
                        merging per-rep tqdm bars under a rendering cap.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager
from typing import Any

import numpy as np
from tqdm import tqdm


def _run_pending_parallel(
    env,
    pending_settings,
    n_repetitions,
    n_timesteps,
    eval_interval,
    max_episode_length,
    base_seed,
    setting_results: list[
        tuple[np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None
    ],
    use_saved_disk_networks_checkpoints: bool = False,
    skip_selection_hyperparameter_match: bool = False,
    match_training_matrices: bool = True,
):
    """Run all pending (setting × rep) tasks in a single flat ProcessPoolExecutor.

    pending_settings: list of (global_idx, job)
    Fills setting_results[global_idx] = (lc_mean, lc_std, timesteps) for each entry.
    Progress bars mirror the current per-rep format; a (S{n}) suffix is added when
    more than one setting is running simultaneously.
    """
    from .Library_experiment_orchestrator import _run_single_repetition

    total_tasks = len(pending_settings) * n_repetitions
    multi = len(pending_settings) > 1

    with Manager() as mgr:
        step_counters = {}
        for sp, (_, job) in enumerate(pending_settings):
            for r in range(n_repetitions):
                step_counters[(sp, r)] = mgr.Value("i", 0)

        available_workers = max(1, (os.cpu_count() or 1) - 2)
        worker_cap = max(1, int(os.environ.get("TSP_MAX_PARALLEL_WORKERS", 4)))
        max_workers = min(total_tasks, available_workers, worker_cap)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for sp, (_, job) in enumerate(pending_settings):
                kw: dict[str, Any] = dict(job["kwargs"])
                for r in range(n_repetitions):
                    run_seed = base_seed + r
                    future = executor.submit(
                        _run_single_repetition,
                        env=env,
                        policy_based_method=str(job["method"]).lower(),
                        actor_hidden_nn=kw["actor_hidden_nn"],
                        critic_hidden_nn=kw.get("critic_hidden_nn", np.array([64, 64])),
                        actor_lr=kw["actor_lr"],
                        critic_lr=kw.get("critic_lr", 0.001),
                        gamma=kw["gamma"],
                        max_episode_length=max_episode_length,
                        n_timesteps=n_timesteps,
                        eval_interval=eval_interval,
                        run_seed=run_seed,
                        rep_index=r,
                        n_repetitions=n_repetitions,
                        enable_progress_bar=False,
                        shared_step_counter=step_counters[(sp, r)],
                        TN_step=int(kw.get("TN_step", 10)),
                        alpha=float(kw.get("alpha", 0.2)),
                        alpha_lr=float(kw.get("alpha_lr", 0.001)),
                        auto_tune_alpha=bool(kw.get("auto_tune_alpha", True)),
                        target_entropy_ratio=float(kw.get("target_entropy_ratio", 0.98)),
                        tau=float(kw.get("tau", 0.005)),
                        gae_lambda=float(kw.get("gae_lambda", 0.95)),
                        clip_epsilon=float(kw.get("clip_epsilon", 0.2)),
                        n_epochs=int(kw.get("n_epochs", 4)),
                        entropy_coef=float(kw.get("entropy_coef", 0.01)),
                        value_coef=float(kw.get("value_coef", 0.5)),
                        full_episode_updates=bool(kw.get("full_episode_updates", True)),
                        rollout_steps=int(kw.get("rollout_steps", 2048)),
                        checkpoint_suffix=f"S{sp + 1}",
                        use_saved_disk_networks_checkpoints=use_saved_disk_networks_checkpoints,
                        skip_selection_hyperparameter_match=skip_selection_hyperparameter_match,
                        match_training_matrices=match_training_matrices,
                    )
                    futures[future] = (sp, r)

            max_physical_bars = int(os.environ.get("TQDM_MAX_BARS", 11))
            n_sp = max(1, len(pending_settings))
            slots_per_sp = max(1, max_physical_bars // n_sp)
            chunk_size = (n_repetitions + slots_per_sp - 1) // slots_per_sp

            pbars = {}
            rep_to_pbar = {}
            rep_group_size = {}
            group_progress = {}
            last_seen = {}

            physical_position = 0
            for sp, (_, job) in enumerate(pending_settings):
                m = str(job["method"]).upper()
                suffix = f" (S{sp + 1})" if multi else ""

                n_groups = (n_repetitions + chunk_size - 1) // chunk_size
                for group_idx in range(n_groups):
                    start_r = group_idx * chunk_size
                    if start_r >= n_repetitions:
                        break
                    end_r = min(n_repetitions, start_r + chunk_size)

                    reps = list(range(start_r, end_r))
                    group_size = len(reps)

                    reps_text = ",".join(str(i + 1) for i in reps)
                    if group_size > 6:
                        reps_text = f"{reps[0] + 1},{reps[1] + 1},...,{reps[-1] + 1}"

                    pb = tqdm(
                        total=n_timesteps,
                        desc=f"{m} Rep {reps_text}/{n_repetitions}{suffix}",
                        unit="step",
                        position=physical_position,
                        leave=True,
                        dynamic_ncols=True,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                    )
                    pbars[(sp, group_idx)] = pb
                    rep_group_size[(sp, group_idx)] = group_size
                    group_progress[(sp, group_idx)] = 0.0

                    for r in reps:
                        rep_to_pbar[(sp, r)] = (sp, group_idx)
                        last_seen[(sp, r)] = 0

                    physical_position += 1

            rep_results = {}
            done = set()
            try:
                while len(done) < total_tasks:
                    for (sp, r), sc in step_counters.items():
                        cur = sc.value
                        prev = last_seen.get((sp, r), 0)
                        delta = cur - prev
                        if delta > 0:
                            pkey = rep_to_pbar[(sp, r)]
                            group_size = rep_group_size[pkey]
                            group_progress[pkey] += delta / float(group_size)
                            whole_steps = int(group_progress[pkey])
                            if whole_steps > 0:
                                pbars[pkey].update(whole_steps)
                                group_progress[pkey] -= whole_steps
                            last_seen[(sp, r)] = cur

                    for f in list(futures):
                        if f not in done and f.done():
                            done.add(f)
                            sp, r = futures[f]
                            rep_results[(sp, r)] = f.result()

                            pkey = rep_to_pbar[(sp, r)]
                            group_size = rep_group_size[pkey]
                            prev = last_seen.get((sp, r), 0)
                            remaining = n_timesteps - prev
                            if remaining > 0:
                                group_progress[pkey] += remaining / float(group_size)
                                whole_steps = int(group_progress[pkey])
                                if whole_steps > 0:
                                    pbars[pkey].update(whole_steps)
                                    group_progress[pkey] -= whole_steps
                                last_seen[(sp, r)] = n_timesteps

                    time.sleep(0.25)
            finally:
                for pb in pbars.values():
                    pb.close()
                print()

    for sp, (global_idx, _) in enumerate(pending_settings):
        returns_list = [
            np.asarray(rep_results[(sp, r)][0], dtype=np.float32)
            for r in range(n_repetitions)
        ]
        ts = np.asarray(rep_results[(sp, 0)][1], dtype=np.int32)
        raw_returns = np.asarray(returns_list, dtype=np.float32)

        lc_mean = np.mean(raw_returns, axis=0)
        lc_std = (
            np.std(raw_returns, axis=0, ddof=1)
            if len(returns_list) > 1
            else np.zeros_like(lc_mean)
        )
        setting_results[global_idx] = (lc_mean, lc_std, ts, raw_returns)
