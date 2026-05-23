"""
Helper_parallel.py - Cross-setting parallel execution engine.

Contents
--------
_dqn_job_kwargs_to_trial_common - Map DQN job kwargs to run_dqn_trial_returns args.
_run_dqn_one_rep                - Run one DQN repetition (pickle-safe).
_run_pending_parallel           - Run all pending (setting × rep) tasks in one pool,
                                  merging per-rep tqdm bars under a rendering cap.
_run_dqn_repetitions            - Run n DQN repetitions via assignment2_repo and
                                  return (mean, std, timesteps).
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from typing import Any

import numpy as np
from tqdm import tqdm


def _dqn_job_kwargs_to_trial_common(job_kwargs: dict[str, Any], eval_interval: int) -> dict[str, Any]:
    """Map a DQN job's kwargs dict to the run_dqn_trial_returns keyword arguments."""
    kw: dict[str, Any] = dict(job_kwargs)
    exploration_method = kw.get("exploration_method", "egreedy")
    trial_common: dict[str, Any] = dict(
        n_env_steps=int(kw["n_timesteps"]),
        max_episode_length=int(kw["max_episode_length"]),
        learning_rate=float(kw["learning_rate"]),
        nn_hidden_layer_widths=np.asarray(kw["nn_hidden_layer_widths"], dtype=np.int32),
        discount_factor=float(kw["gamma"]),
        target_network_step=int(kw["TN_step"]),
        target_network_active=bool(kw["target_network_active"]),
        n_returns_interval=eval_interval,
        exploration_method="epsilon_greedy" if exploration_method == "egreedy" else exploration_method,
        epsilon_start=kw.get("epsilon_start"),
        epsilon_end=kw.get("epsilon_end"),
        epsilon_decay=float(kw.get("epsilon_decay", 1.0)),
        epsilon_decay_interval=int(kw.get("epsilon_decay_interval", 1)),
        softmax_temp=kw.get("softmax_temp"),
        er_active=bool(kw.get("er_active", False)),
        er_replay_buffer_size=int(kw.get("er_replay_buffer_size", 10000)),
        er_batch_size=int(kw.get("er_batch_size", 64)),
        er_min_replay_size=int(kw.get("er_min_replay_size", 100)),
        er_sample_train_frequency=int(kw.get("er_sample_train_frequency", 1)),
        er_replay_ratio=float(kw.get("er_replay_ratio", 1.0)),
        emit_trial_header=False,
    )
    return trial_common


def _run_dqn_one_rep(trial_common: dict[str, Any], run_seed: int, rep_index: int, n_repetitions: int):
    """Run one DQN repetition. Pickle-safe for ProcessPoolExecutor."""
    from CartPole_PolicyBased.assignment2_repo.DQN import run_dqn_trial_returns
    return run_dqn_trial_returns(
        seed=run_seed,
        trial_run_index=rep_index + 1,
        total_trial_runs=n_repetitions,
        enable_progress_bar=False,
        **trial_common,
    )


def _run_pending_parallel(env, pending_settings, n_repetitions, n_timesteps, eval_interval,
                          max_episode_length, base_seed,
    setting_results: list[
        tuple[np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None
    ],
                          tsp_matrix=None):
    """Run all pending (setting × rep) tasks in a single flat ProcessPoolExecutor.

    pending_settings: list of (global_idx, job)
    Fills setting_results[global_idx] = (lc_mean, lc_std, timesteps) for each entry.
    Progress bars mirror the current per-rep format; a (S{n}) suffix is added when
    more than one setting is running simultaneously.
    """
    from .Library_experiments import _run_single_repetition

    total_tasks = len(pending_settings) * n_repetitions
    multi = len(pending_settings) > 1

    with Manager() as mgr:
        step_counters = {}
        for sp, (_, job) in enumerate(pending_settings):
            if job["method"] != "dqn":
                for r in range(n_repetitions):
                    step_counters[(sp, r)] = mgr.Value('i', 0)

        available_workers = max(1, (os.cpu_count() or 1) - 2)
        max_workers = min(total_tasks, available_workers)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for sp, (_, job) in enumerate(pending_settings):
                method = job["method"]
                kw: dict[str, Any] = dict(job["kwargs"])
                for r in range(n_repetitions):
                    run_seed = base_seed + r
                    if method == "dqn":
                        trial_common = _dqn_job_kwargs_to_trial_common(kw, eval_interval)
                        future = executor.submit(
                            _run_dqn_one_rep,
                            trial_common=trial_common,
                            run_seed=run_seed,
                            rep_index=r,
                            n_repetitions=n_repetitions,
                        )
                    else:
                        future = executor.submit(
                            _run_single_repetition,
                            env=env,
                            policy_based_method=method,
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
                        )
                    futures[future] = (sp, r)

            # ── tqdm rendering cap: merge logical per-rep bars into fewer "physical" bars ──
            # tqdm renders one terminal/Jupyter line per distinct `position`.
            # Your run creates one bar per logical (setting, rep), which can exceed what the
            # terminal/notebook can reliably display at once.
            # We keep the actual parallel work unchanged, but we merge progress reports:
            # - Each physical bar represents a chunk of reps for a single setting (sp).
            # - To keep the bar comparable to a single rep, we scale updates by 1/chunk_size,
            #   so when chunk_size=2, the physical bar advances ~2x more slowly than the sum
            #   of two individual bars would.
            max_physical_bars = int(os.environ.get("TQDM_MAX_BARS", 11))
            n_sp = max(1, len(pending_settings))
            slots_per_sp = max(1, max_physical_bars // n_sp)
            chunk_size = (n_repetitions + slots_per_sp - 1) // slots_per_sp  # ceil

            pbars = {}  # (sp, group_idx) -> tqdm
            rep_to_pbar = {}  # (sp, r) -> (sp, group_idx)
            rep_group_size = {}  # (sp, group_idx) -> chunk_size_for_that_group
            last_seen = {}  # (sp, r) -> last step value we integrated

            physical_position = 0
            for sp, (_, job) in enumerate(pending_settings):
                m = job["method"].upper()
                suffix = f" (S{sp + 1})" if multi else ""

                n_groups = (n_repetitions + chunk_size - 1) // chunk_size
                for group_idx in range(n_groups):
                    start_r = group_idx * chunk_size
                    if start_r >= n_repetitions:
                        break
                    end_r = min(n_repetitions, start_r + chunk_size)

                    reps = list(range(start_r, end_r))
                    group_size = len(reps)

                    # Match the requested intuition: "A2C Rep 1,2,3/5"
                    reps_text = ",".join(str(i + 1) for i in reps)
                    if group_size > 6:
                        reps_text = f"{reps[0] + 1},{reps[1] + 1},...,{reps[-1] + 1}"

                    pb = tqdm(
                        total=n_timesteps,
                        desc=f"{m} Rep {reps_text}/{n_repetitions}{suffix}",
                        unit="step",
                        position=physical_position,
                        leave=False,
                        dynamic_ncols=True,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                    )
                    pbars[(sp, group_idx)] = pb
                    rep_group_size[(sp, group_idx)] = group_size

                    for r in reps:
                        rep_to_pbar[(sp, r)] = (sp, group_idx)
                        last_seen[(sp, r)] = 0

                    physical_position += 1

            rep_results = {}
            done = set()
            try:
                while len(done) < total_tasks:
                    # Integrate incremental progress from the shared step counters
                    for (sp, r), sc in step_counters.items():
                        cur = sc.value
                        prev = last_seen.get((sp, r), 0)
                        delta = cur - prev
                        if delta > 0:
                            pkey = rep_to_pbar[(sp, r)]
                            group_size = rep_group_size[pkey]
                            pbars[pkey].update(delta / float(group_size))
                            last_seen[(sp, r)] = cur

                    # When a rep finishes, force it to "complete" in the merged bar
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
                                pbars[pkey].update(remaining / float(group_size))
                                last_seen[(sp, r)] = n_timesteps

                    time.sleep(0.25)
            finally:
                for pb in pbars.values():
                    pb.close()
                print()

    for sp, (global_idx, _) in enumerate(pending_settings):
        # returns_list[rep] is the learning curve collected for that repetition.
        returns_list = [
            np.asarray(rep_results[(sp, r)][0], dtype=np.float32)
            for r in range(n_repetitions)
        ]
        # Assume all reps share the same timesteps; take rep 0 as canonical.
        ts = np.asarray(rep_results[(sp, 0)][1], dtype=np.int32)
        raw_returns = np.asarray(returns_list, dtype=np.float32)  # (n_repetitions, n_eval_points)

        lc_mean = np.mean(raw_returns, axis=0)
        lc_std = (
            np.std(raw_returns, axis=0, ddof=1)
            if len(returns_list) > 1
            else np.zeros_like(lc_mean)
        )
        # Store raw per-repetition learning curves as 4th tuple element.
        setting_results[global_idx] = (lc_mean, lc_std, ts, raw_returns)


def _run_dqn_repetitions(job_kwargs: dict[str, Any]):
    """Run n_repetitions of DQN via assignment2_repo and return (mean, std, timesteps).
    Uses ProcessPoolExecutor for parallel trials, matching assignment2_repo pattern."""
    from CartPole_PolicyBased.assignment2_repo.DQN import run_dqn_trial_returns

    kw: dict[str, Any] = dict(job_kwargs)
    n_repetitions = int(kw.pop("n_repetitions"))
    base_seed = int(kw.pop("base_seed", 42))
    n_timesteps = int(kw["n_timesteps"])
    eval_interval = int(kw.pop("eval_interval"))
    exploration_method = kw.pop("exploration_method")

    # Map field names to assignment2_repo DQN API
    trial_common: dict[str, Any] = dict(
        n_env_steps=n_timesteps,
        max_episode_length=int(kw.pop("max_episode_length")),
        learning_rate=float(kw.pop("learning_rate")),
        nn_hidden_layer_widths=np.asarray(kw.pop("nn_hidden_layer_widths"), dtype=np.int32),
        discount_factor=float(kw.pop("gamma")),
        target_network_step=int(kw.pop("TN_step")),
        target_network_active=bool(kw.pop("target_network_active")),
        n_returns_interval=eval_interval,
        exploration_method="epsilon_greedy" if exploration_method == "egreedy" else exploration_method,
        epsilon_start=kw.pop("epsilon_start", None),
        epsilon_end=kw.pop("epsilon_end", None),
        epsilon_decay=float(kw.pop("epsilon_decay", 1.0)),
        epsilon_decay_interval=int(kw.pop("epsilon_decay_interval", 1)),
        softmax_temp=kw.pop("softmax_temp", None),
        er_active=bool(kw.pop("er_active", False)),
        er_replay_buffer_size=int(kw.pop("er_replay_buffer_size", 10000)),
        er_batch_size=int(kw.pop("er_batch_size", 64)),
        er_min_replay_size=int(kw.pop("er_min_replay_size", 100)),
        er_sample_train_frequency=int(kw.pop("er_sample_train_frequency", 1)),
        er_replay_ratio=float(kw.pop("er_replay_ratio", 1.0)),
        enable_progress_bar=True,
        emit_trial_header=False,
    )
    # Remove n_timesteps from remaining kw (already consumed)
    kw.pop("n_timesteps", None)

    rep_outputs: list[tuple[np.ndarray, np.ndarray] | None] = [None for _ in range(n_repetitions)]
    available_workers = max(1, (os.cpu_count() or 1) - 2)
    parallel_workers = max(1, min(n_repetitions, available_workers))

    if parallel_workers > 1 and n_repetitions > 1:
        with ProcessPoolExecutor(max_workers=parallel_workers) as executor:
            future_to_rep = {}
            for rep in range(n_repetitions):
                run_seed = base_seed + rep
                future = executor.submit(
                    run_dqn_trial_returns,
                    seed=run_seed,
                    trial_run_index=rep + 1,
                    total_trial_runs=n_repetitions,
                    progress_bar_position=rep,
                    progress_bar_desc=f"DQN Trial {rep + 1}/{n_repetitions}",
                    **trial_common,
                )
                future_to_rep[future] = rep
            for future in as_completed(future_to_rep):
                rep = future_to_rep[future]
                rep_outputs[rep] = future.result()
    else:
        for rep in range(n_repetitions):
            run_seed = base_seed + rep
            rep_outputs[rep] = run_dqn_trial_returns(
                seed=run_seed,
                trial_run_index=rep + 1,
                total_trial_runs=n_repetitions,
                progress_bar_position=rep,
                progress_bar_desc=f"DQN Trial {rep + 1}/{n_repetitions}",
                **trial_common,
            )

    completed_rep_outputs: list[tuple[np.ndarray, np.ndarray]] = [result for result in rep_outputs if result is not None]

    returns_list = []
    timesteps = None
    for returns, rep_ts in completed_rep_outputs:
        returns_list.append(np.asarray(returns, dtype=np.float32))
        if timesteps is None:
            timesteps = np.asarray(rep_ts, dtype=np.int32)

    all_returns = np.array(returns_list)
    lc_mean = np.mean(all_returns, axis=0)
    lc_std = (np.std(all_returns, axis=0, ddof=1)
              if all_returns.shape[0] > 1 else np.zeros_like(lc_mean))
    return lc_mean, lc_std, timesteps
