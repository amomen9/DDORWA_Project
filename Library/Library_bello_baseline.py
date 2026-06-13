"""
Library_bello_baseline.py - run the TSP-DRL_Bello Pointer Network as a baseline.

When ``global_config['baseline_model'] == 'Bello'`` the orchestrator calls
:func:`run_bello_baseline`, which trains the (re-architected) Bello actor/critic
on the *same* fixed ``duration_matrix`` instance the RL agents see, under the
main-repo standards (``eval_interval``, ``n_timesteps``, ``n_repetitions``,
``max_episode_length``, ``base_seed``), and returns a learning curve in the same
``(lc_mean, lc_std, timesteps, raw_returns)`` shape so it can be drawn as the
benchmark curve.

Design (matches the agreed plan)
--------------------------------
* **Immutable hyperparameters.** Bello's hyperparameters are exactly the
  defaults baked into the submodule's ``config.py`` (mirrored in
  :data:`BELLO_IMMUTABLE_HP`); only the *data* (the instance matrix) and the
  per-city ``input_dim`` (``2*n``) change.
* **Matrix learning.** Each repetition trains on the fixed instance using the
  submodule's matrix API (``set_duration_matrix`` / ``stack_matrix_nodes`` /
  ``stack_l_matrix``): a directed tour cost on ``duration_matrix``. For a
  symmetric matrix this reduces to the original Euclidean objective.
* **Curve.** Bello's own training budget (``steps`` gradient updates) is mapped
  onto the shared env-step x-grid ``[eval_interval, .., n_timesteps]``: at grid
  point ``p`` the model has done ``round(steps * x_p / n_timesteps)`` updates.
  The curve value is the (negated) mean tour cost over that segment's batches -
  i.e. Bello's reported "average distance", in the RL return convention.
* **Disk reuse.** Results are saved to / loaded from ``data sheets/BELLO.xlsx``
  with the *same* rules as the other algorithms (project-config + instance-matrix
  hash + per-sheet hyperparameters). ``use_existing_disk_data`` is *forced True*
  for Bello: a matching workbook short-circuits retraining. Per-rep actors are
  checkpointed to ``Checkpoints/TSP/BELLO/`` with an instance-hash sidecar.
* **Plot.** After training, the best tour found is plotted on 2-D coordinates
  reconstructed from the instance via the route-preserving symmetrisation +
  classical MDS embedding in :mod:`Library_bello_plot`.
"""

import os
import sys

import numpy as np
import torch


# Bello hyperparameters, mirroring the submodule ``config.py`` argparser
# defaults. These are immutable: the baseline must run with the standards set
# inside the Bello repo, not the main project's RL hyperparameters.
BELLO_IMMUTABLE_HP = {
    "batch": 512,
    "steps": 15000,
    "embed": 128,
    "hidden": 128,
    "clip_logits": 10,
    "softmax_T": 1.0,
    "optim": "Adam",
    "init_min": -0.08,
    "init_max": 0.08,
    "n_glimpse": 1,
    "n_process": 3,
    "decode_type": "sampling",
    "lr": 1e-3,
    "is_lr_decay": True,
    "lr_decay": 0.96,
    "lr_decay_step": 5000,
}

_BELLO_ALGO = "BELLO"


def _bello_repo_dir() -> str:
    """Absolute path to the TSP-DRL_Bello submodule (sibling of ``Library/``)."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TSP-DRL_Bello")


def _import_bello():
    """Import the submodule's ``config`` / ``actor`` / ``critic`` / ``env``.

    The submodule uses bare intra-package imports (``from config import ...``),
    so its directory must be on ``sys.path``. The module names don't collide
    with the main project's modules.
    """
    repo = _bello_repo_dir()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import config as bello_config  # type: ignore
    import actor as bello_actor    # type: ignore
    import critic as bello_critic  # type: ignore
    import env as bello_env        # type: ignore
    return bello_config, bello_actor, bello_critic, bello_env


def _build_bello_cfg(bello_config, n_cities: int):
    """Construct a Bello ``Config`` for the fixed instance with immutable HP."""
    model_dir = os.path.join("Checkpoints", "TSP", _BELLO_ALGO) + os.sep
    kwargs = dict(BELLO_IMMUTABLE_HP)
    kwargs.update(
        mode="train",
        city_t=int(n_cities),
        input_dim=2 * int(n_cities),  # outgoing row + incoming column per city
        # dirs are created by Config.__init__; point the unused logger/pkl dirs
        # at the checkpoint dir so no stray ./Csv ./Pkl folders are created.
        log_dir=model_dir,
        model_dir=model_dir,
        pkl_dir=model_dir,
        cuda_dv="0",
        islogger=False,
        issaver=False,
        log_step=10,
        seed=1,
        alpha=0.99,
        act_model_path=None,
    )
    return bello_config.Config(**kwargs)


def _bello_hyperparams_for_disk(*, n_repetitions, n_timesteps, eval_interval, max_episode_length):
    """The hyperparameter columns recorded in BELLO.xlsx and used for matching.
    Combines the main-repo standards with Bello's immutable hyperparameters."""
    hp = {
        "n_repetitions": int(n_repetitions),
        "n_timesteps": int(n_timesteps),
        "eval_interval": int(eval_interval),
        "max_episode_length": int(max_episode_length),
    }
    for key, value in BELLO_IMMUTABLE_HP.items():
        hp[key] = value
    return hp


def _grid_timesteps(n_timesteps: int, eval_interval: int) -> np.ndarray:
    """Shared env-step x-grid used by every learning curve in the project."""
    P = max(1, int(n_timesteps) // int(eval_interval))
    return (np.arange(1, P + 1, dtype=np.int64) * int(eval_interval)).astype(np.int32)


def _train_one_rep(*, bello_actor, bello_critic, bello_env, cfg, duration_matrix,
                   timesteps_grid, n_timesteps, seed, device, rep_index, n_repetitions):
    """Train one Bello actor/critic on the fixed instance and return its curve.

    Returns ``(curve, best_tour, best_cost, actor)`` where ``curve`` is the
    per-grid-point return (negated mean tour cost), ``best_tour`` is the lowest
    directed-cost tour seen during training (on the un-normalised matrix)."""
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(int(seed))

    benv = bello_env.Env_tsp(cfg)
    benv.set_duration_matrix(duration_matrix)

    act = bello_actor.PtrNet1(cfg).to(device)
    cri = bello_critic.PtrNet2(cfg).to(device)
    act_opt = optim.Adam(act.parameters(), lr=cfg.lr)
    cri_opt = optim.Adam(cri.parameters(), lr=cfg.lr)
    act_sched = cri_sched = None
    if cfg.is_lr_decay:
        act_sched = optim.lr_scheduler.StepLR(act_opt, step_size=int(cfg.lr_decay_step), gamma=cfg.lr_decay)
        cri_sched = optim.lr_scheduler.StepLR(cri_opt, step_size=int(cfg.lr_decay_step), gamma=cfg.lr_decay)
    mse = nn.MSELoss()

    # The fixed instance, repeated into a training batch. Sampling (decode_type)
    # supplies the per-step tour diversity that drives the policy gradient.
    inputs = benv.stack_matrix_nodes(int(cfg.batch)).to(device)

    P = int(len(timesteps_grid))
    total_steps = int(cfg.steps)
    targets = [int(round(total_steps * (p + 1) / P)) for p in range(P)]

    curve = np.empty(P, dtype=np.float32)
    best_cost = float("inf")
    best_tour = None
    done = 0
    for p in range(P):
        seg_costs = []
        while done < targets[p]:
            pred_tour, ll = act(inputs, device)
            real_l = benv.stack_l_matrix(pred_tour)            # (batch,) directed cost on D
            pred_l = cri(inputs, device)                       # (batch,) state-value
            cri_loss = mse(pred_l, real_l.detach())
            cri_opt.zero_grad(); cri_loss.backward()
            nn.utils.clip_grad_norm_(cri.parameters(), max_norm=1.0, norm_type=2)
            cri_opt.step()
            adv = real_l.detach() - pred_l.detach()
            act_loss = (adv * ll).mean()
            act_opt.zero_grad(); act_loss.backward()
            nn.utils.clip_grad_norm_(act.parameters(), max_norm=1.0, norm_type=2)
            act_opt.step()
            if cfg.is_lr_decay:
                act_sched.step(); cri_sched.step()

            seg_costs.append(float(real_l.mean().item()))
            step_min_idx = int(real_l.argmin().item())
            step_min = float(real_l[step_min_idx].item())
            if step_min < best_cost:
                best_cost = step_min
                best_tour = [int(c) for c in pred_tour[step_min_idx].tolist()]
            done += 1

        if seg_costs:
            mean_cost = float(np.mean(seg_costs))
        else:
            # total_steps < P: no training this segment, sample the current model.
            with torch.no_grad():
                pt, _ = act(inputs, device)
                rl = benv.stack_l_matrix(pt)
                mean_cost = float(rl.mean().item())
                mi = int(rl.argmin().item())
                if float(rl[mi].item()) < best_cost:
                    best_cost = float(rl[mi].item())
                    best_tour = [int(c) for c in pt[mi].tolist()]
        curve[p] = -mean_cost  # RL return convention: higher (less negative) is better

    print(f"  [BELLO] rep {rep_index + 1}/{n_repetitions}: best tour cost {best_cost:.4f}")
    return curve, best_tour, best_cost, act


def _save_bello_checkpoint(*, actor, cfg, n_cities, rep_index, metadata_base, instance_hash, instance_text):
    """Persist one rep's actor with an instance-hash sidecar (same matching
    rules as the other algorithms)."""
    from .Library_checkpointing import tsp_actor_checkpoint_path, save_payload_in_place

    ck = tsp_actor_checkpoint_path(algo_type=_BELLO_ALGO, rep_index=rep_index)
    ck.ensure_dir()
    payload = {
        "state_dict": actor.state_dict(),
        "n_actions": int(n_cities),
        "input_dim": int(2 * n_cities),
        "rep_index": int(rep_index),
        "bello_cfg": {k: v for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool))},
    }
    metadata = dict(metadata_base)
    if instance_hash is not None:
        metadata["instance_matrix_hash"] = instance_hash
        if instance_text is not None:
            metadata["instance_matrices_text"] = instance_text
    save_payload_in_place(payload=payload, checkpoint_path=ck.file_path, metadata=metadata)
    return ck.file_path


def run_bello_baseline(
    *,
    env,
    global_config,
    n_repetitions,
    n_timesteps,
    eval_interval,
    max_episode_length,
    base_seed,
    data_sheets_dir,
    plots_dir,
    format_sheets=False,
    formatted_sheets=False,
    match_training_matrices=True,
    optimum_return=None,
):
    """Load-or-train the Bello baseline on the env's fixed instance.

    Returns ``(lc_mean, lc_std, timesteps, raw_returns)`` (the benchmark curve)
    or ``None`` if the baseline could not be produced.
    """
    from .Helper_excel import _load_results_from_excel, save_algorithm_workbook
    from .Library_env_elements import env_matrices_text_and_hash

    duration_matrix = np.asarray(getattr(env, "duration_matrix"), dtype=float)
    n_cities = int(duration_matrix.shape[0])
    timesteps_grid = _grid_timesteps(n_timesteps, eval_interval)

    bello_hp = _bello_hyperparams_for_disk(
        n_repetitions=n_repetitions,
        n_timesteps=n_timesteps,
        eval_interval=eval_interval,
        max_episode_length=max_episode_length,
    )
    base_filename = _BELLO_ALGO
    excel_path = os.path.join(data_sheets_dir, f"{base_filename}.xlsx")

    # ── Always try disk first (use_existing_disk_data is forced True for Bello) ──
    if os.path.isfile(excel_path):
        try:
            results, mismatches = _load_results_from_excel(
                excel_path, bello_hp, global_config=global_config, formatted_sheets=formatted_sheets
            )
        except Exception as exc:
            print(f"[BELLO] Existing workbook unreadable; retraining. Reason: {exc}")
            results = []
        if results:
            entry = results[0]
            print(f"[BELLO] Loaded baseline curve from {excel_path} (instance/standards match).")
            raw = entry.get("raw_returns")
            lc = np.asarray(entry["learning_curve"], dtype=np.float32)
            lc_std = np.asarray(entry["learning_curve_std"], dtype=np.float32)
            ts = np.asarray(entry["timesteps"], dtype=np.int32)
            if raw is not None:
                return lc, lc_std, ts, np.asarray(raw, dtype=np.float32)
            return lc, lc_std, ts, None
        print("[BELLO] No matching baseline on disk (different instance/standards). Training Bello.")
    else:
        print("[BELLO] No saved baseline workbook found. Training Bello.")

    # ── Train ────────────────────────────────────────────────────────────────
    bello_config, bello_actor, bello_critic, bello_env = _import_bello()
    cfg = _build_bello_cfg(bello_config, n_cities)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(
        f"[BELLO] Training Pointer Network baseline on the {n_cities}-city instance "
        f"({n_repetitions} rep(s), {int(cfg.steps)} grad steps/rep, batch {int(cfg.batch)}, device {device})."
    )

    instance_text, instance_hash = (None, None)
    if match_training_matrices:
        instance_text, instance_hash = env_matrices_text_and_hash(env)
    metadata_base = {
        "algo_type": _BELLO_ALGO,
        "component": "Actor",
        "n_actions": n_cities,
        "input_dim": 2 * n_cities,
        "n_timesteps": int(n_timesteps),
        "eval_interval": int(eval_interval),
        **{k: BELLO_IMMUTABLE_HP[k] for k in ("lr", "embed", "hidden", "clip_logits", "decode_type")},
    }

    rep_curves = []
    overall_best_cost = float("inf")
    overall_best_tour = None
    for rep in range(int(n_repetitions)):
        curve, best_tour, best_cost, actor = _train_one_rep(
            bello_actor=bello_actor,
            bello_critic=bello_critic,
            bello_env=bello_env,
            cfg=cfg,
            duration_matrix=duration_matrix,
            timesteps_grid=timesteps_grid,
            n_timesteps=n_timesteps,
            seed=int(base_seed) + rep,
            device=device,
            rep_index=rep,
            n_repetitions=int(n_repetitions),
        )
        rep_curves.append(curve)
        if best_tour is not None and best_cost < overall_best_cost:
            overall_best_cost = best_cost
            overall_best_tour = best_tour
        try:
            _save_bello_checkpoint(
                actor=actor, cfg=cfg, n_cities=n_cities, rep_index=rep,
                metadata_base=metadata_base, instance_hash=instance_hash, instance_text=instance_text,
            )
        except Exception as exc:
            print(f"[BELLO] Could not save rep {rep} checkpoint: {exc}")

    raw_returns = np.asarray(rep_curves, dtype=np.float32)             # (N, P)
    lc_mean = raw_returns.mean(axis=0).astype(np.float32)
    lc_std = (
        raw_returns.std(axis=0, ddof=1).astype(np.float32)
        if raw_returns.shape[0] > 1
        else np.zeros_like(lc_mean)
    )
    result_tuple = (lc_mean, lc_std, timesteps_grid, raw_returns)

    # ── Save to disk with the same rules as the other algorithms ──────────────
    bello_job = {
        "curve_label": "Bello baseline",
        "method": "bello",
        "hyperparams": bello_hp,
    }
    try:
        save_algorithm_workbook(
            data_sheets_dir, base_filename, _BELLO_ALGO, [bello_job], [result_tuple],
            global_config=global_config, algo_config=bello_hp, format_sheets=format_sheets,
        )
    except Exception as exc:
        print(f"[BELLO] Failed to save baseline workbook: {exc}")

    # ── Post-training plot on reconstructed coordinates ───────────────────────
    if overall_best_tour is not None:
        try:
            from .Library_bello_plot import plot_route_on_reconstructed_coords

            out_path = plot_route_on_reconstructed_coords(
                duration_matrix=duration_matrix,
                tour=overall_best_tour,
                out_dir=plots_dir,
                filename=f"{_BELLO_ALGO}_route_reconstructed.png",
                seed=int(base_seed),
                title=f"Bello best tour (cost {overall_best_cost:.3f}) on reconstructed coordinates",
            )
            print(f"[BELLO] Saved reconstructed-coordinate route plot to {out_path}")
        except Exception as exc:
            print(f"[BELLO] Could not draw reconstructed-coordinate plot: {exc}")

    return result_tuple
