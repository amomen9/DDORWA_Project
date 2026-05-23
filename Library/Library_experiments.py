"""
Library_experiments.py - Main experiment orchestrator and per-repetition driver.

Contents
--------
run_selected_experiments - Top-level driver: builds jobs, runs / loads results,
                           saves workbooks, and plots learning curves.
_run_single_repetition   - One TSP training repetition (pickle-safe), dispatched
                           by the parallel pool.
"""
import os
import time
import copy
from datetime import datetime
from typing import cast
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import torch

from .Library_plotting import LearningCurvePlot, TSPAgentPlot
from .Library_networks import trained_nn_policy
from .Library_aggregation import _expand_k_order_configs


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run_selected_experiments(
    experiments,    # list of algorithm names to run, e.g. ["REINFORCE", "AC", "A2C", "SAC", "PPO", "DQN"]. Case-insensitive. Must be one of these six.
    *,
    global_config=None,
    reinforce_config=None,
    ac_config=None,
    a2c_config=None,
    sac_config=None,
    ppo_config=None,
    dqn_config=None,
):
    """Orchestrate training, data loading, and plotting for all selected experiments.

    Parameters
    ----------
    experiments : list[str]
        Algorithm names to run. Supported: "REINFORCE", "AC", "A2C", "SAC", "DQN".
    global_config : dict
        Global/shared parameters (benchmark, plotting, environment, seed).
    reinforce_config : dict or None
        REINFORCE-specific hyperparameters. Required when "REINFORCE" in experiments.
    ac_config : dict or None
        AC-specific hyperparameters. Required when "AC" in experiments.
    a2c_config : dict or None
        A2C-specific hyperparameters. Required when "A2C" in experiments.
    sac_config : dict or None
        SAC-specific hyperparameters. Required when "SAC" in experiments.
    ppo_config : dict or None
        PPO-specific hyperparameters. Required when "PPO" in experiments.
    dqn_config : dict or None
        DQN-specific hyperparameters. Required when "DQN" in experiments.
    """
    # ── Unpack global config ──
    gc = global_config or {}
    env = gc.get("Environment", None)
    benchmark_curve = gc.get("benchmark_curve", 1)
    benchmark_name = gc.get("benchmark_name", "Baseline")
    n_repetitions = int(gc.get("n_repetitions", 5))
    plot_smoothing_window = gc.get("plot_smoothing_window", np.array([1]))
    curve_confidence_interval = gc.get("curve_confidence_interval", 0.6)
    curve_shaded_area_opacity = gc.get("curve_shaded_area_opacity", 0.05)
    plot_trim_margin = float(gc.get("plot_trim_margin", 5.0))
    use_existing_disk_data = gc.get("use_existing_disk_data", True)
    format_sheets = bool(gc.get("format_sheets", False))
    formatted_sheets = bool(gc.get("formatted_sheets", False))
    n_timesteps = int(gc.get("n_timesteps", 100000))
    eval_interval = int(gc.get("eval_interval", 250))
    max_episode_length = int(gc.get("max_episode_length", 500))
    base_seed = int(gc.get("base_seed", 42))
    curve_plot = gc.get("curve_plot", False)
    animation_plot = gc.get("animation_plot", False)
    # Controls whether the plot window is shown *and* whether plt.show blocks execution.
    # Requirement: the block value must be the value of "show_curve_plots".
    show_curve_plots = bool(gc.get("show_curve_plots", curve_plot))
    raw_optimal_plot_value = gc.get("TSP_Optimal_Cost", 0.0)
    optimal_plot_value = None if raw_optimal_plot_value is None else float(raw_optimal_plot_value)
    k_order_aggregation_methods = gc.get("k_order_aggregation_methods", None)

    if env is None:
        print("Env is None")
        raise ValueError("Environment must be provided either as a parameter or via global_config['env'] and cannot be None.")


    assert env is not None, "Environment must be provided either as a parameter or via global_config['env']"

    # Local imports to avoid circular dependency (Helper_* -> Library_experiments -> Helper_*).
    from .Helper_math import _apply_optional_smoothing
    from .Helper_excel import _load_benchmark_curve

    # All learning curves are plotted in *return space* (the natural RL sign):
    # rewards are negative for TSP cost-minimization (reward = -d_ij), so
    # returns and the TSP "optimum" line are negative as well. Positive returns
    # would only show up for genuinely-maximization environments (e.g. CartPole).
    # `optimal_plot_value` is the positive DP optimum cost; the optimum return is
    # its negation, i.e. -optimal_plot_value.
    optimum_return = None if optimal_plot_value is None else -float(optimal_plot_value)

    # Optional: use one of the trained algorithms' output curve as the benchmark
    # instead of reading from the BaselineDataTSP_runN.csv files. When set, the
    # named algorithm is force-included in `experiments` (so its results are
    # available to use as benchmark), and CSV benchmark loading is skipped.
    baseline_model = gc.get("baseline_model", None)
    baseline_algo_upper = str(baseline_model).upper() if baseline_model else None
    if baseline_algo_upper is not None:
        already_listed = {str(e).upper() for e in experiments}
        if baseline_algo_upper not in already_listed:
            experiments = list(experiments) + [baseline_algo_upper]

    start_time = time.perf_counter()
    start_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Policy-based experiment started at: {start_human}\n")
    with open("output.log", "w", encoding="utf-8") as f:
        f.write(f"Start the process at: {start_human}\n")
    print(f"Included experiments: {', '.join(experiments)}\n")

    # Mean stochastic duration matrix across repetitions and policy-based algos.
    # Note: stochastic_duration_matrix depends only on (duration_matrix, uncertainty, run_seed),
    # not on the specific policy method. So averaging over algos adds no extra variation
    # beyond averaging over the n_repetitions different reseed_noise seeds.
    stochastic_duration_matrix_mean = None
    policy_algos = {str(e).upper() for e in experiments if str(e).upper() in {"REINFORCE", "AC", "A2C", "SAC", "PPO"}}
    if policy_algos and hasattr(env, "reseed_noise") and hasattr(env, "stochastic_duration_matrix"):
        acc = None
        for rep in range(n_repetitions):
            run_seed = base_seed + rep
            env.reseed_noise(run_seed)
            mat = np.asarray(env.stochastic_duration_matrix, dtype=np.float32)
            if acc is None:
                acc = np.zeros_like(mat, dtype=np.float64)
            acc += mat.astype(np.float64)
        stochastic_duration_matrix_mean = (acc / float(n_repetitions)).astype(np.float32)

    from .Helper_jobs import (
        _build_a2c_jobs,
        _build_ac_jobs,
        _build_algo_filename,
        _build_dqn_jobs,
        _build_ppo_jobs,
        _build_reinforce_jobs,
        _build_sac_jobs,
    )
    from .Helper_excel import (
        _load_all_excel_curves,
        _load_results_from_excel,
        save_algorithm_workbook,
    )
    from .Helper_parallel import _run_pending_parallel

    # ── Validate parameters ──
    curve_confidence_interval = float(curve_confidence_interval)
    if curve_confidence_interval < 0.0 or curve_confidence_interval >= 1.0:
        raise ValueError("curve_confidence_interval must be in [0, 1).")
    shade_ci = curve_confidence_interval > 0.0
    curve_ci_alpha = 1.0 - curve_confidence_interval if shade_ci else None
    curve_shaded_area_opacity = float(curve_shaded_area_opacity)

    plot_smoothing_windows = np.atleast_1d(np.asarray(plot_smoothing_window, dtype=np.int32))
    if plot_smoothing_windows.size < 1:
        raise ValueError("plot_smoothing_window must contain at least one value.")

    # ── Build setting jobs for each selected algorithm (grouped by algo) ──
    algo_jobs = {}  # algo_upper -> list of setting_jobs
    algo_configs_map = {
        "REINFORCE": reinforce_config,
        "AC": ac_config,
        "A2C": a2c_config,
        "SAC": sac_config,
        "PPO": ppo_config,
        "DQN": dqn_config,
    }
    all_setting_jobs = []
    for algo in experiments:
        algo_upper = algo.upper()
        jobs = []
        if algo_upper == "REINFORCE":
            if reinforce_config is None:
                raise ValueError("reinforce_config dict is required when REINFORCE is included.")
            jobs = _build_reinforce_jobs(
                algo_config=reinforce_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "AC":
            if ac_config is None:
                raise ValueError("ac_config dict is required when AC is included.")
            jobs = _build_ac_jobs(
                algo_config=ac_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "A2C":
            if a2c_config is None:
                raise ValueError("a2c_config dict is required when A2C is included.")
            jobs = _build_a2c_jobs(
                algo_config=a2c_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "SAC":
            if sac_config is None:
                raise ValueError("sac_config dict is required when SAC is included.")
            jobs = _build_sac_jobs(
                algo_config=sac_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "PPO":
            if ppo_config is None:
                raise ValueError("ppo_config dict is required when PPO is included.")
            jobs = _build_ppo_jobs(
                algo_config=ppo_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "DQN":
            if dqn_config is None:
                raise ValueError("dqn_config dict is required when DQN is included.")
            jobs = _build_dqn_jobs(
                dqn_config=dqn_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo}")
        algo_jobs[algo_upper] = jobs
        all_setting_jobs.extend(jobs)

    # ── Load benchmark ──
    # When `baseline_model` is set, the baseline curve is taken from that
    # algorithm's training result later (after the experiments run); skip
    # the CSV path here and defer benchmark resolution.
    if baseline_algo_upper is None:
        benchmark_steps, benchmark_returns_raw = _load_benchmark_curve(
            benchmark_curve=benchmark_curve,
            project_eval_interval=eval_interval,
            project_n_timesteps=n_timesteps,
            episode_return_column="Episode_Return",
        )
    else:
        benchmark_steps, benchmark_returns_raw = None, None
        # Default the benchmark legend label to the source algorithm if the
        # caller didn't override `benchmark_name` themselves.
        if "benchmark_name" not in gc:
            benchmark_name = f"{baseline_algo_upper} baseline"

    # ── Prepare one plot per smoothing window ──
    title_tag = " + ".join(experiments)

    n_cities = getattr(env, "n_cities", None)
    if n_cities is None:
        n_cities = getattr(env, "n", None)
    if n_cities is None:
        raise AttributeError("Environment must expose 'n_cities' (or 'n') for plot titles.")
    n_cities = int(n_cities)

    plot_configs = []
    for window in plot_smoothing_windows:
        window = int(window)
        is_not_smoothed = window <= 1
        if benchmark_returns_raw is not None:
            benchmark_values = np.asarray(benchmark_returns_raw, dtype=np.float32)
            benchmark_returns = _apply_optional_smoothing(benchmark_values, window)
            if optimum_return is not None:
                # Benchmark cannot exceed the optimum return (best attainable).
                benchmark_returns = np.minimum(benchmark_returns, float(optimum_return))
            pc_benchmark_steps = benchmark_steps
        else:
            benchmark_returns = None
            pc_benchmark_steps = None
        if is_not_smoothed:
            plot_obj = LearningCurvePlot(title=f"{title_tag} for {n_cities} cities - not smoothed plot")
        else:
            plot_obj = LearningCurvePlot(title=f"{title_tag} for {n_cities} cities - smoothed plot")
        plot_configs.append({
            "window": window,
            "is_not_smoothed": is_not_smoothed,
            "plot": plot_obj,
            "benchmark_steps": pc_benchmark_steps,
            "benchmark_returns": benchmark_returns,
            # Tracks ONLY the curves (no optimum-line). Used for margin computation.
            "y_max": float("-inf"),
            "y_min": float("inf"),
        })

    # ── Load existing results or run experiments (per algorithm) ──
    data_sheets_dir = "data sheets"
    os.makedirs(data_sheets_dir, exist_ok=True)

    setting_results: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * len(all_setting_jobs)
    algo_filenames = {}    # algo_upper -> base_filename
    algo_job_offsets = {}  # algo_upper -> start index in all_setting_jobs
    pending_settings = []  # (global_idx, job) - need to be computed
    algos_needing_save = set()

    # ── Pass 1: load from disk, collect and logically append what still needs running ──
    offset = 0
    for algo_upper, jobs in algo_jobs.items():
        algo_job_offsets[algo_upper] = offset
        n_jobs = len(jobs)
        cfg = algo_configs_map[algo_upper]
        base_filename = _build_algo_filename(algo_upper, cfg, n_repetitions, n_timesteps, eval_interval)
        algo_filenames[algo_upper] = base_filename
        excel_path = os.path.join(data_sheets_dir, f"{base_filename}.xlsx")

        if use_existing_disk_data and os.path.isfile(excel_path):
            try:
                algo_results, _mismatches = _load_results_from_excel(
                    excel_path,
                    cfg,
                    global_config=gc,
                    formatted_sheets=formatted_sheets,
                )
            except Exception as exc:
                print(f"[{algo_upper}] Existing Excel data is incompatible. Re-running from scratch. Reason: {exc}")
                algo_results = []
                _mismatches = {}

            if algo_results:
                print(f"[{algo_upper}] Loaded {len(algo_results)} matching setting(s) from: {excel_path}")
                loaded_count = min(len(algo_results), n_jobs)
                for i, entry in enumerate(algo_results[:loaded_count]):
                    setting_results[offset + i] = (
                        entry["learning_curve"],
                        entry["learning_curve_std"],
                        entry["timesteps"],
                    )
                    jobs[i]["curve_label"] = entry["curve_label"]
                if len(algo_results) > n_jobs:
                    print(
                        f"[{algo_upper}] Ignoring {len(algo_results) - n_jobs} extra matching sheet(s) "
                        f"because only {n_jobs} job(s) are configured."
                    )
                if len(algo_results) < n_jobs:
                    print(f"[{algo_upper}] Only {len(algo_results)}/{n_jobs} sheets matched. "
                          f"Running remaining {n_jobs - len(algo_results)} from scratch.")
                    for i in range(len(algo_results), n_jobs):
                        pending_settings.append((offset + i, jobs[i]))
                    algos_needing_save.add(algo_upper)
            else:
                mismatch_str = ""
                if _mismatches:
                    parts = []
                    for param, (sheet_val, cfg_val) in _mismatches.items():
                        cfg_display = (
                            str(list(cfg_val)) if isinstance(cfg_val, (list, np.ndarray))
                            else str(cfg_val)
                        )
                        parts.append(f"{param} (Disk data: {sheet_val}, Config: {cfg_display})")
                    mismatch_str = "  Mismatch reason(s): " + "; ".join(parts)
                print(f"[{algo_upper}] No matching sheets found in Excel. Re-running from scratch.{mismatch_str}")
                for i, job in enumerate(jobs):
                    pending_settings.append((offset + i, job))
                algos_needing_save.add(algo_upper)
        else:
            print(f"[{algo_upper}] Running experiments from scratch.\n")
            for i, job in enumerate(jobs):
                pending_settings.append((offset + i, job))
            algos_needing_save.add(algo_upper)

        offset += n_jobs

    # ── Pass 2: run all pending settings (not found in disk data) in one parallel pool ──
    if pending_settings:
        cpu_count = os.cpu_count() or 1
        available_workers = max(
            1,
            cpu_count - max(0, int(os.environ.get("MIN_UNUSED_CPU_CORES", 2))),
        )
        total_tasks = len(pending_settings) * n_repetitions
        max_workers = min(total_tasks, available_workers)
        print(f"CPU cores available: {cpu_count}. "
              f"Total tasks: {total_tasks} "
              f"({len(pending_settings)} setting(s) × {n_repetitions} rep(s)). "
              f"Parallel workers: {max_workers}.\n")
        for global_idx, job in pending_settings:
            print(f"Setting {global_idx + 1}/{len(all_setting_jobs)}: {job['curve_label']}")
        print()
        _run_pending_parallel(
            env=env,
            pending_settings=pending_settings,
            n_repetitions=n_repetitions,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            max_episode_length=max_episode_length,
            base_seed=base_seed,
            setting_results=setting_results,
        )

    # ── Pass 3: save newly computed results per algo to excel files, algo_upper: algorithm name uppercased ──
    # Append any newly completed settings to the existing workbook using the
    # shared workbook formatting rules. Existing sheets are preserved and
    # matching signatures are skipped.
    for algo_upper in algos_needing_save:
        jobs = algo_jobs[algo_upper]
        off = algo_job_offsets[algo_upper]
        cfg = algo_configs_map[algo_upper]
        base_filename = algo_filenames[algo_upper]
        algo_results_to_save = [setting_results[off + i] for i in range(len(jobs))]
        if any(r is not None for r in algo_results_to_save):
            save_algorithm_workbook(
                data_sheets_dir,
                base_filename,
                algo_upper,
                jobs,
                algo_results_to_save,
                global_config=gc,
                algo_config=cfg,
                format_sheets=format_sheets,
            )

    # ── Resolve baseline curve from a trained algorithm if requested ──
    # When `baseline_model` is set, take the first setting's mean curve of the
    # named algorithm and use it as the benchmark in every smoothing-window plot.
    if baseline_algo_upper is not None and baseline_algo_upper in algo_jobs:
        off = algo_job_offsets.get(baseline_algo_upper, 0)
        baseline_result = setting_results[off] if off < len(setting_results) else None
        if baseline_result is not None:
            # Disk/older code may store (mean, std, timesteps), while newer runs
            # may also include raw per-repetition returns as a 4th element.
            lc_mean_baseline, _lc_std_baseline, ts_baseline = baseline_result[:3]
            benchmark_steps = np.asarray(ts_baseline, dtype=np.int32)
            benchmark_returns_raw = np.asarray(lc_mean_baseline, dtype=np.float32)
            for pc in plot_configs:
                smoothed = _apply_optional_smoothing(benchmark_returns_raw, int(pc["window"]))
                if optimum_return is not None:
                    smoothed = np.minimum(smoothed, float(optimum_return))
                pc["benchmark_steps"] = benchmark_steps
                pc["benchmark_returns"] = smoothed

    # Collect all generated filenames for this run (used to skip in extra-curve loading)
    current_basenames = set(f"{fn}.xlsx" for fn in algo_filenames.values())

    # ── Also load all OTHER Excel files from the "data sheets" directory ──
    # Only files whose algo prefix (first word of filename) matches a selected
    # algorithm are loaded - this enforces include_<algo>_in_training = False.
    extra_curves = []
    if use_existing_disk_data:
        algo_configs = {k: v for k, v in algo_configs_map.items() if v is not None}
        all_disk_curves = _load_all_excel_curves(
            data_sheets_dir,
            algo_configs,
            global_config=gc,
            formatted_sheets=formatted_sheets,
        )
        for curve_info in all_disk_curves:
            if curve_info["source_file"] in current_basenames:
                continue  # skip - already handled above
            source_algo = os.path.splitext(curve_info["source_file"])[0].upper()
            if source_algo not in algo_jobs:
                continue  # include_<algo>_in_training is False - skip
            extra_curves.append(curve_info)
        if extra_curves:
            counts = Counter(c["source_file"] for c in extra_curves)
            for fname, n in sorted(counts.items()):
                print(f"Loaded {n} additional curve(s) from '{fname}' Excel file in '{data_sheets_dir}'.")


    def _emit_curves_for_setting(
        *,
        lc_mean_fallback,
        lc_std_fallback,
        raw_returns,
        timesteps,
        base_label,
        n_for_ci_fallback,
        curve_ls="solid",
    ):
        """Expand one source curve (one setting result or one extra-curve) into
        one or more aggregated plot curves per ``k_order_aggregation_methods``
        and draw each on every smoothing-window subplot.

        ``n_for_ci_fallback`` may be ``None`` (older Excel files without per-rep
        column data), in which case CI shading is skipped for the fallback curve.
        For computed k-order curves the CI sample size is the size of the
        selected rep-set itself.
        """
        from scipy.stats import t as t_dist

        configs = _expand_k_order_configs(
            k_order_aggregation_methods, raw_returns, timesteps, n_repetitions
        )
        raw_arr = np.asarray(raw_returns, dtype=np.float32) if raw_returns is not None else None
        for suffix, rep_idx in configs:
            if suffix == "":
                lc_raw = np.asarray(lc_mean_fallback, dtype=np.float32)
                lc_std_raw = np.asarray(lc_std_fallback, dtype=np.float32)
                n_for_ci = n_for_ci_fallback
                label = base_label
            else:
                sel = raw_arr[np.asarray(rep_idx, dtype=np.int64), :]
                lc_raw = np.mean(sel, axis=0).astype(np.float32)
                if sel.shape[0] > 1:
                    lc_std_raw = np.std(sel, axis=0, ddof=1).astype(np.float32)
                else:
                    lc_std_raw = np.zeros_like(lc_raw, dtype=np.float32)
                n_for_ci = int(sel.shape[0])
                label = f"{base_label} | {suffix}"
            for pc in plot_configs:
                window = int(pc["window"])
                timesteps_arr = cast(np.ndarray, np.array(timesteps, dtype=np.int32, copy=False))
                lc_w = cast(np.ndarray, np.array(_apply_optional_smoothing(lc_raw, window), dtype=np.float32, copy=False))
                lc_std_w = cast(np.ndarray, np.array(_apply_optional_smoothing(lc_std_raw, window), dtype=np.float32, copy=False))
                # Plot raw returns (negative for TSP). Cap above by the optimum
                # return so the curve never claims to exceed the best attainable.
                if optimum_return is None:
                    plot_values = lc_w
                else:
                    plot_values = np.minimum(lc_w, float(optimum_return))
                plot_obj = pc["plot"]
                plot_obj.add_curve(timesteps_arr.tolist(), plot_values.tolist(), label=label, ls=curve_ls)
                if plot_values.size:
                    pc["y_max"] = max(pc["y_max"], float(np.max(plot_values)))
                    pc["y_min"] = min(pc["y_min"], float(np.min(plot_values)))
                if shade_ci and n_for_ci is not None:
                    plot_obj.add_shaded_ci(
                        timesteps_arr.tolist(), plot_values.tolist(), lc_std_w.tolist(), n=int(n_for_ci),
                        alpha=curve_ci_alpha, fill_opacity=curve_shaded_area_opacity,
                        y_lower_cap=None,
                        y_upper_cap=(
                            None
                            if optimum_return is None
                            else float(optimum_return)
                        ),
                    )

    # ── 1. Plot current experiment settings across all smoothing windows ──
    for idx, job in enumerate(all_setting_jobs):
        res = setting_results[idx]
        lc_raw, lc_std_raw, timesteps = res[:3]
        raw_returns_for_idx = res[3] if isinstance(res, tuple) and len(res) >= 4 else None
        _emit_curves_for_setting(
            lc_mean_fallback=lc_raw,
            lc_std_fallback=lc_std_raw,
            raw_returns=raw_returns_for_idx,
            timesteps=timesteps,
            base_label=job["curve_label"],
            n_for_ci_fallback=n_repetitions,
            curve_ls="solid",
        )

    # ── 2. Plot extra curves from other Excel files ──
    for curve_info in extra_curves:
        _emit_curves_for_setting(
            lc_mean_fallback=curve_info["learning_curve"],
            lc_std_fallback=curve_info["learning_curve_std"],
            raw_returns=curve_info.get("raw_returns"),
            timesteps=curve_info["timesteps"],
            base_label=curve_info["curve_label"],
            n_for_ci_fallback=int(curve_info["n_repetitions"]) if "n_repetitions" in curve_info else None,
            curve_ls="solid",
        )

    # ── Add benchmark + optimum to each plot ──
    for pc in plot_configs:
        plot_obj = pc["plot"]
        if pc.get("benchmark_steps") is not None and pc.get("benchmark_returns") is not None:
            benchmark_steps_arr = cast(np.ndarray, np.array(pc["benchmark_steps"], dtype=np.int32, copy=False))
            benchmark_returns_arr = cast(np.ndarray, np.array(pc["benchmark_returns"], dtype=np.float32, copy=False))
            plot_obj.ax.plot(
                benchmark_steps_arr.tolist(), benchmark_returns_arr.tolist(),
                label=benchmark_name, ls=":", c="gray",
            )
            # Benchmark curve is drawn for reference, but must not affect the
            # trimming range (y_min/y_max) used for the y-axis limits.
        if optimum_return is not None:
            plot_obj.add_hline(optimum_return, label="TSP optimum")
            x_left = float(plot_obj.ax.get_xlim()[0])
            plot_obj.ax.text(
                x_left,
                optimum_return,
                f"TSP optimum: {optimum_return:g}",
                va="top",
                ha="left",
                fontsize=8,
                color="k",
            )
        else:
            # No horizontal line, but keep legend entry.
            plot_obj.ax.plot([], [], label="Memory Insufficient", ls="--", c="k")

    ##############
    # Legend headroom calculation was moved from here to lower lines
    ##############
    opt = optimum_return

    for pc in plot_configs:
        y_min_curves = float(pc.get("y_min", float("inf")))
        y_max_curves = float(pc.get("y_max", float("-inf")))

        # Spec-aligned trimming:
        # - Below baseline uses the least of (TSP optimum, curves' min)
        # - Above baseline uses the most of (TSP optimum, curves' max)
        # - Margin size is computed from curves-only range: (max(curves)-min(curves))/plot_trim_margin
        if np.isfinite(y_min_curves) and np.isfinite(y_max_curves) and y_max_curves >= y_min_curves:
            if opt is not None:
                # "least value" baseline for the lower trim
                least_value = min(opt, y_min_curves)
                # "maximum" baseline for the upper trim
                most_value = max(opt, y_max_curves)
            else:
                least_value = y_min_curves
                most_value = y_max_curves

            # margin = ((max(data)-min(data)) / plot_trim_margin)
            # where data range spans curves and (optionally) the optimum line.
            y_range_data = max(most_value - least_value, 0.0)
            margin = y_range_data / max(plot_trim_margin, 1e-12)

            expected_legend_entries = len(all_setting_jobs) + len(extra_curves) + 2
            legend_headroom = expected_legend_entries * (most_value-least_value)/6 #max(33, 30 + 7.5 * expected_legend_entries)
            # Preserve the project's existing larger headroom behavior when extra
            # curves are loaded from disk.
            if extra_curves:
                total_entries = len(all_setting_jobs) + len(extra_curves) + 2
                legend_headroom = total_entries * (most_value-least_value)/6 #max(90, 80 + 20 * total_entries)


            y_lower = least_value - margin
            y_upper_trimmed = most_value + margin
            y_upper_final = y_upper_trimmed + legend_headroom
        else:
            # Fallback: ensure plot still renders.
            if opt is not None:
                y_lower = opt - 1.0
                y_upper_final = opt + legend_headroom
            else:
                y_lower = 0.0
                y_upper_final = legend_headroom

        pc["plot"].set_ylim(y_lower, y_upper_final)

    plot_filename_tag = "-".join(e.upper() for e in experiments)

    #### Save all plots with a filename that includes the experiment names and smoothing window info
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    existing_plot_files = {
        f for f in os.listdir(plots_dir)
        if os.path.isfile(os.path.join(plots_dir, f))
    }

    plot_entries: list[tuple[dict, str]] = []
    for pc in plot_configs:
        window = int(pc["window"])
        suffix = f"w{window}-not-smoothed" if window <= 1 else f"w{window}-smoothed"
        filename = f"{plot_filename_tag}_{suffix}.png"
        plot_entries.append((pc, filename))

    # Save all plots for this run and report how many plots we saved.
    new_plot_count = len(plot_entries)


    saved_window_to_filename: dict[int, str] = {}
    for pc, filename in plot_entries:
        actual_path = pc["plot"].save(filename)
        saved_window_to_filename[int(pc["window"])] = os.path.basename(actual_path)
        # Prevent individual smoothing-window figures from popping up;
        # keep only the combined figure (if created) for plt.show().
        try:
            plt.close(pc["plot"].fig)
        except Exception:
            pass

    combined_created = False
    # Additionally: show/save one combined figure (side-by-side subplots)
    # for smoothing windows 101 and 201, using the already-saved PNGs.
    window_to_filename: dict[int, str] = saved_window_to_filename
    combined_windows = [101, 201]
    if all(w in window_to_filename for w in combined_windows):
        combined_images = []
        combined_missing = False
        for w in combined_windows:
            fpath = os.path.join(plots_dir, window_to_filename[w])
            if not os.path.isfile(fpath):
                combined_missing = True
                break
            combined_images.append(plt.imread(fpath))

        if not combined_missing:
            fig_combined, axes_combined = plt.subplots(1, 2, figsize=(14, 5))
            for ax, w, img in zip(axes_combined, combined_windows, combined_images):
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(f"Smoothing window: {w}", fontsize=10)

            fig_combined.tight_layout()
            combined_filename = f"Twin_{plot_filename_tag}_w101-w201-combined.png"
            combined_path = os.path.join(plots_dir, combined_filename)
            from .Helper_progress import get_unique_filepath
            combined_path = get_unique_filepath(combined_path)
            fig_combined.savefig(combined_path, dpi=300)
            combined_created = True
            print(f"Saved combined 101/201 plot to {combined_path}")

    print(f"Saved {new_plot_count} new plot(s) to {plots_dir}/")

    # ── Optional animation (uses last REINFORCE episode if available) ──
    if animation_plot and "REINFORCE" in [e.upper() for e in experiments]:
        from REINFORCE import REINFORCE_Agent, run_reinforce

        rc = reinforce_config or {}
        actor_hidden_nn = np.asarray(rc.get("actor_hidden_nn", np.array([32, 32])), dtype=np.int32)
        actor_lr = np.atleast_1d(np.asarray(rc.get("actor_lr", np.array([0.005])), dtype=np.float32))
        gamma = float(rc.get("gamma", 0.99))

        torch.manual_seed(base_seed)
        agent = REINFORCE_Agent(
            actor_hidden_nn=actor_hidden_nn,
            actor_lr=float(actor_lr[0]),
            gamma=gamma,
        )
        import Environment as environ
        test_env = environ.TSPEnvironment.random_instance(4, seed=base_seed)
        run_reinforce(agent, test_env, n_timesteps=n_timesteps,
                      eval_interval=eval_interval, truncation_step=max_episode_length)
        anim = TSPAgentPlot(
            test_env, title="TSP Agent Plot",
            curve_plot=curve_plot, animation_plot=animation_plot,
        )
        anim.test_one_episode(
            test_env,
            policy=lambda obs: trained_nn_policy(agent.actor, obs),
        )

    if curve_plot or animation_plot or combined_created:
        plt.show(block=show_curve_plots)

    total_time = (time.perf_counter() - start_time) / 60.0
    with open("output.log", "w", encoding="utf-8") as f:
        f.write(f"Total execution time: {total_time:.3f} minutes\n")
    print(f"\nExperiment finished in {total_time:.3f} minutes.")
    return stochastic_duration_matrix_mean


def _run_single_repetition(
    env,
    policy_based_method,
    actor_hidden_nn,
    critic_hidden_nn=np.array([64, 64]),
    actor_lr=0.001,
    critic_lr=0.001,
    gamma=0.99,
    max_episode_length=500,
    n_timesteps=1000000,
    eval_interval=250,
    run_seed=42,
    rep_index=0,    # used for progress bar labeling and positioning when running in parallel
    n_repetitions=1,
    enable_progress_bar=True,
    shared_step_counter=None,   # used for progress bar updates when running in parallel
    n_agent_state_elements=4,   # not currently used - all TSP agents use the same state representation, but this is here for future flexibility if we want to experiment with different state representations that may require more/less input features to the policy network
    n_actions=2,
    TN_step=10,
    alpha=0.2,
    alpha_lr=0.001,
    auto_tune_alpha=True,
    target_entropy_ratio=0.98,
    tau=0.005,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    n_epochs=4,
    entropy_coef=0.01,
    value_coef=0.5,
    full_episode_updates=True,
):
    """Run one TSP training repetition (pickle-safe for ProcessPoolExecutor).

    Dispatches to the new TSP-specific agents + step-based loops in
    ``TSP_train_<algo>.py``. When env is provided, the env is
    cloned from that fixed environment; otherwise an error will be raised. The env is not modified in-place by the training functions, but is instead cloned internally for each repetition to ensure a consistent starting point across repetitions and algorithms.
    """

    torch.manual_seed(run_seed)

    if policy_based_method == "REINFORCE":
        from TSP_REINFORCE_Agent import TSP_REINFORCE_Agent
        from TSP_train_REINFORCE import run_TSP_reinforce
        env_rep_REINFORCE = copy.deepcopy(env)
        agent = TSP_REINFORCE_Agent(
            env_rep_REINFORCE,
            actor_hidden_nn=actor_hidden_nn,
            actor_lr=actor_lr,
            gamma=gamma,
        )
        rep_returns, rep_timesteps = run_TSP_reinforce(
            agent,
            env_rep_REINFORCE,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"REINFORCE Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
        )
    elif policy_based_method == "ac":
        from TSP_AC_Agent import TSP_AC_Agent
        from TSP_train_AC import run_TSP_ac

        env_rep_AC = copy.deepcopy(env)
        agent = TSP_AC_Agent(
            env_rep_AC,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            full_episode_updates=full_episode_updates,
        )
        rep_returns, rep_timesteps = run_TSP_ac(
            agent,
            env_rep_AC,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"AC Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "a2c":
        from TSP_A2C_Agent import TSP_A2C_Agent
        from TSP_train_A2C import run_TSP_a2c

        env_rep_A2C = copy.deepcopy(env)
        agent = TSP_A2C_Agent(
            env_rep_A2C,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            TN_step=TN_step,
        )
        rep_returns, rep_timesteps = run_TSP_a2c(
            agent,
            env_rep_A2C,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"A2C Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "ppo":
        from TSP_PPO_Agent import TSP_PPO_Agent
        from TSP_train_PPO import run_TSP_ppo

        env_rep_PPO = copy.deepcopy(env)
        agent = TSP_PPO_Agent(
            env_rep_PPO,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_epsilon=clip_epsilon,
            n_epochs=n_epochs,
            entropy_coef=entropy_coef,
            value_coef=value_coef,
        )
        rep_returns, rep_timesteps = run_TSP_ppo(
            agent,
            env_rep_PPO,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"PPO Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "sac":
        from TSP_SAC_Agent import TSP_SAC_Agent
        from TSP_train_SAC import run_TSP_sac

        env_rep_SAC = copy.deepcopy(env)
        agent = TSP_SAC_Agent(
            env_rep_SAC,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            TN_step=TN_step,
            alpha=alpha,
            alpha_lr=alpha_lr,
            auto_tune_alpha=auto_tune_alpha,
            target_entropy_ratio=target_entropy_ratio,
            tau=tau,
        )
        rep_returns, rep_timesteps = run_TSP_sac(
            agent,
            env_rep_SAC,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"SAC Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    else:
        raise ValueError(f"Unknown policy_based_method: {policy_based_method}")

    # Persist the trained actor so the DP-side evaluation script can replay it
    # against the deterministic / expected / stochastic duration matrices.
    _algo_ckpt_dir = {
        "REINFORCE": "REINFORCE",
        "ac": "AC",
        "a2c": "A2C",
        "sac": "SAC",
        "ppo": "PPO",
    }.get(policy_based_method)
    if _algo_ckpt_dir is not None:
        ckpt_dir = os.path.join("Checkpoints", "TSP", _algo_ckpt_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {
                "state_dict": agent.actor.state_dict(),
                "actor_hidden_nn": np.asarray(actor_hidden_nn, dtype=np.int32).tolist(),
                "n_actions": int(getattr(agent, "n_actions", env.n_actions)),
                "run_seed": int(run_seed),
                "rep_index": int(rep_index),
            },
            os.path.join(ckpt_dir, f"actor_rep{rep_index}.pt"),
        )

    return rep_returns, rep_timesteps


################[ Main Execution Block             ]################
if __name__ == "__main__":
    pass
####################################################################
