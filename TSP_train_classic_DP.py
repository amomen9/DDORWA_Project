"""
train_classic_DP.py - classic TSP Dynamic Programming experiment helpers.

This file originally had two layers:
- a single-instance runner
- a DP experiment runner with repetitions and averaging

Per requirements, the repetitions feature has been removed.
The functionality is now merged into a single function named
run_single_DP_experiment (no n_repetitions argument).
"""

import time
import tracemalloc

import numpy as np

from TSP_DP_Agent import TSP_DP_Agent
from Environment import TSPEnvironment
from mylibrary import format_tour, subsets_of_size

_EPS = 1e-9


def _compute_held_karp_dp_table(duration_matrix: np.ndarray) -> np.ndarray:
    """Build the Held-Karp bottom-up DP table for a duration matrix."""
    dist = np.asarray(duration_matrix, dtype=float)
    n = len(dist)

    dp = np.full((1 << n, n), np.nan, dtype=float)

    if n <= 1:
        return dp

    if n == 2:
        dp[1 << 1, 1] = dist[0, 1]
        return dp

    for l in range(1, n):
        dp[1 << l, l] = dist[0, l]

    for size in range(2, n):
        for S in subsets_of_size(n, size):
            for l in range(1, n):
                if not (S & (1 << l)):
                    continue

                S_no_l = S ^ (1 << l)
                best = np.inf

                for m in range(1, n):
                    if not (S_no_l & (1 << m)):
                        continue
                    prev = dp[S_no_l, m]
                    if not np.isfinite(prev):
                        continue
                    val = prev + dist[m, l]
                    if val < best:
                        best = val

                if np.isfinite(best):
                    dp[S, l] = best

    return dp


def _infer_preview_matrix_name(label: str) -> str:
    """Infer a friendly variable-like matrix name from the experiment label."""
    lowered = label.lower()
    if "assignment" in lowered:
        return "d_example"
    if "lecture" in lowered:
        return "d_lecture"
    return "combined_matrix"


def format_duration_uncertainty_preview(
    duration_matrix,
    potential_uncertainty_matrix,
    uncertainty_inclusion_matrix,
    matrix_name,
) -> str:
    """Format the duration and uncertainty additions as a wide table."""
    duration_rows = np.asarray(duration_matrix, dtype=object)
    uncertainty_rows = np.asarray(potential_uncertainty_matrix, dtype=object)
    inclusion_rows = np.asarray(uncertainty_inclusion_matrix, dtype=float)

    n = duration_rows.shape[0]
    values = []
    for i in range(n):
        row_values = []
        for j in range(n):
            base = str(duration_rows[i, j])
            unc = float(uncertainty_rows[i, j])
            active = not np.isclose(inclusion_rows[i, j], 0.0) and not np.isclose(unc, 0.0)
            row_values.append(base if not active else f"{base} + {unc:g}")
        values.append(row_values)

    col_labels = [str(idx + 1) for idx in range(n)]
    col_widths = [
        max(len(col_labels[j]), max(len(values[i][j]) for i in range(n)))
        for j in range(n)
    ]
    row_label_width = max(3, len(str(n)))
    table_width = row_label_width + 3 + sum(col_widths) + 3 * (n - 1)

    lines = [f"  {'=' * table_width}"]
    header_cells = " | ".join(f"{col_labels[j]:^{col_widths[j]}}" for j in range(n))
    lines.append(f"  {' ' * row_label_width} | {header_cells}")
    lines.append(
        "  "
        + "-" * row_label_width
        + "-+-"
        + "-+-".join("-" * col_widths[j] for j in range(n))
    )

    for i in range(n):
        row_label = f"{i + 1:>{row_label_width}}"
        row_cells = " | ".join(f"{values[i][j]:^{col_widths[j]}}" for j in range(n))
        lines.append(f"  {row_label} | {row_cells}")

    lines.append(f"  {'=' * table_width}")
    return "\n".join(lines)


def run_single_DP_experiment(
    duration_matrix,
    label,
    method="bottom_up",
    max_tours=100,
    max_display=10,
    potential_uncertainty_matrix=None,
    uncertain_routes=None,
    uncertainty_scale=0.2,
    uncertainty_symmetric=False,
    seed=None,
    return_tables=False,
):
    """Run DP on one deterministic baseline and one uncertain instance.

    Repetitions and averaging have been removed.
    Returns a dict with keys compatible with the previous "deterministic/average" shape:
    - deterministic: deterministic baseline solution
    - average: uncertain solution (single run), kept under the old key name "average"
    """
    n_cities = len(duration_matrix)

    # Memory controller:
    # deterministic + uncertain solves = 2 runs
    total_dp_runs = 2
    if TSP_DP_Agent.maybe_warn_and_should_skip(n=n_cities, method=method, total_dp_runs=total_dp_runs):
        return {
            "deterministic": {
                "cost": None,
                "tours": [],
                "elapsed": 0.0,
                "dp_table": None,
            },
            "average": {
                "cost": None,
                "tours": [],
                "dp_table_mean": np.array([]),
                "dp_table_var": np.array([]),
                "repetitions": [],
            },
        }

    print(f"\n{'=' * 65}")
    print("  TSP Dynamic Programming Solver")
    print(f"{'=' * 65}")
    print("  DP experiment (deterministic baseline + single uncertain run)")
    print(f"{'=' * 65}")
    print(f"  ({n_cities} cities) — deterministic vs uncertain")
    print(f"{'=' * 65}")

    preview_env = TSPEnvironment(
        duration_matrix,
        potential_uncertainty_matrix=potential_uncertainty_matrix,
        uncertain_routes=uncertain_routes,
        uncertainty_scale=uncertainty_scale,
        uncertainty_symmetric=uncertainty_symmetric,
        seed=seed,
    )

    matrix_name = _infer_preview_matrix_name(label)
    print(
        format_duration_uncertainty_preview(
            duration_matrix,
            preview_env.potential_uncertainty_matrix,
            preview_env.uncertainty_inclusion_matrix,
            matrix_name,
        )
    )

    # Deterministic baseline: uncertainty scale 0, no inclusion changes
    det_env = TSPEnvironment(
        duration_matrix,
        potential_uncertainty_matrix=np.zeros_like(preview_env.duration_matrix, dtype=float),
        uncertain_routes=None,
        uncertainty_scale=0.0,
        uncertainty_symmetric=uncertainty_symmetric,
        seed=seed,
    )
    det_agent = TSP_DP_Agent(det_env)

    start = time.perf_counter()
    det_cost, det_tours = det_agent.solve(method=method, max_tours=max_tours)
    det_elapsed = time.perf_counter() - start

    det_dp_table = None
    if return_tables:
        det_dp_table = _compute_held_karp_dp_table(det_env.stochastic_duration_matrix)

    for t in det_tours:
        assert det_env.validate_tour(t), f"Invalid tour: {t}"
        assert abs(det_env.tour_cost(t) - det_cost) < _EPS, (
            f"Cost mismatch: tour_cost={det_env.tour_cost(t)}, expected={det_cost}"
        )

    # Uncertain single run
    unc_env = preview_env
    unc_agent = TSP_DP_Agent(unc_env)

    start = time.perf_counter()
    unc_cost, unc_tours = unc_agent.solve(method=method, max_tours=max_tours)
    unc_elapsed = time.perf_counter() - start

    unc_dp_table = None
    if return_tables:
        unc_dp_table = _compute_held_karp_dp_table(unc_env.stochastic_duration_matrix)

    for t in unc_tours:
        assert unc_env.validate_tour(t), f"Invalid tour: {t}"
        assert abs(unc_env.tour_cost(t) - unc_cost) < _EPS, (
            f"Cost mismatch: tour_cost={unc_env.tour_cost(t)}, expected={unc_cost}"
        )

    return {
        "deterministic": {
            "cost": det_cost,
            "tours": det_tours,
            "elapsed": det_elapsed,
            "dp_table": det_dp_table,
        },
        "average": {
            "cost": unc_cost,
            "tours": unc_tours,
            "dp_table_mean": unc_dp_table if unc_dp_table is not None else np.array([]),
            "dp_table_var": np.zeros_like(unc_dp_table) if unc_dp_table is not None else np.array([]),
            "repetitions": [{"seed": seed}],
        },
    }


def run_scaling_experiments(sizes, method="bottom_up", seed=42):
    """Legacy wrapper kept for compatibility. Uses TSP_DP_Agent.solve only."""
    results = []
    for n in sizes:
        if TSP_DP_Agent.maybe_warn_and_should_skip(n=n, method=method, total_dp_runs=1):
            results.append((n, None, None, 0.0, 0, "MemoryNotEnough"))
            break

        env = TSPEnvironment.random_instance(n, seed=seed)
        agent = TSP_DP_Agent(env)

        tracemalloc.start()
        start = time.perf_counter()
        cost, tours = agent.solve(method=method, max_tours=50)
        elapsed = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results.append((n, cost, len(tours), elapsed, peak_bytes, "OK"))

    return results


if __name__ == "__main__":
    # Simple smoke test
    duration_mat = [
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ]
    duration_mat = np.array(duration_mat, dtype=float)

    res = run_single_DP_experiment(
        duration_mat,
        "Example (5 cities)",
        method="bottom_up",
        potential_uncertainty_matrix=np.zeros_like(duration_mat, dtype=float),
        uncertain_routes=[],
        max_tours=10,
        return_tables=False,
    )
    print("OK", res["deterministic"]["cost"], res["average"]["cost"])
