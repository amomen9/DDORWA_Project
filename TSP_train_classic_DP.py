"""
train_classic_DP.py - classic TSP Dynamic Programming experiment helpers.

This module hosts the single-instance runner that used to live in
Experiment.py, plus utilities for constructing example uncertainty
matrices and averaging DP tables across repeated uncertain runs.
"""

import time
import tracemalloc

import numpy as np

from TSP_DP_Agent import TSP_DP_Agent
from Environment import TSPEnvironment
from mylibrary import format_tour, subsets_of_size

_EPS = 1e-9



def _compute_held_karp_dp_table(duration_matrix):
    """Build the Held-Karp bottom-up DP table for a duration matrix.

    Returns
    -------
    np.ndarray
        A table of shape (2**n, n) with NaN in invalid/unreachable states.
    """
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


def _extract_optimal_tours_from_dp_table(duration_matrix, dp_table, max_tours=1000):
    """Recover all optimal tours from a Held-Karp DP table."""
    dist = np.asarray(duration_matrix, dtype=float)
    n = len(dist)

    if n <= 1:
        return 0.0, [[0, 0]] if n == 1 else []

    if n == 2:
        cost = float(dist[0, 1] + dist[1, 0])
        return cost, [[0, 1, 0]]

    full = (1 << n) - 2
    best_cost = np.inf
    last_cities = []

    for l in range(1, n):
        val = dp_table[full, l]
        if not np.isfinite(val):
            continue
        total = val + dist[l, 0]
        if total < best_cost - _EPS:
            best_cost = total
            last_cities = [l]
        elif abs(total - best_cost) < _EPS:
            last_cities.append(l)

    if not np.isfinite(best_cost):
        return np.inf, []

    def backtrack(S, last_city, remaining):
        if remaining <= 0:
            return []
        if S == (1 << last_city):
            return [[last_city]]

        S_no_last = S ^ (1 << last_city)
        target = dp_table[S, last_city]
        if not np.isfinite(target):
            return []

        paths = []
        for prev_city in range(1, n):
            if not (S_no_last & (1 << prev_city)):
                continue
            prev_val = dp_table[S_no_last, prev_city]
            if not np.isfinite(prev_val):
                continue
            if abs(prev_val + dist[prev_city, last_city] - target) < _EPS:
                for path in backtrack(S_no_last, prev_city, remaining - len(paths)):
                    paths.append(path + [last_city])
                    if len(paths) >= remaining:
                        return paths
        return paths

    tours = []
    for last in last_cities:
        remaining = max_tours - len(tours)
        for path in backtrack(full, last, remaining):
            tours.append([0] + path + [0])
            if len(tours) >= max_tours:
                break
        if len(tours) >= max_tours:
            break

    return float(best_cost), tours


def format_tour_with_costs(duration_matrix, tour):
    """Format a tour and its individual edge costs for reporting."""
    dist = np.asarray(duration_matrix, dtype=float)
    route = format_tour(tour)
    edge_costs = "→".join(f"{float(dist[tour[i], tour[i + 1]]):.1f}" for i in range(len(tour) - 1))
    total_cost = float(sum(dist[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))
    return f"{route}   {edge_costs}        total={total_cost:.1f}"


def _infer_preview_matrix_name(label):
    """Infer a friendly variable-like matrix name from the experiment label."""
    lowered = label.lower()
    if "assignment" in lowered:
        return "d_example"
    if "lecture" in lowered:
        return "d_lecture"
    return "combined_matrix"


def build_single_edge_uncertainty_matrices(
    n,
    edge=(1, 2),
    potential_value=1.0,
    symmetric=False,
):
    """Build a simple baseline duration matrix and a single-edge uncertainty matrix.

    Parameters
    ----------
    n : int
        Number of cities.
    edge : tuple[int, int]
        1-indexed directed edge to mark as uncertain.
    potential_value : float
        Uncertainty magnitude to place on the selected edge.
    symmetric : bool
        If True, mirror the uncertainty onto the reverse edge as well.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(duration_matrix, potential_uncertainty_matrix)``.
    """
    if n < 2:
        raise ValueError("n must be at least 2.")
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise TypeError("edge must be a tuple of two 1-indexed city ids.")

    city1, city2 = edge
    if not isinstance(city1, int) or not isinstance(city2, int):
        raise TypeError("edge must contain integer city ids.")
    if city1 < 1 or city1 > n or city2 < 1 or city2 > n:
        raise ValueError("edge entries must be within the range 1..n.")
    if city1 == city2:
        raise ValueError("edge must connect two different cities.")

    duration_matrix = np.zeros((n, n), dtype=float)
    potential_uncertainty_matrix = np.zeros((n, n), dtype=float)
    potential_uncertainty_matrix[city1 - 1, city2 - 1] = float(potential_value)
    if symmetric:
        potential_uncertainty_matrix[city2 - 1, city1 - 1] = float(potential_value)

    return duration_matrix, potential_uncertainty_matrix


def format_duration_uncertainty_preview(duration_matrix, potential_uncertainty_matrix, uncertainty_inclusion_matrix, matrix_name):
    """Format the duration matrix and uncertainty additions as a wide table."""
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


def _format_scalar_value(value):
    """Format numeric values without trailing zeros."""
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{float(value):g}"


def _format_route_edge_costs(duration_matrix, tour):
    """Format per-edge costs for a tour."""
    dist = np.asarray(duration_matrix, dtype=float)
    return "→".join(f"{float(dist[tour[i], tour[i + 1]]):.1f}" for i in range(len(tour) - 1))


def _tour_cost_value(duration_matrix, tour):
    """Compute the total cost of a tour."""
    dist = np.asarray(duration_matrix, dtype=float)
    return float(sum(dist[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))


def _build_route_equivalency_rows(det_tours, avg_tours, det_matrix, avg_matrix, avg_opt_cost):
    """Build the comparison rows for the deterministic and uncertain routes."""
    det_keys = {tuple(tour) for tour in det_tours}
    avg_keys = {tuple(tour) for tour in avg_tours}

    common_routes = [tuple(tour) for tour in det_tours if tuple(tour) in avg_keys]
    det_only_routes = [tuple(tour) for tour in det_tours if tuple(tour) not in avg_keys]
    avg_only_routes = [tuple(tour) for tour in avg_tours if tuple(tour) not in det_keys]

    common_routes.sort(key=lambda route: (_tour_cost_value(det_matrix, list(route)), format_tour(list(route))))
    det_only_routes.sort(key=lambda route: (_tour_cost_value(det_matrix, list(route)), format_tour(list(route))))
    avg_only_routes.sort(key=lambda route: (_tour_cost_value(avg_matrix, list(route)), format_tour(list(route))))

    rows = []

    def add_det_row(route_tuple):
        route = list(route_tuple)
        in_avg = route_tuple in avg_keys
        det_cost = _tour_cost_value(det_matrix, route)
        avg_cost = _tour_cost_value(avg_matrix, route)

        rows.append(
            {
                "deterministic_route": format_tour(route),
                "uncertain_route": format_tour(route) if in_avg else "Not found",
                "deterministic_cost": _format_scalar_value(det_cost),
                "uncertain_cost": _format_scalar_value(avg_cost),
                "extra_cost": _format_scalar_value(avg_cost - avg_opt_cost) if np.isfinite(avg_opt_cost) else "Not found",
                "deterministic_individual_route_costs": _format_route_edge_costs(det_matrix, route),
                "uncertain_individual_route_costs": _format_route_edge_costs(avg_matrix, route),
            }
        )

    def add_avg_only_row(route_tuple):
        route = list(route_tuple)
        avg_cost = _tour_cost_value(avg_matrix, route)

        rows.append(
            {
                "deterministic_route": "Not found",
                "uncertain_route": format_tour(route),
                "deterministic_cost": "Not found",
                "uncertain_cost": _format_scalar_value(avg_cost),
                "extra_cost": "Not found",
                "deterministic_individual_route_costs": "Not found",
                "uncertain_individual_route_costs": _format_route_edge_costs(avg_matrix, route),
            }
        )

    for route_tuple in common_routes:
        add_det_row(route_tuple)

    for route_tuple in det_only_routes:
        add_det_row(route_tuple)

    for route_tuple in avg_only_routes:
        add_avg_only_row(route_tuple)

    return rows


def _format_route_equivalency_table(rows, max_display=10):
    """Render the route comparison table as a polished aligned block."""
    headers = [
        "row",
        "Det Route",
        "Unc Route",
        "Det Cost",
        "Unc Cost",
        "Extra cost if followed the det route",
        "Det Individual Route Costs",
        "Unc Individual Route Costs",
    ]
    display_rows = rows[:max_display]

    def _wrap_header_text(text, max_width):
        """Wrap header text without changing its characters."""
        text = str(text)
        if max_width <= 0:
            return [text]
        if len(text) <= max_width:
            return [text]

        words = text.split()
        lines = []
        current = words[0]
        for word in words[1:]:
            candidate = current + " " + word
            if len(candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    table_rows = []
    for idx, row in enumerate(display_rows, start=1):
        table_rows.append(
            [
                str(idx),
                row["deterministic_route"],
                row["uncertain_route"],
                row["deterministic_cost"],
                row["uncertain_cost"],
                row["extra_cost"],
                row["deterministic_individual_route_costs"],
                row["uncertain_individual_route_costs"],
            ]
        )

    widths = []
    for col_idx in range(len(headers)):
        data_width = max((len(row[col_idx]) for row in table_rows), default=0)
        widths.append(max(1, data_width))

    align_right = {0, 3, 4, 5}

    def _render_cell(text, col_idx):
        if col_idx in align_right:
            return f"{text:>{widths[col_idx]}}"
        return f"{text:<{widths[col_idx]}}"

    def _header_needed_width(header_text, base_width):
        words = header_text.split()
        width = max(base_width, max((len(word) for word in words), default=len(header_text)))

        def _header_line_count(test_width):
            line_count = 1
            current_len = 0
            for word in words:
                word_len = len(word)
                if current_len == 0:
                    current_len = word_len
                elif current_len + 1 + word_len <= test_width:
                    current_len += 1 + word_len
                else:
                    line_count += 1
                    current_len = word_len
            return line_count

        while _header_line_count(width) > 4:
            width += 1
        return width

    for col_idx, header in enumerate(headers):
        widths[col_idx] = _header_needed_width(header, widths[col_idx])

    header_blocks = [_wrap_header_text(headers[i], widths[i]) for i in range(len(headers))]
    max_header_lines = max(len(block) for block in header_blocks)

    lines = []
    for header_line_idx in range(max_header_lines):
        rendered_headers = []
        for col_idx, block in enumerate(header_blocks):
            text = block[header_line_idx] if header_line_idx < len(block) else ""
            rendered_headers.append(f"{text:^{widths[col_idx]}}")
        lines.append(" | ".join(rendered_headers))

    lines.append("-+-".join("-" * widths[i] for i in range(len(headers))))

    for row in table_rows:
        lines.append(" | ".join(_render_cell(row[i], i) for i in range(len(headers))))

    if len(rows) > max_display:
        lines.append(
            f"... truncated ({len(rows) - max_display} more row(s); increase max_display to show them)"
        )

    return lines


def _print_trial_summary(method, n_repetitions, det_cost, avg_cost, det_tours, avg_tours, det_matrix, avg_matrix, avg_opt_cost, max_display=10):
    """Print the compact post-preview summary requested by the experiment output."""
    print(f"#Trial repetitions = {n_repetitions}")
    print(f"Method = {method}")
    print()
    print(f"{'-' * 72}")
    print("  Optimal solutions:")
    print(f"  Optimal Deterministic tour cost: {det_cost:.2f}")
    print(f"  Optimal Uncertain     tour cost: {avg_cost:.2f}")
    print()
    print("  Deterministic and Uncertain routes equivalency table:")
    print()
    for line in _format_route_equivalency_table(
        _build_route_equivalency_rows(det_tours, avg_tours, det_matrix, avg_matrix, avg_opt_cost),
        max_display=max_display,
    ):
        print(line)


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
    """Run TSP solver on one instance and print results with timing.

    Parameters
    ----------
    return_tables : bool
        If True, also return the computed Held-Karp DP table for the
        environment's stochastic duration matrix.
    """
    env = TSPEnvironment(
        duration_matrix,
        potential_uncertainty_matrix=potential_uncertainty_matrix,
        uncertain_routes=uncertain_routes,
        uncertainty_scale=uncertainty_scale,
        uncertainty_symmetric=uncertainty_symmetric,
        seed=seed,
    )
    agent = TSP_DP_Agent(env)

    start = time.perf_counter()
    cost, tours = agent.solve(method=method, max_tours=max_tours)
    elapsed = time.perf_counter() - start

    dp_table = _compute_held_karp_dp_table(env.stochastic_duration_matrix)

    for t in tours:
        assert env.validate_tour(t), f"Invalid tour: {t}"
        assert abs(env.tour_cost(t) - cost) < _EPS, (
            f"Cost mismatch: tour_cost={env.tour_cost(t)}, expected={cost}"
        )

    if return_tables:
        return cost, tours, elapsed, dp_table
    return cost, tours, elapsed, None


def run_DP_experiment(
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
    n_repetitions=5,
):
    """Run a deterministic DP solve and then average repeated uncertain DP tables.

    The first run is always a deterministic baseline with zero uncertainty.
    Then the uncertain problem is solved ``n_repetitions`` times with distinct
    seed values. The corresponding DP-table elements are averaged element-wise
    and their sample variances are recorded in ``DP_table_mean`` and
    ``DP_table_var``.

    Returns
    -------
    dict
        A dictionary with the deterministic result, the averaged result, and
        the mean/variance DP tables.
    """
    n_cities = len(duration_matrix)

    # Memory controller:
    # For this fixed n, we allocate a DP table for:
    # - 1 deterministic run
    # - n_repetitions uncertain runs
    total_dp_runs = 1 + int(n_repetitions)
    free_bytes = TSP_DP_Agent.get_free_os_memory_bytes()
    per_run_bytes = int(TSP_DP_Agent.dp_memory_estimation(n_cities, method=method).get("bytes", 0))
    needed_bytes = per_run_bytes * int(max(1, total_dp_runs))

    if free_bytes > 0 and needed_bytes > free_bytes:
        gb_needed = needed_bytes / (1024**3)
        gb_free = free_bytes / (1024**3)
        print(
            f"!!!Memory not enough to run the DP solution!!! Needed memory: {gb_needed:.2f} GB <-> Free OS memory: {gb_free:.2f} GB."
        )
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
    print("  DP experiment with repeated uncertainty averaging")
    print(f"{'=' * 65}")
    print(f"  ({n_cities} cities) — deterministic vs averaged uncertainty")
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

    uncertain_duration_matrix = preview_env.stochastic_duration_matrix

    deterministic_label = f"{label} — deterministic baseline"
    det_cost, det_tours, det_elapsed, det_dp_table = run_single_DP_experiment(
        duration_matrix,
        deterministic_label,
        method=method,
        max_tours=max_tours,
        max_display=max_display,
        potential_uncertainty_matrix=np.zeros_like(duration_matrix, dtype=float),
        uncertain_routes=None,
        uncertainty_scale=0.0,
        uncertainty_symmetric=uncertainty_symmetric,
        seed=seed,
        return_tables=True,
    )

    repetition_results = []
    repetition_tables = []

    for rep in range(n_repetitions):
        rep_seed = rep if seed is None else seed + rep
        rep_label = f"{label} — uncertain repetition {rep + 1}/{n_repetitions} (seed={rep_seed})"
        rep_cost, rep_tours, rep_elapsed, rep_dp_table = run_single_DP_experiment(
            duration_matrix,
            rep_label,
            method=method,
            max_tours=max_tours,
            max_display=max_display,
            potential_uncertainty_matrix=potential_uncertainty_matrix,
            uncertain_routes=uncertain_routes,
            uncertainty_scale=uncertainty_scale,
            uncertainty_symmetric=uncertainty_symmetric,
            seed=rep_seed,
            return_tables=True,
        )
        repetition_results.append(
            {
                "seed": rep_seed,
                "cost": rep_cost,
                "tours": rep_tours,
                "elapsed": rep_elapsed,
            }
        )
        repetition_tables.append(np.asarray(rep_dp_table, dtype=float))

    stacked = np.stack(repetition_tables, axis=0)
    valid_counts = np.sum(np.isfinite(stacked), axis=0)

    DP_table_mean = np.full(stacked.shape[1:], np.nan, dtype=float)
    np.divide(
        np.nansum(stacked, axis=0),
        valid_counts,
        out=DP_table_mean,
        where=valid_counts > 0,
    )

    DP_table_var = np.full(stacked.shape[1:], np.nan, dtype=float)
    if n_repetitions > 1:
        centered = np.where(np.isfinite(stacked), stacked - DP_table_mean, 0.0)
        sumsq = np.nansum(centered ** 2, axis=0)
        np.divide(
            sumsq,
            valid_counts - 1,
            out=DP_table_var,
            where=valid_counts > 1,
        )
    else:
        DP_table_var = np.where(valid_counts > 0, 0.0, np.nan)

    avg_cost, avg_tours = _extract_optimal_tours_from_dp_table(
        uncertain_duration_matrix,
        DP_table_mean,
        max_tours=max_tours,
    )

    avg_solution_source = "DP_table_mean backtracking"
    if not avg_tours or not np.isfinite(avg_cost):
        avg_env = TSPEnvironment(
            uncertain_duration_matrix,
            potential_uncertainty_matrix=np.zeros_like(uncertain_duration_matrix, dtype=float),
            uncertain_routes=[],
            uncertainty_scale=0.0,
            uncertainty_symmetric=uncertainty_symmetric,
            seed=seed,
        )
        avg_agent = TSP_DP_Agent(avg_env)
        avg_cost, avg_tours = avg_agent.solve(method=method, max_tours=max_tours)
        avg_solution_source = "direct solve on averaged stochastic matrix"

    _print_trial_summary(
        method=method,
        n_repetitions=n_repetitions,
        det_cost=det_cost,
        avg_cost=avg_cost,
        det_tours=det_tours,
        avg_tours=avg_tours,
        det_matrix=duration_matrix,
        avg_matrix=uncertain_duration_matrix,
        avg_opt_cost=avg_cost,
        max_display=max_display,
    )

    return {
        "deterministic": {
            "cost": det_cost,
            "tours": det_tours,
            "elapsed": det_elapsed,
            "dp_table": det_dp_table,
        },
        "average": {
            "cost": avg_cost,
            "tours": avg_tours,
            "dp_table_mean": DP_table_mean,
            "dp_table_var": DP_table_var,
            "repetitions": repetition_results,
        },
    }


# Backward compatibility for older call sites.
run_single_experiment = run_single_DP_experiment


def run_scaling_experiments(sizes, method="bottom_up", seed=42, time_limit=300):
    """Run the solver on random instances of increasing size."""
    results = []
    for n in sizes:
        # Memory controller:
        # scaling experiments do a single DP solve per n, so total_dp_runs=1
        if TSP_DP_Agent.maybe_warn_and_should_skip(n=n, method=method, total_dp_runs=1):
            results.append((n, None, None, 0.0, 0, "MemoryNotEnough"))
            break

        env = TSPEnvironment.random_instance(n, seed=seed)
        agent = TSP_DP_Agent(env)

        print(f"\n{'=' * 65}")
        print(f"  Random instance  n={n}  (seed={seed}, method={method})")
        print(f"{'=' * 65}")

        est = TSP_DP_Agent.dp_memory_estimation(n, method=method)
        tracemalloc.start()
        start = time.perf_counter()
        try:
            cost, tours = agent.solve(method=method, max_tours=50)
            elapsed = time.perf_counter() - start
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            print(f"Optimal cost : {cost}")
            print(f"# optimal tours: {len(tours)}")
            for t in tours[:5]:
                print(f"  {format_tour(t)}")
            if len(tours) > 5:
                print(f"  ... and {len(tours) - 5} more")
            print(f"Computing time: {elapsed:.6f} s")
            print(f"Peak RAM (measured): {peak_bytes / 1024**2:.2f} MB  |  estimated: {est['MB']:.2f} MB")
            results.append((n, cost, len(tours), elapsed, peak_bytes, "OK"))

        except MemoryError:
            elapsed = time.perf_counter() - start
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(f"  MemoryError after {elapsed:.2f} s  (peak RAM: {peak_bytes / 1024**2:.2f} MB)")
            results.append((n, None, None, elapsed, peak_bytes, "MemoryError"))
            break
        except KeyboardInterrupt:
            elapsed = time.perf_counter() - start
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(f"  Interrupted after {elapsed:.2f} s  (peak RAM: {peak_bytes / 1024**2:.2f} MB)")
            results.append((n, None, None, elapsed, peak_bytes, "Interrupted"))
            break

    return results


def print_summary_table(results):
    """Print a summary table of scaling experiments."""
    print(f"\n{'=' * 65}")
    print("  Summary of Scaling Experiments")
    print(f"{'=' * 65}")
    print(f"{'n':>5} | {'Opt. Cost':>10} | {'# Tours':>8} | {'Time (s)':>12} | {'Peak RAM(MB)':>13} | {'Status'}")
    print("-" * 80)
    for n, cost, ntours, t, peak_bytes, status in results:
        c = str(cost) if cost is not None else "N/A"
        nt = str(ntours) if ntours is not None else "N/A"
        ram = f"{peak_bytes / 1024**2:.2f}" if peak_bytes is not None else "N/A"
        print(f"{n:>5} | {c:>10} | {nt:>8} | {t:>12.6f} | {ram:>13} | {status}")


def main():

    unc_mat4 = [
        [0, 9.1, 1.8, 8.0],
        [2.7, 0, 8.4, 4.3],
        [9.0, 1.7, 0, 2.2],
        [7.4, 6.2, 4.0, 0],
    ]


    unc_mat5 = [
        [0, 2.0, 4.6, 9.0, 2.7],
        [3.1, 0, 6.0, 1.3, 6.0],
        [2.5, 4.8, 0, 3.2, 1.9],
        [9.0, 6.4, 2.1, 0, 4.3],
        [5.1, 3.0, 1.8, 8.4, 0],
    ]

#    unc_routes4 = [(1, 2), (1, 3)]
#    unc_routes5 = [(1, 2), (1, 3)]
    unc_routes4 = [(1, 2), (1, 3)]
    unc_routes5 = []


    # ---- 1. Assignment example (4 cities) ----------------------------
    
    d_example = [
        [0, 8.0, 13, 16.0],
        [8.0, 0, 4.0, 7.0 ],
        [13, 4.0, 0,  8.0 ],
        [16.0, 7.0, 8.0,0 ],
    ]
    
    # result = run_single_DP_experiment(
    #     d_example,
    #     "Example (4 cities)",
    #     method="bottom_up",
    #     potential_uncertainty_matrix=unc_mat4,
    #     uncertain_routes=None,
    # )
    # print_uncertainty_comparison("Assignment Example (4 cities)", result)

    # ---- 2. Lecture example (5 cities, Ref: slide 17) -----------------
    d_lecture = [
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ]
    result = run_single_DP_experiment(
        d_lecture,
        "Example (5 cities)",
        method="bottom_up",
        potential_uncertainty_matrix=unc_mat5,
        uncertain_routes=unc_routes5,
        
    )
    # print_uncertainty_comparison("Example (5 cities)", result)

    # ---- 3. Same instances with top-down (Ref: slides 19-21) ----------
    # result = run_single_DP_experiment(
    #     d_example,
    #     "Assignment Example — Top-down",
    #     method="top_down",
    #     potential_uncertainty_matrix=unc_mat4,
    #     uncertain_routes=unc_routes4,
    # )
    # print_uncertainty_comparison("Assignment Example — Top-down", result)

    # result = run_single_DP_experiment(
    #     d_lecture,
    #     "Example — Top-down - 5 cities",
    #     method="top_down",
    #     potential_uncertainty_matrix=unc_mat5,
    #     uncertain_routes=unc_routes5,
    # )
    # print_uncertainty_comparison("Example — Top-down - 5 cities", result)

    return
    # ---- 4. Scaling experiments (random symmetric instances) ----------
    sizes = [6, 8, 10, 12, 15, 20, 25]  # 26 is likely too large for 64GB RAM, but we can try up to 25
    results_bu = run_scaling_experiments(sizes, method="bottom_up", seed=42)
    print_summary_table(results_bu)

    # ---- 5. Top-down scaling (comparison idea, Ref: slide 18) ----------
    sizes_td = [n for n, _, _, _, _, s in results_bu if s == "OK"]
    results_td = run_scaling_experiments(sizes_td, method="top_down", seed=42)
    print_summary_table(results_td)

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()
