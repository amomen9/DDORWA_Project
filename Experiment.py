"""
Experiment.py - Main entry point for TSP Dynamic Programming experiments.

Runs the Held-Karp solver on example instances and random instances of
increasing size, reporting optimal solutions and computing times.

References: Section 5.3 (slides 16-17), Section 5.4 (slides 19-21),
and method comparison note on slide 18.
"""

import sys
import time
import tracemalloc

_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    _reconfigure(encoding="utf-8")

from TSP_DP_Agent import TSP_DP_Agent
from Environment import TSPEnvironment
from mylibrary import format_tour
from train_classic_DP import run_DP_experiment


def run_scaling_experiments(sizes, method="bottom_up", seed=42, time_limit=300):
    """Run the solver on random instances of increasing size."""
    results = []
    for n in sizes:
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


def print_uncertainty_comparison(label, result):
    """Print deterministic and averaged uncertain DP results side by side."""
    det = result["deterministic"]
    avg = result["average"]

    print(f"\n{'=' * 72}")
    print(f"  {label} — deterministic vs averaged uncertainty")
    print(f"{'=' * 72}")
    print(f"Deterministic cost : {det['cost']}")
    print(f"Averaged cost       : {avg['cost']}")
    print(f"Cost delta          : {avg['cost'] - det['cost']:+.6f}" if det["cost"] is not None and avg["cost"] is not None else "Cost delta          : N/A")

    print("\nDeterministic tour(s):")
    for t in det["tours"][:5]:
        print(f"  {format_tour(t)}")
    if len(det["tours"]) > 5:
        print(f"  ... and {len(det['tours']) - 5} more")

    print("\nAveraged uncertainty tour(s):")
    for t in avg["tours"][:5]:
        print(f"  {format_tour(t)}")
    if len(avg["tours"]) > 5:
        print(f"  ... and {len(avg['tours']) - 5} more")

    print("\nDP table stats:")
    print(f"  Mean table shape: {avg['dp_table_mean'].shape}")
    print(f"  Var table shape : {avg['dp_table_var'].shape}")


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
    unc_routes5 = [(i, j) for i in range(1, 6) for j in range(1, 6) if i != j]


    # ---- 1. Assignment example (4 cities) ----------------------------
    
    d_example = [
        [0, 8.0, 13, 16.0],
        [8.0, 0, 4.0, 7.0 ],
        [13, 4.0, 0,  8.0 ],
        [16.0, 7.0, 8.0,0 ],
    ]
    
    # result = run_DP_experiment(
    #     d_example,
    #     "Example (4 cities)",
    #     method="bottom_up",
    #     potential_uncertainty_matrix=unc_mat4,
    #     uncertain_routes=None,
    #     n_repetitions=10,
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
    result = run_DP_experiment(
        d_lecture,
        "Example (5 cities)",
        method="bottom_up",
        potential_uncertainty_matrix=unc_mat5,
        uncertain_routes=unc_routes5,
        n_repetitions=1,
    )
    # print_uncertainty_comparison("Example (5 cities)", result)

    # ---- 3. Same instances with top-down (Ref: slides 19-21) ----------
    # result = run_DP_experiment(
    #     d_example,
    #     "Assignment Example — Top-down",
    #     method="top_down",
    #     potential_uncertainty_matrix=unc_mat4,
    #     uncertain_routes=unc_routes4,
    #     n_repetitions=10,
    # )
    # print_uncertainty_comparison("Assignment Example — Top-down", result)

    # result = run_DP_experiment(
    #     d_lecture,
    #     "Example — Top-down - 5 cities",
    #     method="top_down",
    #     potential_uncertainty_matrix=unc_mat5,
    #     uncertain_routes=unc_routes5,
    #     n_repetitions=10,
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
