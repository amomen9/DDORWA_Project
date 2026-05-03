"""
Experiment.py - Main entry point for TSP Dynamic Programming experiments.

Runs the Held-Karp solver on example instances and random instances of
increasing size, reporting optimal solutions and computing times.

References: Section 5.3 (slides 16-17), Section 5.4 (slides 19-21),
and method comparison note on slide 18.
"""

import time
from Environment import TSPEnvironment
from Agent import TSPAgentDP
from mylibrary import format_tour


def run_single_experiment(dist_matrix, label, method="bottom_up", max_tours=100, max_display=10):
    """Run TSP solver on one instance and print results with timing."""
    env = TSPEnvironment.from_matrix(dist_matrix)
    agent = TSPAgentDP(env)

    print(f"\n{'=' * 65}")
    print(f"  {label}")
    print(f"  Cities: {env.get_num_cities()}   Method: {method}")
    print(f"{'=' * 65}")
    print(env)

    start = time.perf_counter()
    cost, tours = agent.solve(method=method, max_tours=max_tours)
    elapsed = time.perf_counter() - start

    print(f"\nOptimal cost : {cost}")
    print(f"# optimal tours found: {len(tours)}")
    for i, t in enumerate(tours[:max_display]):
        print(f"  {format_tour(t)}")
    if len(tours) > max_display:
        print(f"  ... and {len(tours) - max_display} more")
    print(f"Computing time: {elapsed:.6f} s")

    # Quick validation
    for t in tours:
        assert env.validate_tour(t), f"Invalid tour: {t}"
        assert env.tour_cost(t) == cost, (
            f"Cost mismatch: tour_cost={env.tour_cost(t)}, expected={cost}"
        )

    return cost, tours, elapsed


def run_scaling_experiments(sizes, method="bottom_up", seed=42, time_limit=300):
    """Run the solver on random instances of increasing size."""
    results = []
    for n in sizes:
        env = TSPEnvironment.random_instance(n, seed=seed)
        agent = TSPAgentDP(env)

        print(f"\n{'=' * 65}")
        print(f"  Random instance  n={n}  (seed={seed}, method={method})")
        print(f"{'=' * 65}")

        start = time.perf_counter()
        try:
            cost, tours = agent.solve(method=method, max_tours=50)
            elapsed = time.perf_counter() - start

            print(f"Optimal cost : {cost}")
            print(f"# optimal tours: {len(tours)}")
            for t in tours[:5]:
                print(f"  {format_tour(t)}")
            if len(tours) > 5:
                print(f"  ... and {len(tours) - 5} more")
            print(f"Computing time: {elapsed:.6f} s")
            results.append((n, cost, len(tours), elapsed, "OK"))

        except MemoryError:
            elapsed = time.perf_counter() - start
            print(f"  MemoryError after {elapsed:.2f} s")
            results.append((n, None, None, elapsed, "MemoryError"))
            break
        except KeyboardInterrupt:
            elapsed = time.perf_counter() - start
            print(f"  Interrupted after {elapsed:.2f} s")
            results.append((n, None, None, elapsed, "Interrupted"))
            break

    return results


def print_summary_table(results):
    """Print a summary table of scaling experiments."""
    print(f"\n{'=' * 65}")
    print("  Summary of Scaling Experiments")
    print(f"{'=' * 65}")
    print(f"{'n':>5} | {'Opt. Cost':>10} | {'# Tours':>8} | {'Time (s)':>12} | {'Status'}")
    print("-" * 65)
    for n, cost, ntours, t, status in results:
        c = str(cost) if cost is not None else "N/A"
        nt = str(ntours) if ntours is not None else "N/A"
        print(f"{n:>5} | {c:>10} | {nt:>8} | {t:>12.6f} | {status}")


def main():
    print("=" * 65)
    print("  TSP Dynamic Programming Solver — Experiment Runner")
    print("=" * 65)

    # ---- 1. Assignment example (4 cities) ----------------------------
    d_example = [
        [0, 10, 12, 19],
        [10, 0, 5, 7],
        [12, 5, 0, 9],
        [19, 7, 9, 0],
    ]
    run_single_experiment(d_example, "Assignment Example (4 cities)", method="bottom_up")

    # ---- 2. Lecture example (5 cities, Ref: slide 17) -----------------
    d_lecture = [
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ]
    run_single_experiment(d_lecture, "Lecture Example (5 cities)", method="bottom_up")

    # ---- 3. Same instances with top-down (Ref: slides 19-21) ----------
    run_single_experiment(d_example, "Assignment Example — Top-down", method="top_down")
    run_single_experiment(d_lecture, "Lecture Example — Top-down", method="top_down")

    # ---- 4. Scaling experiments (random symmetric instances) ----------
    sizes = [6] #[6, 8, 10, 12, 15, 18, 20]
    results_bu = run_scaling_experiments(sizes, method="bottom_up", seed=42)
    print_summary_table(results_bu)

    # ---- 5. Top-down scaling (comparison idea, Ref: slide 18) ----------
    sizes_td = [n for n, _, _, _, s in results_bu if s == "OK"]
    results_td = run_scaling_experiments(sizes_td, method="top_down", seed=42)
    print_summary_table(results_td)

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()
