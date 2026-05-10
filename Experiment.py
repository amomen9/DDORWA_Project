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
import numpy as np

_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    _reconfigure(encoding="utf-8")

from TSP_DP_Agent import TSP_DP_Agent
from Environment import TSPEnvironment
from mylibrary import format_tour
from mylibrary import generate_random_potential_uncertainty_matrix, generate_random_duration_matrix
from TSP_solve_classic_DP import run_single_DP_experiment



def run_scaling_experiments(sizes, method="bottom_up", seed=42, time_limit=300):
    """Run the solver on random instances of increasing size."""
    results = []
    for n in sizes:
        # Memory controller: estimate total DP memory needs and skip DP solve if it exceeds free RAM.
        # total_dp_runs=1 because scaling experiments run DP once per n.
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
            cost, tours = agent.solve(method=method, max_optimal_tours=50)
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


def Test_TSP_DP():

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

    #unc_routes4 = [(1, 2), (1, 3)]
    #unc_routes5 = [(1, 2), (1, 3)]
    #unc_routes4 = [(1, 2), (1, 3)]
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
    n_cities = 5
    # Random instance
    env = TSPEnvironment(
            n_cities=n_cities,
            duration_matrix=d_example, #generate_random_duration_matrix(n=n_cities, min_durn=n_cities/2, max_durn=n_cities*5, symmetric=True, seed=None),
            potential_uncertainty_matrix=None,
            uncertain_routes=[(1, 2), (1, 3)],
            uncertainty_scale=0.0,
            uncertainty_symmetric=True,
            initialize_model=True,
            seed=None,                     
        )                 
    
    #duration_mat = TSPEnvironment.random_instance(
    #    n=5, min_durn=10, max_durn=30, symmetric=True, seed=42).duration_matrix
    print("TSP duration matrix for policy-based training:\n")
    print("duration_matrix:\n", env.duration_matrix, "\n\n")
    print("potential_uncertainty_matrix:\n", env.potential_uncertainty_matrix,"\n\n")
    print("stochastic_duration_matrix:\n", env.stochastic_duration_matrix, "\n\n")
    print("expected_stochastic_duration_matrix:\n", env.expected_stochastic_duration_matrix, "\n\n")
    # max_uncertainty = np.max(env.stochastic_duration_matrix)
    # potential_uncertainty_matrix = generate_random_potential_uncertainty_matrix(
    #     duration_matrix=duration_mat,
    #     min_uncertainty=0.0,
    #     max_uncertainty=max_uncertainty,
    #     uncertainty_scale=0.3,
    #     uncertainty_symmetric=True,
    #     seed=42,
    # )
    print(f"Effective noise matrix for policy-based training:\n\n{env.effective_noise_matrix}\n")

    result = None
    if env.initialize_model:
        result = run_single_DP_experiment(
            env=env,
            method="bottom_up",
            max_optimal_tours=50,
            max_equivalency_table_rows=100,
            seed=None
        )
    
    # ---- 2. Lecture example (5 cities, Ref: slide 17) -----------------
    # d_lecture = [
    #     [0, 10, 12, 19, 8],
    #     [10, 0, 5, 7, 11],
    #     [12, 5, 0, 9, 7],
    #     [19, 7, 9, 0, 3],
    #     [8, 11, 7, 3, 0],
    # ]
    # print("OK", result["deterministic"]["cost"], result["average"]["cost"])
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

    

    # ---- 4. Scaling experiments (random symmetric instances) ----------
    #sizes = [6, 8, 10, 12]#, 15, 20, 25]  # 26 is likely too large for 64GB RAM, but we can try up to 25
    #results_bu = run_scaling_experiments(sizes, method="bottom_up", seed=42)
    #print_summary_table(results_bu)

    # # ---- 5. Top-down scaling (comparison idea, Ref: slide 18) ----------
    # sizes_td = [n for n, _, _, _, _, s in results_bu if s == "OK"]
    # results_td = run_scaling_experiments(sizes_td, method="top_down", seed=42)
    # print_summary_table(results_td)

    """REINFORCE / AC / A2C training on the 5x5 lecture TSP matrix from
    ``Test_TSP_DP``. The hyperparameter and global-config dicts mirror
    ``CartPole_PolicyBased/Experiment.py`` exactly; only the env (a fixed
    5x5 TSP instance) and ``max_episode_length`` (n+1 for TSP termination
    once all cities are visited) differ.
    """
    from functions import run_selected_experiments

    ## ---- 5x5 lecture matrix (same instance as Test_TSP_DP) ------------
    #duration_mat = [
    #    [0, 10, 12, 19, 8],
    #    [10, 0, 5, 7, 11],
    #    [12, 5, 0, 9, 7],
    #    [19, 7, 9, 0, 3],
    #    [8, 11, 7, 3, 0],
    #]

    ## duration_mat = [[x * 10 for x in row] for row in duration_mat]
    ## duration_mat = TSPEnvironment.random_instance(
    ##     n=20, min_durn=2, max_durn=50, symmetric=True, seed=None).duration_matrix
    ## print(duration_mat)

    #################[ Global Parameters ]################
    global_config = {
        "n_repetitions": 1,                 # Default: 5
        # Plotting parameters
        "benchmark_curve": 1,               # Default: 1, choose one: 1 or 2 for the benchmark CSV (BaselineDataCartPole_run1.csv or BaselineDataCartPole_run2.csv).
        "benchmark_name": "Baseline",
        "plot_smoothing_window": [1, 101, 201, 251, 351],  # Use multiple values to plot multiple curves. Default: [1, 51, 101, 201, 251, 301]. Set to [1] to skip smoothing.
        "curve_confidence_interval": 0.6,   # Curve shading confidence interval. Default: 0.95. Set to 0 to skip CI shading.
        "curve_shaded_area_opacity": 0.05,  # Opacity of the shaded area for confidence intervals. Default: 0.05 (5% opacity).
        "use_existing_disk_data": True,      # Whether to use existing data (.xlsx files) from disk if exists.
        "curve_plot": True,                # Show learning curve plot window at the end.
        "animation_plot": False,            # Show CartPole animation at the end.
        "TSP_Optimal_Cost": None if result is None else result["average"]["cost"],  # Replace with the actual optimal cost for the given TSP instance
        # Environment
        "Environment": env,                 # TSPEnvironment instance to use for all experiments. If None, each experiment will create its own random environment instance.    
        "n_timesteps": 100000,              # Total number of training timesteps. Default: 1000000.
        "eval_interval": 250,
        "max_episode_length": env.n_cities + 1,  # TSP truncation: n+1 steps cover the full tour (n-1 city visits + return to depot).
        "base_seed": 42,                    # Base seed for env and agent initialization. Each repetition will use a different seed derived from this base seed (e.g., base_seed + repetition_index).
        # TSP-specific: fixed duration matrix used by every repetition's env
        "baseline_model": "A2C"          # Choose one: "REINFORCE", "AC", "A2C", "DQN", or "NONE" to use as baseline for the curve plot. Default: "A2C". Set to None to skip baseline curve plotting.   
    }
    ################[ End Global Parameters ]################


    ###############[ Training hyperparameters ]##############
    # ------------- Algorithm Type: REINFORCE hyperparameters (optimal) ----
    include_REINFORCE_in_training = True
    reinforce_config = {
        "gamma": [0.99],                # list of discount factors to sweep
        "actor_lr": [0.001],            # actor learning rate(s) to sweep
        "actor_hidden_nn": [[32, 32]],   # list of NN architectures to sweep
        "legend_parameters": {          # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha:$ ", True],
            "actor_hidden_nn": [r"Actor NN: ", True],
        },
    }
    # ------------- End REINFORCE hyperparameters -----------

    # ------------- Algorithm Type: AC hyperparameters (optimal) ----
    include_AC_in_training = True
    ac_config = {
        "gamma": [0.99],
        "actor_lr": [0.001],                   # 2D actor learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]],         # 2D list of NN architectures to sweep
        "critic_lr": [0.001],                  # critic learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],      # critic NN architectures to sweep
        "TN_step": [10],                 # list of n-step returns to sweep (Target Network). Default: [10]. Set to [1] to skip n-step return trials.
        "legend_parameters": {                 # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "actor_hidden_nn": [r"Actor NN: ", True],
            "critic_lr": [r"Critic $\beta$: ", True],
            "critic_hidden_nn": [r"Critic NN: ", True],
            "TN_step": [r"TN Step: ", False],
        },
    }
    # ------------- End AC hyperparameters -----------

    # ------------- Algorithm Type: A2C hyperparameters (optimal) ----
    include_A2C_in_training = False
    a2c_config = {
        "gamma": [0.99],                # list of discount factors to sweep
        "actor_lr": [0.0004],          # policy learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]],        # list of NN architectures to sweep for policy network
        "critic_lr": [0.01],        # value function learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],  # list of NN architectures to sweep for value function network
        "TN_step": [10],                 # list of n-step returns to sweep (Target Network). Default: [10]. Set to [1] to skip n-step return trials.
        "legend_parameters": {          # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "critic_lr": [r"Critic $\beta$: ", True],
            "actor_hidden_nn": [r"Actor NN: ", True],
            "critic_hidden_nn": [r"Critic NN: ", True],
            "TN_step": [r"TN Step: ", False],
        },
    }
    # ------------- End A2C hyperparameters -----------

    # Using DQN implementation from the previous assignment (existing in the assignment2_repo directory)
    # ------------- Algorithm: DQN hyperparameters (optimal) ----
    include_DQN_in_training = False
    dqn_config = {
        "gamma": 0.99,
        "learning_rate": [0.001],
        "nn_hidden_layer_widths": [[128, 128]],
        "exploration_method": "egreedy",
        "epsilons": [0.05],
        "epsilon_start": 0.05,
        "epsilon_end": 0.05,
        "epsilon_decay": 1,             # 0.9995,
        "epsilon_decay_interval": 0,    # 0,    # Default: 0, Optimal: 1 - Set to 0 to skip epsilon decay trials.
        "softmax_temps": [1.0, 0.5, 0.1],
        "TN_active": [True],
        "TN_step": [100],
        "ER_active": [True],
        "ER_replay_buffer_size": 80000,
        "ER_batch_size": [64],
        "ER_min_replay_size": 2000,
        "ER_sample_train_frequency": [1],
        "ER_replay_ratio": 1.0,
        "legend_parameters": {              # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "learning_rate": [r"$\alpha$: ", True],
            "nn_hidden_layer_widths": [r"NN Widths: ", True],
            "exploration_method": [r"Exp Method: ", False],
            "epsilons": [r"$\epsilon$: ", True],
            "epsilon_start": [r"$\epsilon$ Start: ", False],
            "epsilon_end": [r"$\epsilon$ End: ", False],
            "epsilon_decay": [r"$\epsilon$ decay: ", False],
            "epsilon_decay_interval": [r"$\epsilon$ decay int: ", False],
            "softmax_temps": [r"softmax $\tau$: ", False],
            "TN_active": [r"TN: ", True],
            "TN_step": [r"TN Step: ", False],
            "ER_active": [r"ER: ", True],
            "ER_replay_buffer_size": [r"Buff Size: ", False],
            "ER_batch_size": [r"Batch Size: ", False],
            "ER_min_replay_size": [r"Min Rep: ", False],
            "ER_sample_train_frequency": [r"Train Freq: ", False],
            "ER_replay_ratio": [r"Rep Ratio: ", False],
        },
    }
    # ------------- End DQN hyperparameters -----------
    ##########################################################

    # If `baseline_model` is set in global_config, the named algorithm is the
    # source of the benchmark curve and is force-included in training,
    # overriding whatever value the corresponding include flag was assigned.
    _baseline_model = global_config.get("baseline_model")
    if _baseline_model:
        _baseline_upper = str(_baseline_model).upper()
        if _baseline_upper == "REINFORCE":
            include_REINFORCE_in_training = True
        elif _baseline_upper == "AC":
            include_AC_in_training = True
        elif _baseline_upper == "A2C":
            include_A2C_in_training = True
        elif _baseline_upper == "DQN":
            include_DQN_in_training = True
        elif _baseline_upper != "NONE":
            raise ValueError(
                f"Unknown baseline_model '{_baseline_model}'. "
                "Use one of: REINFORCE, AC, A2C, DQN, NONE (or None)."
            )

    experiments = []
    if include_REINFORCE_in_training:
        experiments.append("REINFORCE")
    if include_AC_in_training:
        experiments.append("AC")
    if include_A2C_in_training:
        experiments.append("A2C")
    if include_DQN_in_training:
        experiments.append("DQN")

    run_selected_experiments(
        experiments,
        global_config=global_config,
        reinforce_config=reinforce_config,
        ac_config=ac_config,
        a2c_config=a2c_config,
        dqn_config=dqn_config,
    )

if __name__ == "__main__":
    # Default to policy-based training to avoid invoking DP scaling
    # (and dp_memory_estimation) when the goal is AC/A2C/DQN/REINFORCE.
    # Usage: python Experiment.py dp
    # mode = sys.argv[1].lower() if len(sys.argv) > 1 else "policy"
    # print(f"Running in mode: {mode}")
    # print(sys.argv)
    Test_TSP_DP()

    
    #if mode in {"dp", "held-karp", "classic_dp"}:
    #    Test_TSP_DP()
    #else:
    #    Test_TSP_Policy_Based()
