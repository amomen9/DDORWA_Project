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
from Library import run_selected_experiments
import copy
    
_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    _reconfigure(encoding="utf-8")

from TSP_DP_Agent import TSP_DP_Agent
from Environment import TSPEnvironment
from Library import format_tour
from Library import generate_random_potential_uncertainty_matrix, generate_random_duration_matrix
from TSP_solve_classic_DP import (
    _build_route_equivalency_rows,
    _format_route_equivalency_table,
    run_single_DP_experiment,
)
from TSP_use_trained_model import evaluate_trained_model_on_matrices, fill_dp_route_match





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
    """Print deterministic and uncertain DP results side by side."""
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


def Test_TSP():
    """DP/ REINFORCE / AC / A2C training on some TSP matrices from
    ``Test_TSP``.
    """
    d_lecture = [
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ]
    unc_mat5 = [
        [0, 2.0, 4.6, 9.0, 2.7],
        [3.1, 0, 6.0, 1.3, 6.0],
        [2.5, 4.8, 0, 3.2, 1.9],
        [9.0, 6.4, 2.1, 0, 4.3],
        [5.1, 3.0, 1.8, 8.4, 0],
    ]
    
    # print_uncertainty_comparison("Assignment Example (4 cities)", result)
    n_cities = 6
    # Random instance
    env = TSPEnvironment(
            n_cities=n_cities,
            duration_matrix=generate_random_duration_matrix(n=n_cities, min_durn=n_cities//2, max_durn=n_cities*5, symmetric=True, seed=None),
            potential_uncertainty_matrix=None,
            uncertain_routes=[(1, 2),(1, 3),(1, 4)],
            uncertainty_scale=0.0,  # Relative scale of uncertainty to expected durations (e.g., 0.1 for 10% noise)
            uncertainty_symmetric=True,
            initialize_dp_table=True, # "noise_matrix" to initialize the model with a noise matrix, "dp-table" to initialize with a DP table, or None/False to skip model initialization.
            initialize_noise=False,
            seed=None,                     
        )                 
    
    #duration_mat = TSPEnvironment.random_instance(
    #    n=5, min_durn=10, max_durn=30, symmetric=True, seed=42).duration_matrix
    print("\nTSP duration matrix for policy-based training:\n", env.duration_matrix, "\n\n")
    print("duration_matrix:\n", env.duration_matrix, "\n\n")
    print("potential_uncertainty_matrix:\n", env.potential_uncertainty_matrix,"\n\n")
    if env.stochastic_duration_matrix is not None:
        print("stochastic_duration_matrix:\n", env.stochastic_duration_matrix, "\n\n")
    print("expected_stochastic_duration_matrix:\n", env.expected_stochastic_duration_matrix, "\n\n")
    # max_uncertainty = np.max(env.stochastic_duration_matrix)
    print(f"Effective noise matrix for policy-based training:\n{env.effective_noise_matrix}\n")

    result = None
    result = run_single_DP_experiment(
        env=env,
        method="bottom_up",
        max_optimal_tours=50,
        max_equivalency_table_rows=100,
        seed=None,
        print_equivalency_table=False,
    )
    env.destroy_state_table()  # Free up memory used by the DP table (not needed for policy-based training)
    dp_env = copy.deepcopy(env)
    env=None  # Free up memory used by the original env
    
    #################[ Global Parameters ]################
    global_config = {
        # General experiment parameters
        "MIN_UNUSED_CPU_CORES": 4,                # Number of CPU cores to leave free (not used for training). Default: 2.
        # Statistics analysis parameters
        "n_repetitions": 20,                 # Default: 5, run every algorithm configuration with this many random seeds and average the learning curves.
        # k_order_aggregation_methods: per-algo post-processing of the n_repetitions raw curves to produce one or more aggregated plot curves.
        # The final set of plotted curves per setting is the Cartesian product across all enabled dimensions; False entries in any
        # `enabled`-style list contribute no curve. Disable entirely with "enabled": [False] to fall back to the ordinary mean curve.
        "k_order_aggregation_methods": {            
            "enabled": [True],                      # Master cartesian dimension. False entries skip their branch. [False] only ⇒ no k-order curves (ordinary n_repetitions mean is used instead).
            "inclusion_or_exclusion_mode": ["inclusion"],     # "inclusion" ⇒ mean only the reps selected by the k-order method; "exclusion" ⇒ mean the complement (reps NOT in the selected set). Applied to k_order_* methods only. 
            "ordering_timesteps": ["n_timesteps"],            # Timestep(s) at which per-rep values are read to rank/cluster the repetitions (closest eval point is used). Ignored by `mean`.
            "mean": [True],                        # Plain mean over all n_repetitions (the ordinary curve). Ignores ordering_timesteps and inclusion_or_exclusion_mode.
            "k_order_max": ([True], [1]),        # (enabled_list, k_list): mean of the top-k reps by value at each ordering_timestep. Each k in k_list produces a separate curve.
            "k_order_min": ([True], [1]),           # (enabled_list, k_list): mean of the bottom-k reps by value at each ordering_timestep.   
            "k_order_median": ([False], [3]),       # (enabled_list, k_list): mean of the k middle reps (centered on the median) by value at each ordering_timestep.
            # (enabled_list, [(num_clusters_list, cluster_choice_or_list), ...]):
            #   Cluster the per-rep values at the ordering_timestep into N proximity clusters via data_cluster() in functions.py.
            #   Each inner pair is cartesian-expanded: every (num_clusters, cluster_choice) combo produces one curve.
            #   cluster_choice ∈ {"min","max","median"} selects which sorted cluster's rep_numbers feed the aggregation.
            "k_order_cluster": ([True], [([5], "max")]),
            "legend_parameters": {                 # [plot label, show flag]
                "enabled": [r"k-agg: ", True],
                "inclusion_or_exclusion_mode": [r"mode: ", True],
                "ordering_timesteps": [r"$t_{\mathrm{ord}}$: ", False],
                "mean": [r"mean", False],
                "k_order_max": [r"$k_{\max}$: ", True],
                "k_order_min": [r"$k_{\min}$: ", True],
                "k_order_median": [r"$k_{\mathrm{med}}$: ", True],
                "k_order_cluster": [r"clust: ", True],
            },
        },
        # Plotting parameters
        "benchmark_curve": 1,               # Default: 1, choose one: 1 or 2 for the benchmark CSV (BaselineDataCartPole_run1.csv or BaselineDataCartPole_run2.csv).
        "benchmark_name": "Baseline",
        "plot_smoothing_window": [1, 101, 201, 251, 351],  # Use multiple values to plot multiple curves. Default: [1, 51, 101, 201, 251, 301]. Set to [1] to skip smoothing.
        "curve_confidence_interval": 0.95,   # Curve shading confidence interval. Default: 0.95. Set to 0 to skip CI shading.
        "curve_shaded_area_opacity": 0.05,  # Opacity of the shaded area for confidence intervals. Default: 0.05 (5% opacity).
        "curve_plot": True,                # Show learning curve plot window at the end.
        "animation_plot": False,            # Show CartPole animation at the end.
        "TSP_Optimal_Cost": None if result is None else result["average"]["cost"],  # Replace with the actual optimal cost for the given TSP instance
        "use_existing_disk_data": False,      # Whether to use existing data (.xlsx files) from disk if exists.
        # Environment
        "Environment": dp_env,                 # TSPEnvironment instance to use for all experiments. If None, each experiment will create its own random environment instance.    
        "n_timesteps": 2e5,              # Total number of training timesteps. Default: 1000000.
        "max_episode_length": dp_env.n_cities + 1,  # TSP truncation: n+1 steps cover the full tour (n-1 city visits + return to depot).
        "base_seed": 42,                    # Base seed for env and agent initialization. Each repetition will use a different seed derived from this base seed (e.g., base_seed + repetition_index).
        # Policy
        "eval_interval": 250,
        "n_eval_episodes": 5,                 # Number of episodes to run for evaluation at each eval_interval.
        # Algorithm selection
        "baseline_model": "REINFORCE",            # Choose one: "REINFORCE", "AC", "A2C", "SAC", "DQN", "PPO", or "NONE" to use as baseline for the curve plot. Default: "A2C". Set to None to skip baseline curve plotting.
        # Using after-training trained-model parameters (appended the result to the DP equivalency table)
        "n_use_trained_model": 10,                  # Episode runs per matrix (det / expected / stochastic) loop.
        "action_selection_method": "sample",        # "argmax" (greedy) or "sample" (categorical sampling).
        "trained_model_reseed_seed": None,         # Seed passed to dp_env.reseed_noise() before the stochastic-matrix loop.
    }
    ################[ End Global Parameters ]################


    ###############[ Training hyperparameters ]##############
    # ------------- Algorithm Type: REINFORCE hyperparameters (optimal) ----
    include_REINFORCE_in_training = True
    reinforce_config = {
        "gamma": [0.99],                # list of discount factors to sweep
        "actor_lr": [0.001],            # actor learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]], #[[32, 32]],   # list of NN architectures to sweep
        "legend_parameters": {          # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha:$ ", True],
            "actor_hidden_nn": [r"ActorNN: ", True],
        },
    }
    # ------------- End REINFORCE hyperparameters -----------

    # ------------- Algorithm Type: AC hyperparameters (optimal) ----
    include_AC_in_training = False
    ac_config = {
        "gamma": [0.99],
        "actor_lr": [0.001],                   # 2D actor learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]],         # 2D list of NN architectures to sweep
        "critic_lr": [0.001],                  # critic learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],      # critic NN architectures to sweep
        "FULL_EPISODE_UPDATES": [True],          # If True, update actor and critic at the end of each episode with the full episode's trajectory. If False, update at each step with the trajectory so far (bootstrapped).
        "TN_step": [10],                 # list of n-step returns to sweep (Target Network). Default: [10]. Set to [1] to skip n-step return trials.
        "legend_parameters": {                 # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "actor_hidden_nn": [r"ActorNN: ", True],
            "critic_lr": [r"Critic $\beta$: ", True],
            "critic_hidden_nn": [r"CriticNN: ", True],
            "FULL_EPISODE_UPDATES": [r"Full-Ep-Upd: ", False],
            "TN_step": [r"TN Step: ", False],
        },
    }
    # ------------- End AC hyperparameters -----------

    # ------------- Algorithm Type: A2C hyperparameters (optimal) ----
    include_A2C_in_training = False
    a2c_config = {
        "gamma": [1],                # list of discount factors to sweep
        "actor_lr": [0.00035],          # policy learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]],        # list of NN architectures to sweep for policy network
        "critic_lr": [0.01],        # value function learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],  # list of NN architectures to sweep for value function network
        "FULL_EPISODE_UPDATES": [True],          # If True, update actor and critic at the end of each episode with the full episode's trajectory. If False, update at each step with the trajectory so far (bootstrapped).
        "TN_step": [10],                 # list of n-step returns to sweep (Target Network). Default: [10]. Set to [1] to skip n-step return trials.
        "legend_parameters": {          # [plot label, show flag]
            "gamma": [r"$\gamma$: ", True],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "critic_lr": [r"Critic $\beta$: ", True],
            "actor_hidden_nn": [r"ActorNN: ", True],
            "critic_hidden_nn": [r"CriticNN: ", True],
            "FULL_EPISODE_UPDATES": [r"Full-Ep-Upd: ", False],
            "TN_step": [r"TN Step: ", False],
        },
    }
    # ------------- End A2C hyperparameters -----------

    # ------------- Algorithm Type: SAC hyperparameters (optimal) ----
    include_SAC_in_training = False
    sac_config = {
        "gamma": [0.99],                       # list of discount factors to sweep
        "actor_lr": [0.0003],                  # actor learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]], #[[64, 64],[128, 128]],         # list of NN architectures to sweep for policy network
        "critic_lr": [0.0003],                 # critic learning rate(s) to sweep
        "critic_hidden_nn": [[64, 64]], #[[128, 128]],      # list of NN architectures to sweep for Q-value network
        "FULL_EPISODE_UPDATES": [True],          # If True, update actor and critic at the end of each episode with the full episode's trajectory. If False, update at each step with the trajectory so far (bootstrapped).
        "TN_step": [1], #[10],                       # target-network hard-sync period (in trajectories). TN_step<=1 ⇒ Polyak (soft) updates via tau.
        "alpha": [0.2], #[1,5,0.2],                         # entropy temperature initial value
        "alpha_lr": [3e-3], #[0.001], [0.05],                   # learning rate for auto-tuned alpha
        "auto_tune_alpha": [True],             # if True, alpha is learned with target entropy = ratio * log(n_actions)
        "target_entropy_ratio": [0.01], #[0.98],       # target entropy ratio for alpha auto-tuning (must be <= 1.0)
        "tau": [0.005],                        # Polyak averaging coefficient for soft target updates (used when TN_step<=1)
        "legend_parameters": {                 # [plot label, show flag]
            "gamma": [r"$\gamma$: ", False],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "critic_lr": [r"Critic $\beta$: ", False],
            "actor_hidden_nn": [r"ActorNN: ", True],
            "critic_hidden_nn": [r"CriticNN: ", False],
            "FULL_EPISODE_UPDATES": [r"Full-Ep-Upd: ", False],
            "TN_step": [r"TN Step: ", False],
            "alpha": [r"$\alpha_{ent}$: ", True],
            "alpha_lr": [r"$\alpha_{ent}$ lr: ", True],
            "auto_tune_alpha": [r"Auto $\alpha$: ", False],
            "target_entropy_ratio": [r"Target $H$ ratio: ", True],
            "tau": [r"$\tau$: ", False],
        },
    }
    # ------------- End SAC hyperparameters -----------

    # ------------- Algorithm Type: PPO hyperparameters (optimal) ----
    include_PPO_in_training = False
    ppo_config = {
        "gamma": [0.99],                       # list of discount factors to sweep
        "actor_lr": [0.0003],                  # actor learning rate(s) to sweep
        "actor_hidden_nn": [[64, 64]],         # list of NN architectures to sweep for policy network
        "critic_lr": [0.001],                  # critic learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],      # list of NN architectures to sweep for value network
        "FULL_EPISODE_UPDATES": [True],          # If True, update actor and critic at the end of each episode with the full episode's trajectory. If False, update at each step with the trajectory so far (bootstrapped).
        "gae_lambda": [0.95],                  # GAE lambda
        "clip_epsilon": [0.2],                 # PPO clip parameter
        "n_epochs": [4],                       # number of update epochs per trajectory
        "entropy_coef": [0.01],                # entropy bonus weight
        "value_coef": [0.5],                   # value-loss weight
        "legend_parameters": {                 # [plot label, show flag]
            "gamma": [r"$\gamma$: ", False],
            "actor_lr": [r"Actor $\alpha$: ", True],
            "critic_lr": [r"Critic $\beta$: ", False],
            "actor_hidden_nn": [r"ActorNN: ", True],
            "critic_hidden_nn": [r"CriticNN: ", False],
            "FULL_EPISODE_UPDATES": [r"Full-Ep-Upd: ", False],
            "gae_lambda": [r"$\lambda_{GAE}$: ", True],
            "clip_epsilon": [r"clip $\epsilon$: ", True],
            "n_epochs": [r"epochs: ", True],
            "entropy_coef": [r"ent coef: ", False],
            "value_coef": [r"val coef: ", False],
        },
    }
    # ------------- End PPO hyperparameters -----------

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
        elif _baseline_upper == "SAC":
            include_SAC_in_training = True
        elif _baseline_upper == "PPO":
            include_PPO_in_training = True
        elif _baseline_upper == "DQN":
            include_DQN_in_training = True
        elif _baseline_upper != "NONE":
            raise ValueError(
                f"Unknown baseline_model '{_baseline_model}'. "
                "Use one of: REINFORCE, AC, A2C, SAC, PPO, DQN, NONE (or None)."
            )

    experiments = []
    if include_REINFORCE_in_training:
        experiments.append("REINFORCE")
    if include_AC_in_training:
        experiments.append("AC")
    if include_A2C_in_training:
        experiments.append("A2C")
    if include_SAC_in_training:
        experiments.append("SAC")
    if include_PPO_in_training:
        experiments.append("PPO")
    if include_DQN_in_training:
        experiments.append("DQN")

    stochastic_duration_matrix_mean = run_selected_experiments(
        experiments,
        global_config=global_config,
        reinforce_config=reinforce_config,
        ac_config=ac_config,
        a2c_config=a2c_config,
        sac_config=sac_config,
        ppo_config=ppo_config,
        dqn_config=dqn_config,
    )
    print("expectation is a zero matrix:\n", stochastic_duration_matrix_mean-dp_env.expected_stochastic_duration_matrix, "\n\n")




    # ─── Evaluate the trained baseline model and append rows to the DP equivalency table ───
    _baseline_for_eval = global_config.get("baseline_model")
    _baseline_upper_for_eval = str(_baseline_for_eval).upper() if _baseline_for_eval else None
    if (
        result is not None
        and _baseline_upper_for_eval
        and _baseline_upper_for_eval not in {"NONE", "DQN"}
    ):
        algo_cfg_lookup = {
            "REINFORCE": reinforce_config,
            "AC": ac_config,
            "A2C": a2c_config,
            "SAC": sac_config,
            "PPO": ppo_config,
        }
        algo_cfg_for_eval = algo_cfg_lookup.get(_baseline_upper_for_eval) or {}
        actor_hidden_nn_cfg = algo_cfg_for_eval.get("actor_hidden_nn", [[64, 64]])
        # Sweep configs hold a list of architectures; pick the first one (single setting).
        if isinstance(actor_hidden_nn_cfg, (list, tuple)) and len(actor_hidden_nn_cfg) > 0 and isinstance(actor_hidden_nn_cfg[0], (list, tuple, np.ndarray)):
            actor_hidden_nn_eval = actor_hidden_nn_cfg[0]
        else:
            actor_hidden_nn_eval = actor_hidden_nn_cfg

        n_use_trained_model = int(global_config.get("n_use_trained_model", 10))
        action_selection_method = str(global_config.get("action_selection_method", "argmax"))
        reseed_seed = global_config.get("trained_model_reseed_seed", None)

        model_rows, model_best_tour, eval_summary = evaluate_trained_model_on_matrices(
            dp_env=dp_env,
            algo_name=_baseline_upper_for_eval,
            actor_hidden_nn=actor_hidden_nn_eval,
            n_use_trained_model=n_use_trained_model,
            action_selection_method=action_selection_method,
            reseed_seed=reseed_seed,
        )

        ed = result["equivalency_data"]
        fill_dp_route_match(model_rows, ed["det_optimal_tours"], ed["avg_tours"])

        dp_rows = _build_route_equivalency_rows(
            ed["det_optimal_tours"],
            ed["avg_tours"],
            ed["det_matrix"],
            ed["avg_matrix"],
            ed["avg_opt_cost"],
        )

        print(f"\n{'=' * 80}")
        print(
            f"  Equivalency table with appended {_baseline_upper_for_eval} model evaluations "
            f"(n_use_trained_model={n_use_trained_model}, action_selection_method='{action_selection_method}')"
        )
        print(f"{'=' * 80}")
        for label, mean, std, n_valid in eval_summary:
            print(f"  {label}: mean={mean:.4f}, std={std:.4f}, valid_episodes={n_valid}/{n_use_trained_model}")
        print()
        for line in _format_route_equivalency_table(
            dp_rows,
            max_equivalency_table_rows=ed.get("max_equivalency_table_rows", 100),
            show_cost_chain=True,
            model_rows=model_rows,
            model_best_tour=model_best_tour,
            expected_matrix=ed["avg_matrix"],
        ):
            print(line)

if __name__ == "__main__":
    Test_TSP()
