"""
Experiment.py - Main entry point for TSP experiments.

Runs the Held-Karp solver, Reinforcement Learning trials, and heuristic agent trials on 

example instances and random instances of

increasing size, reporting optimal solutions and computing times.

References: Section 5.3 (slides 16-17), Section 5.4 (slides 19-21),
and method comparison note on slide 18.
"""

import os
import sys
import copy

import numpy as np

from Library.Library_experiment_orchestrator import run_selected_experiments
from Environment import TSPEnvironment
from Library.Library_env_elements import inclusion_matrix_to_uncertain_routes
from Library.Helper_excel import load_sample_matrices
from Classic_TSP_DP import (
    _build_route_equivalency_rows,
    _format_route_equivalency_table,
    run_single_DP_experiment,
)
from Use_Trained_Model import evaluate_trained_model_on_matrices, fill_dp_route_match


_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    _reconfigure(encoding="utf-8")


def Test_TSP(input=None, *, overrides=None):
    """A2C / SAC / PPO training on some TSP matrices from ``Test_TSP``.

    ``overrides`` lets the per-ablation ``Experiment_*.py`` scripts reproduce a
    single sweep with one command (the TSP analogue of the CartPole fork's
    dedicated ``Experiment_*.py`` files). It is a dict with any of the keys
    ``global_config`` / ``a2c_config`` / ``ppo_config`` / ``sac_config`` /
    ``included_algorithms``; each maps to a dict that is shallow-merged into the
    corresponding configuration just before the run, e.g.
    ``overrides={"ppo_config": {"gamma": [0.9, 0.99, 1.0]}}``.
    """
    # Trio selection used when ``input`` is None (matrices are loaded from disk).
    #   sample_data_id        -> 3-digit trio id; None picks the latest created trio.
    #   sample_data_dimension -> matrix size to load; mandatory when input is None.
    sample_data_id = None
    sample_data_dimension = 12

    # Resolve the matrices: a provided ``input`` overrides the on-disk trio.
    if input is None:
        if sample_data_dimension is None:
            raise ValueError(
                "sample_data_dimension is mandatory when input is None."
            )
        input = load_sample_matrices(sample_data_dimension, file_id=sample_data_id)

    duration_matrix = input["duration_matrix"]
    potential_uncertainty_matrix = input["potential_uncertainty_matrix"]
    uncertain_routes = inclusion_matrix_to_uncertain_routes(
        input["uncertainty_inclusion_matrix"]
    )

    env = TSPEnvironment(
        duration_matrix=duration_matrix,
        potential_uncertainty_matrix=potential_uncertainty_matrix,
        uncertain_routes=uncertain_routes,
        uncertainty_scale=0.0,
        uncertainty_symmetric=True,
        initialize_dp_table=True,
        initialize_noise=False,
        seed=None,
    )

    print("\nTSP duration matrix for policy-based training:\n", env.duration_matrix, "\n\n")
    print("duration_matrix:\n", env.duration_matrix, "\n\n")
    print("potential_uncertainty_matrix:\n", env.potential_uncertainty_matrix, "\n\n")
    if env.stochastic_duration_matrix is not None:
        print("stochastic_duration_matrix:\n", env.stochastic_duration_matrix, "\n\n")
    print("expected_stochastic_duration_matrix:\n", env.expected_stochastic_duration_matrix, "\n\n")
    print(f"Effective noise matrix for policy-based training:\n{env.effective_noise_matrix}\n")

    result = run_single_DP_experiment(
        env=env,
        method="bottom_up",
        max_optimal_tours=50,
        max_equivalency_table_rows=100,
        seed=None,
        print_equivalency_table=False,
    )
    env.destroy_state_table()
    dp_env = copy.deepcopy(env)
    env = None

    best_cost = None if result is None else result["deterministic"]["cost"]
    worst_cost = None if result is None else result["worst"]["cost"]

    global_config = {
        "MIN_UNUSED_CPU_CORES": 5,
        "n_repetitions": 10,
        "k_order_aggregation_methods": {                    # methods to aggregate the k-order equivalency results into a single value for plotting and comparison, with their parameters (e.g., k value for k-order methods)
            "enabled": [True],      # ✓/✗
            "inclusion_or_exclusion_mode": ["inclusion"],   # "inclusion" or "exclusion" mode for k-order aggregation which controls whether we consider the top-k best tours (inclusion) or the tours ranked from k to the end (exclusion) when aggregating the equivalency results. Default: "inclusion".
            "ordering_timesteps": ["n_timesteps"],          # "n_timesteps" or "final_timestep" which controls whether we order the tours based on their costs at each timestep (n_timesteps) or only at the final timestep (final_timestep) when performing k-order aggregation. Default: "n_timesteps".
            "mean": [True],
            "k_order_max": ([True], [1]),
            "k_order_min": ([False], [1]),
            "k_order_median": ([False], [3]),
            "k_order_cluster": ([True], [([3], "max")]),
            "legend_parameters": {
                "enabled": [r"k-agg: ", True],
                "inclusion_or_exclusion_mode": [r"mode: ", True],
                "ordering_timesteps": [r"$t_{\mathrm{ord}}$: ", True],
                "mean": [r"mean", False],
                "k_order_max": [r"$k_{\max}$: ", True],
                "k_order_min": [r"$k_{\min}$: ", False],
                "k_order_median": [r"$k_{\mathrm{med}}$: ", True],
                "k_order_cluster": [r"clt: ", True],
            },
        },
        "benchmark_curve": 1,
        "benchmark_name": "Baseline",
        "plot_smoothing_window": [1, 101, 201, 251, 351],
        "curve_confidence_interval": 0.95,
        "curve_shaded_area_opacity": 0.05,
        "curve_plot": True,
        "animation_plot": False,
        "TSP_Optimal_Cost": best_cost,
        "TSP_Best_Cost": best_cost,
        "TSP_Worst_Cost": worst_cost,
        "use_existing_disk_data": False,
        # Checkpoint reuse / continuation (imported from the CartPole fork).
        #   use_saved_disk_networks_checkpoints -> when True, each repetition loads
        #       a matching saved actor/critic from Checkpoints/TSP/<ALGO>/ and
        #       *continues* training from it, accumulating the timestep counter in
        #       the .txt sidecar. Learning-curve plots and the returns-summary
        #       table are then written under "Trial Continuation Analysis/".
        #   skip_selection_hyperparameter_match -> relax the exact-metadata match
        #       to "largest n_timesteps among n_actions-compatible candidates";
        #       use this for repeated continuation runs.
        "checkpoints": {
            "use_saved_disk_networks_checkpoints": True,
            "skip_selection_hyperparameter_match": True,
        },
        "Environment": dp_env,
        "n_timesteps": 5e5,
        "max_episode_length": dp_env.n_cities + 1,
        "base_seed": 42,
        "eval_interval": 250,
        "n_eval_episodes": 5,
        "baseline_model": "Bello",
        "n_use_trained_model": 10,
        "action_selection_method": "sample",
        "trained_model_reseed_seed": None,
    }

    included_algorithms = {
        "A2C": True,
        "PPO": True,
        "SAC": False,
    }

    a2c_config = {
        "gamma": [0.999],                    # list of discount factors to sweep
        "actor_lr": [3.5e-4],
        "actor_hidden_nn": [[64, 64]],
        "critic_lr": [0.01],
        "critic_hidden_nn": [[128, 128]],
        "FULL_EPISODE_UPDATES": [True],
        "TN_step": [10],
        "legend_parameters": {
            "gamma": [r"γ:", True],
            "actor_lr": [r"A-α:", True],
            "critic_lr": [r"C-β:", True],
            "actor_hidden_nn": [r"A-NN:", True],
            "critic_hidden_nn": [r"C-NN:", False],
            "FULL_EPISODE_UPDATES": [r"Full-Ep:", True],
            "TN_step": [r"TN:", False],
        },
    }


    ppo_config = {
        "gamma": [0.99],                    # list of discount factors to sweep
        "actor_lr": [3e-4],                 # actor learning rate(s) to sweep
        "actor_hidden_nn": [[128, 128]],    # actor NN architectures to sweep
        "critic_lr": [1e-2],                # 4e-3 # critic learning rate(s) to sweep
        "critic_hidden_nn": [[128, 128]],   # 512/256 # critic NN architectures to sweep (shrunk: 4-D input needs little critic capacity, far cheaper fwd/bwd)
        "FULL_EPISODE_UPDATES": [True],
        "gae_lambda": [0.96],               # 0.96 # GAE lambda parameter which controls the bias-variance trade-off of the Generalized Advantage Estimation (GAE). Default: 0.95. Set to 1.0 to disable GAE and use regular advantage estimation.
        "clip_epsilon": [0.1],              # 0.1  # PPO clipping epsilon which controls the clipping range for the probability ratio in the PPO surrogate objective. Default: 0.2.
        "n_epochs": [16],                   # 15   # of optimisation epochs per rollout which controls how many times we reuse each collected rollout batch of data to update the policy. Default: 10. Set to 1 to skip PPO epoch trials and only do one epoch per rollout.
        "entropy_coef": [0.01],      
        "value_coef": [0.5],                # 0.5 # coefficient for the value loss term in the PPO objective which controls the relative importance of the value function loss compared to the policy loss. Default: 0.5.
        "rollout_steps": [512],             # 1024 # of env steps per rollout (PPO buffer size) which controls how many steps of data we collect in each rollout before we perform policy updates. Default: 2048. Set to a large number (e.g., 1e6) to skip rollout length trials and effectively use the entire episode as one rollout.
        "legend_parameters": {
            "gamma": [r"γ:", True],
            "actor_lr": [r"A-α:", True],
            "critic_lr": [r"C-β:", False],
            "actor_hidden_nn": [r"A-NN:", True],
            "critic_hidden_nn": [r"C-NN", False],
            "FULL_EPISODE_UPDATES": [r"Full-Ep:", True],
            "gae_lambda": [r"$λ_{GAE}$:", True],
            "clip_epsilon": [r"ε:", False],
            "n_epochs": [r"epc:", False],
            "entropy_coef": [r"ent:", False],
            "value_coef": [r"val:", False],
            "rollout_steps": [r"roll:", False],
        },
    }


    sac_config = {
        "gamma": [0.99],
        "actor_lr": [3e-4],
        "actor_hidden_nn": [[64, 64]],
        "critic_lr": [3e-4],
        "critic_hidden_nn": [[64, 64]],
        "FULL_EPISODE_UPDATES": [True],
        "TN_step": [1],
        "alpha": [0.2],
        "alpha_lr": [3e-3],
        "auto_tune_alpha": [True],
        "target_entropy_ratio": [0.01],
        "tau": [0.005],
        "legend_parameters": {
            "gamma": [r"γ:", False],
            "actor_lr": [r"A-α:", True],
            "critic_lr": [r"C-β:", False],
            "actor_hidden_nn": [r"A-NN:", True],
            "critic_hidden_nn": [r"C-NN", False],
            "FULL_EPISODE_UPDATES": [r"Full-Ep:", True],
            "TN_step": [r"TN:", False],
            "alpha": [r"$α_{ent}$:", False],
            "alpha_lr": [r"$α_{ent}$-lr:", False],
            "auto_tune_alpha": [r"At-α:", False],
            "target_entropy_ratio": [r"$Hr$:", False],
            "tau": [r"$τ$:", False],
        },
    }


    # Apply per-ablation overrides (used by the Experiment_*.py sweep scripts).
    if overrides:
        _config_targets = {
            "global_config": global_config,
            "a2c_config": a2c_config,
            "ppo_config": ppo_config,
            "sac_config": sac_config,
            "included_algorithms": included_algorithms,
        }
        for _section, _values in overrides.items():
            if _section not in _config_targets:
                raise KeyError(
                    f"Unknown overrides section '{_section}'. "
                    f"Valid sections: {sorted(_config_targets)}."
                )
            if not isinstance(_values, dict):
                raise TypeError(f"overrides['{_section}'] must be a dict.")
            _config_targets[_section].update(_values)

    os.environ["MIN_UNUSED_CPU_CORES"] = str(int(global_config.get("MIN_UNUSED_CPU_CORES", 2)))

    _baseline_model = global_config.get("baseline_model")
    if _baseline_model:
        _baseline_upper = str(_baseline_model).upper()
        if _baseline_upper == "NONE":
            pass
        elif _baseline_upper in included_algorithms:
            included_algorithms[_baseline_upper] = True
        else:
            raise ValueError(
                f"Unknown baseline_model '{_baseline_model}'. "
                "Use one of: A2C, SAC, PPO, NONE (or None)."
            )

    algo_order = ["A2C", "SAC", "PPO"]
    experiments = [name for name in algo_order if included_algorithms.get(name, False)]

    stochastic_duration_matrix_mean = run_selected_experiments(
        experiments,
        global_config=global_config,
        a2c_config=a2c_config,
        sac_config=sac_config,
        ppo_config=ppo_config,
    )
    print("expectation is a zero matrix:\n", stochastic_duration_matrix_mean - dp_env.expected_stochastic_duration_matrix, "\n\n")

    _baseline_for_eval = global_config.get("baseline_model")
    _baseline_upper_for_eval = str(_baseline_for_eval).upper() if _baseline_for_eval else None
    if result is not None and _baseline_upper_for_eval and _baseline_upper_for_eval not in {"NONE"}:
        algo_cfg_lookup = {
            "A2C": a2c_config,
            "SAC": sac_config,
            "PPO": ppo_config,
        }
        algo_cfg_for_eval = algo_cfg_lookup.get(_baseline_upper_for_eval) or {}
        actor_hidden_nn_cfg = algo_cfg_for_eval.get("actor_hidden_nn", [[64, 64]])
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
    input = {
        "duration_matrix": [
            [0, 10, 12, 19],
            [10, 0, 5, 7],
            [12, 5, 0, 9],
            [19, 7, 9, 0],
        ],
        "potential_uncertainty_matrix": [
            [0, 2.0, 4.6, 9.0],
            [3.1, 0, 6.0, 1.3],
            [2.5, 4.8, 0, 3.2],
            [9.0, 6.4, 2.1, 0],
        ],
        "uncertainty_inclusion_matrix": [
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
    }
    # print_uncertainty_comparison("Assignment Example (4 cities)", result)

    Test_TSP()  # give input of the 3 matrices above to solve the problem with this input,
                     # or pass None to load the trio (by id/dimension) from disk in Test_TSP()
