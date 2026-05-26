#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Practical for course 'Reinforcement Learning',
Leiden University, The Netherlands
By Thomas Moerland
"""

import os
from CartPole_PolicyBased.functions import run_selected_experiments


# ── Main experiment ───────────────────────────────────────────────────────────

def experiment():

    #################[ Global Parameters ]################
    global_config = {
        "MIN_UNUSED_CPU_CORES": 2,                # Number of CPU cores to leave free (not used for training). Default: 2.
        "benchmark_curve": 1,               # Default: 1, choose one: 1 or 2 for the benchmark CSV (BaselineDataCartPole_run1.csv or BaselineDataCartPole_run2.csv).
        "benchmark_name": "Baseline",
        "n_repetitions": 5,                 # Default: 5
        # Plotting parameters
        "plot_smoothing_window": [1, 101, 201, 251, 351],  # Use multiple values to plot multiple curves. Default: [1, 51, 101, 201, 251, 301]. Set to [1] to skip smoothing.
        "curve_confidence_interval": 0.6,   # Curve shading confidence interval. Default: 0.95. Set to 0 to skip CI shading.
        "curve_shaded_area_opacity": 0.05,  # Opacity of the shaded area for confidence intervals. Default: 0.05 (5% opacity).
        "use_existing_disk_data": True,     # Whether to use existing data (.xlsx files) from disk if exists.
        "curve_plot": False,                # Show learning curve plot window at the end.
        "animation_plot": False,            # Show CartPole animation at the end.
        # Environment
        "n_timesteps": 1000000,              # Total number of training timesteps. Default: 1000000.
        "eval_interval": 250,
        "max_episode_length": 500, #500        # Episode truncation step. Default: 500.
        "base_seed": 42,                    # Base seed for CartPole environment and agent initialization. Each repetition will use a different seed derived from this base seed (e.g., base_seed + repetition_index).
    }
    ################[ End Global Parameters ]################

    ###############[ Training hyperparameters ]##############
    # ------------- Algorithm Type: A2C hyperparameters (optimal) ----
    include_A2C_in_training = False
    a2c_config = {
        "gamma": [0.99],                # list of discount factors to sweep
        "actor_lr": [0.0001],          # policy learning rate(s) to sweep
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
    ##########################################################

    experiments = []
    if include_A2C_in_training:
        experiments.append("A2C")

    os.environ["MIN_UNUSED_CPU_CORES"] = str(int(global_config.get("MIN_UNUSED_CPU_CORES", 2)))
    run_selected_experiments(
        experiments,
        global_config=global_config,
        a2c_config=a2c_config,
    )


if __name__ == '__main__':
    experiment()