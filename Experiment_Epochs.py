"""
Experiment_Epochs.py - PPO optimisation-epochs-per-rollout ablation, reproduced
in one command. TSP analogue of the CartPole fork's dedicated Experiment_*.py
sweeps.

Run with:  python Experiment_Epochs.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"n_epochs": [10, 30, 50]}})
