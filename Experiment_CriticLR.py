"""
Experiment_CriticLR.py - PPO critic learning-rate ablation, reproduced in one
command. TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_CriticLR.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"critic_lr": [4e-3, 1e-2, 3e-2]}})
