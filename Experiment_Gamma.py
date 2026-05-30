"""
Experiment_Gamma.py - PPO discount-factor (gamma) ablation, reproduced in one
command. TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_Gamma.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"gamma": [0.9, 0.99, 1.0]}})
