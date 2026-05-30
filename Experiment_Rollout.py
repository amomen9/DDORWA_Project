"""
Experiment_Rollout.py - PPO rollout-length (buffer size) ablation, reproduced in
one command. TSP analogue of the CartPole fork's dedicated Experiment_*.py
sweeps. (A very large value effectively uses whole episodes as one rollout.)

Run with:  python Experiment_Rollout.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"rollout_steps": [256, 512, 1024]}})
