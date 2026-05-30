"""
Experiment_Clip.py - PPO clipping-epsilon ablation, reproduced in one command.
TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_Clip.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"clip_epsilon": [0.1, 0.2, 0.3]}})
