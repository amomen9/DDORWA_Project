"""
Experiment_CriticNN.py - PPO critic network-architecture ablation, reproduced in
one command. TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_CriticNN.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"critic_hidden_nn": [[128, 128], [256, 256], [512, 512]]}})
