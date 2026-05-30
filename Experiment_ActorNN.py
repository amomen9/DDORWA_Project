"""
Experiment_ActorNN.py - PPO actor network-architecture ablation, reproduced in
one command. TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_ActorNN.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"actor_hidden_nn": [[64, 64], [128, 128], [256, 256]]}})
