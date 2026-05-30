"""
Experiment_ActorLR.py - PPO actor learning-rate ablation, reproduced in one
command. TSP analogue of the CartPole fork's dedicated Experiment_*.py sweeps.

Run with:  python Experiment_ActorLR.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"actor_lr": [1e-4, 3e-4, 1e-3]}})
