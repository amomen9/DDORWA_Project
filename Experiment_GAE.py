"""
Experiment_GAE.py - PPO GAE-lambda ablation, reproduced in one command. TSP
analogue of the CartPole fork's dedicated Experiment_*.py sweeps. (lambda = 1.0
falls back to plain Monte-Carlo advantages.)

Run with:  python Experiment_GAE.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"ppo_config": {"gae_lambda": [0.9, 0.96, 1.0]}})
