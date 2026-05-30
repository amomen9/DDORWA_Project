"""
Experiment_EvalMore.py - denser evaluation schedule (more frequent evaluations
and more episodes per evaluation), reproduced in one command. TSP analogue of
the CartPole fork's Experiment_EvalMore.py.

Run with:  python Experiment_EvalMore.py
"""

from Experiment import Test_TSP

if __name__ == "__main__":
    Test_TSP(overrides={"global_config": {"eval_interval": 100, "n_eval_episodes": 10}})
