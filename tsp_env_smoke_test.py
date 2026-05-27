import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Environment import TSPEnvironment

m = np.array(
    [
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ],
    dtype=float,
)

env = TSPEnvironment(
    duration_matrix=m,
    potential_uncertainty_matrix=np.zeros_like(m),
    uncertain_routes=None,
    initialize_dp_table=True,
    seed=0,
)

print("DP_Table shape:", env.DP_Table.shape)
print("n_states:", env.n_states)
print("current_state:", env.current_state)
obs, info = env.reset()
print("reset obs shape:", obs.shape)
print("reset info:", info)
print("step check:", env.step(0)[0].shape)
