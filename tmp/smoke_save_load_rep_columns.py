import os
import shutil
import sys
import numpy as np

# Ensure current working directory is on sys.path (Windows execution context can vary).
sys.path.insert(0, os.getcwd())

import facilitation_functions as ff

out_dir = os.path.join("tmp", "excel_smoke")
if os.path.isdir(out_dir):
    shutil.rmtree(out_dir)
os.makedirs(out_dir, exist_ok=True)

dir_path = out_dir
base_filename = "rep_columns_smoke"
algo_name = "TSP"

timesteps = np.asarray([0, 250, 500], dtype=np.int32)
learning_curve = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
learning_curve_std = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)

raw_returns = np.asarray(
    [
        [1.1, 2.1, 3.1],
        [0.9, 1.9, 2.9],
        [1.0, 2.0, 3.0],
    ],
    dtype=np.float32,
)  # (n_repetitions, n_points)

setting_jobs = [
    {
        "curve_label": "TEST_LABEL",
        "hyperparams": {
            "n_repetitions": 3,
            "n_timesteps": 1000,
            "eval_interval": 250,
            "max_episode_length": 10,
            "actor_lr": 0.001,
            "gamma": 0.99,
            "actor_hidden_nn": "[32, 32]",
        },
    }
]

setting_results = [(learning_curve, learning_curve_std, timesteps, raw_returns)]

filepath = ff.save_algorithm_workbook(
    dir_path=dir_path,
    base_filename=base_filename,
    algo_name=algo_name,
    setting_jobs=setting_jobs,
    setting_results=setting_results,
    format_sheets=False,
)

parsed_entries, _ = ff.load_algorithm_workbook(filepath, formatted_sheets=False)
if not parsed_entries or parsed_entries[0] is None:
    raise RuntimeError("No parsed entries returned from load_algorithm_workbook")

entry = parsed_entries[0]
print("Loaded keys:", sorted(entry.keys()))
if entry.get("raw_returns") is None:
    raise RuntimeError("raw_returns was not preserved in the loaded workbook")

rr = np.asarray(entry["raw_returns"], dtype=np.float32)
print("raw_returns shape:", rr.shape)
print("raw_returns first rep:", rr[0].tolist())
