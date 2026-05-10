"""
TSP_train_REINFORCE.py - REINFORCE training loop for TSP.

Mirrors the structure of CartPole_PolicyBased/REINFORCE.py: a step-based
training loop (`run_TSP_reinforce`) that drives the DP_Table-backed
TSPEnvironment, plus a `run_parallel` helper that wraps
``average_over_repetitions`` for parallel reps + Excel/.npy persistence and a
total-cost-vs-timesteps curve.
"""

import math
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from TSP_REINFORCE_Agent import TSP_REINFORCE_Agent


def run_TSP_reinforce(agent, env, n_timesteps=200000, eval_interval=250,
                      truncation_step=None, enable_progress_bar=True,
                      progress_bar_desc="TSP REINFORCE Steps",
                      progress_bar_position=None,
                      shared_step_counter=None,
                      eval_n_episodes=1):
    """REINFORCE training loop for the TSP DP_Table environment.

    The episode terminates naturally when all cities have been visited
    (``env.step`` sets ``done=True`` once ``len(current_visited_cities) == n``).
    ``truncation_step`` defaults to ``env.n + 1`` -- the env's own truncation
    horizon -- so episodes are not cut short before all cities are met.

    Returns
    -------
    (eval_returns, eval_timesteps) : np.ndarray, np.ndarray
        Episode returns recorded at every ``eval_interval`` env steps, with
        their corresponding global step indices.
    """

    env.reseed_noise()  # Ensure env noise is different across repetitions when using the same base seed
    if truncation_step is None:
        truncation_step = int(env.n + 1)

    data_count = math.ceil(n_timesteps / eval_interval)
    eval_returns = np.empty(data_count, dtype=np.float32)
    eval_timesteps = np.empty(data_count, dtype=np.int32)
    eval_write_idx = 0
    next_eval_step = eval_interval

    global_step = 0
    last_episode_return = 0.0

    pbar = None
    if enable_progress_bar:
        tqdm_kwargs = {
            "total": n_timesteps,
            "desc": progress_bar_desc,
            "unit": "step",
            "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            "dynamic_ncols": True,
            "leave": True,
        }
        if progress_bar_position is not None:
            tqdm_kwargs["position"] = int(progress_bar_position)
        pbar = tqdm(**tqdm_kwargs)
    last_progress_update = 0

    try:
        while global_step < n_timesteps:
            env.reset()
            obs = env.obs
            log_probs, episode_rewards = [], []
            done, truncated = False, False

            for _ in range(truncation_step):
                action, log_prob = agent.select_action(obs)
                next_obs, reward, done, truncated, _ = env.step(action)

                log_probs.append(log_prob)
                episode_rewards.append(reward)
                global_step += 1
                obs = next_obs

                if (global_step - last_progress_update) >= 512 or global_step >= n_timesteps:
                    if pbar is not None:
                        pbar.update(global_step - last_progress_update)
                    if shared_step_counter is not None:
                        shared_step_counter.value = global_step
                    last_progress_update = global_step


                if done or truncated or global_step >= n_timesteps:
                    break

            last_episode_return = float(sum(episode_rewards))
            agent.update(log_probs=log_probs, rewards=episode_rewards)

            # Record GREEDY evaluation (prevents stale/noisy sampled-episode returns
            # from biasing the plotted "convergence" values). Do this only at
            # episode boundaries so we don't corrupt the in-progress env state.
            while eval_write_idx < data_count and global_step >= next_eval_step:
                eval_returns[eval_write_idx] = float(agent.evaluate(n_eval_episodes=eval_n_episodes))
                eval_timesteps[eval_write_idx] = next_eval_step
                eval_write_idx += 1
                next_eval_step += eval_interval

            if pbar is not None:
                pbar.set_postfix_str(f"episode_return={last_episode_return:.2f}", refresh=False)

        if global_step % eval_interval != 0 and eval_write_idx < data_count:
            # Final partial window: record one last greedy eval at the actual stop step.
            eval_returns[eval_write_idx] = float(agent.evaluate(n_eval_episodes=eval_n_episodes))
            eval_timesteps[eval_write_idx] = global_step
            eval_write_idx += 1
    finally:
        if shared_step_counter is not None:
            shared_step_counter.value = global_step
        if pbar is not None:
            pbar.close()
        env.close()

    return eval_returns[:eval_write_idx], eval_timesteps[:eval_write_idx]


def run_parallel(workers=5, n_timesteps=200000, eval_interval=250,
                 actor_hidden_nn=(16, 16), actor_lr=0.001, gamma=0.99,
                 tsp_matrix=None, base_seed=42, path="TSP_REINFORCE_run.npy"):
    """Run multiple TSP REINFORCE repetitions in parallel and persist results.

    Mirrors CartPole_PolicyBased/AC.run_parallel: dispatches to
    ``average_over_repetitions(method="REINFORCE", ...)`` which owns the
    parallel ProcessPoolExecutor + tqdm progress reporting, then saves
    ``[timesteps, raw_returns]`` to a .npy file alongside an Excel workbook.
    """
    from functions import average_over_repetitions

    os.makedirs("Data", exist_ok=True)
    start_time = time.time()

    learning_curve, learning_curve_std, timesteps, raw_returns = average_over_repetitions(
        method="REINFORCE",
        n_repetitions=workers,
        n_timesteps=n_timesteps,
        eval_interval=eval_interval,
        max_episode_length=int((len(tsp_matrix) + 1) if tsp_matrix is not None else 10),
        actor_lr=actor_lr,
        gamma=gamma,
        actor_hidden_nn=np.asarray(actor_hidden_nn, dtype=np.int32),
        base_seed=base_seed,
        return_raw=True,
        tsp_matrix=tsp_matrix,
    )

    np.save(os.path.join("Data", path), np.array([timesteps, raw_returns], dtype=object))

    save_results_to_excel(
        excel_path=os.path.join("Data", os.path.splitext(path)[0] + ".xlsx"),
        algo_name="REINFORCE",
        timesteps=timesteps,
        learning_curve=learning_curve,
        learning_curve_std=learning_curve_std,
        hyperparams={
            "n_repetitions": workers,
            "n_timesteps": n_timesteps,
            "eval_interval": eval_interval,
            "actor_lr": actor_lr,
            "gamma": gamma,
            "actor_hidden_nn": list(actor_hidden_nn),
        },
    )

    with open(os.path.join("Data", "timing_log.txt"), "a") as f:
        f.write(f"Creating {path} took {(time.time() - start_time):.5g} seconds\n")

    return learning_curve, learning_curve_std, timesteps


def save_results_to_excel(excel_path, algo_name, timesteps,
                          learning_curve, learning_curve_std, hyperparams):
    """Write a learning curve + hyperparameters to an .xlsx file."""
    from openpyxl import Workbook

    wb = Workbook()
    sheet = wb.active
    sheet.title = "curve"
    sheet.append(["timestep", "mean_return", "std_return"])
    for t, m, s in zip(timesteps, learning_curve, learning_curve_std):
        sheet.append([int(t), float(m), float(s)])

    hp_sheet = wb.create_sheet("hyperparams")
    hp_sheet.append(["param", "value"])
    hp_sheet.append(["algorithm", algo_name])
    for k, v in hyperparams.items():
        hp_sheet.append([k, str(v)])

    os.makedirs(os.path.dirname(excel_path) or ".", exist_ok=True)
    wb.save(excel_path)


def load_results_from_excel(excel_path):
    """Read back a curve previously saved via :func:`save_results_to_excel`."""
    from openpyxl import load_workbook

    wb = load_workbook(excel_path)
    sheet = wb["curve"]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    timesteps = np.asarray([r[0] for r in rows], dtype=np.int32)
    mean = np.asarray([r[1] for r in rows], dtype=np.float32)
    std = np.asarray([r[2] for r in rows], dtype=np.float32)
    return timesteps, mean, std


def plot_cost_curve(timesteps, learning_curve, learning_curve_std=None,
                    label="REINFORCE", title="REINFORCE - total cost / timesteps",
                    save_path=None, n_repetitions=1):
    """Plot total cost (= -return) vs. env timesteps."""
    from Helper import LearningCurvePlot

    plot = LearningCurvePlot(title=title)
    plot.ax.set_ylabel("Total cost")
    cost = -np.asarray(learning_curve, dtype=np.float32)
    plot.add_curve(timesteps, cost, label=label)
    if learning_curve_std is not None:
        plot.add_shaded_ci(
            timesteps, cost, np.asarray(learning_curve_std, dtype=np.float32),
            n=max(1, int(n_repetitions)), alpha=0.32, fill_opacity=0.2,
        )
    if save_path is not None:
        plot.save(save_path)
    return plot
