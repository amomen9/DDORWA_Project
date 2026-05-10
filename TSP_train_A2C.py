"""
TSP_train_A2C.py - A2C training loop for TSP.

Mirrors CartPole_PolicyBased/A2C.py: a step-based training loop
(`run_TSP_a2c`) that drives the DP_Table-backed TSPEnvironment until every
city has been visited, plus a `run_parallel` helper wrapping
``average_over_repetitions`` for parallel reps with progress reporting,
Excel/.npy persistence, and total-cost-vs-timesteps plotting.
"""

import math
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from TSP_A2C_Agent import TSP_A2C_Agent


def run_TSP_a2c(agent, env, n_timesteps=200000, eval_interval=250,
                truncation_step=None, enable_progress_bar=True,
                progress_bar_desc="TSP A2C Steps",
                progress_bar_position=None,
                shared_step_counter=None,
                eval_n_episodes=1):
    """A2C step-based training loop for the TSP DP_Table environment.

    Episodes terminate when all cities are visited; the agent then performs
    one n-step bootstrapped actor-critic update on the trajectory.

    eval_returns are recorded as GREEEDY evaluation returns (argmax policy),
    not the last sampled training episode return (which can be much noisier
    and can bias algorithm comparisons).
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
            states, actions, rewards, next_states, dones = [], [], [], [], []
            state, _ = env.reset()
            episode_done = False

            for _ in range(truncation_step):
                action, _ = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                episode_done = bool(terminated) or bool(truncated)

                states.append(state)
                actions.append(action)
                rewards.append(float(reward))
                next_states.append(next_state)
                dones.append(episode_done)

                state = next_state
                global_step += 1

                if (global_step - last_progress_update) >= 512 or global_step >= n_timesteps:
                    if pbar is not None:
                        pbar.update(global_step - last_progress_update)
                    if shared_step_counter is not None:
                        shared_step_counter.value = min(global_step, n_timesteps)
                    last_progress_update = global_step

                if episode_done or global_step >= n_timesteps:
                    break

            if states:
                agent.update(
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    next_states=next_states,
                    dones=dones,
                )
                last_episode_return = float(sum(rewards))
                if pbar is not None:
                    pbar.set_postfix_str(f"episode_return={last_episode_return:.2f}", refresh=False)

            # Record GREEDY evaluation at episode boundary times
            while eval_write_idx < data_count and global_step >= next_eval_step:
                eval_returns[eval_write_idx] = float(agent.evaluate(n_eval_episodes=eval_n_episodes))
                eval_timesteps[eval_write_idx] = next_eval_step
                eval_write_idx += 1
                next_eval_step += eval_interval

    finally:
        if shared_step_counter is not None:
            shared_step_counter.value = min(global_step, n_timesteps)
        if pbar is not None:
            pbar.close()
        env.close()

    if global_step % eval_interval != 0 and eval_write_idx < data_count:
        eval_returns[eval_write_idx] = float(agent.evaluate(n_eval_episodes=eval_n_episodes))
        eval_timesteps[eval_write_idx] = global_step
        eval_write_idx += 1

    return eval_returns[:eval_write_idx], eval_timesteps[:eval_write_idx]


def run_parallel(workers=5, n_timesteps=200000, eval_interval=250,
                 actor_hidden_nn=(16, 16), critic_hidden_nn=(64, 64),
                 actor_lr=0.0001, critic_lr=0.01, gamma=0.99, TN_step=10,
                 tsp_matrix=None, base_seed=42, path="TSP_A2C_run.npy"):
    """Run multiple TSP A2C repetitions in parallel and persist results.

    Mirrors CartPole_PolicyBased/A2C.best_A2C: dispatches to
    ``average_over_repetitions(method="a2c", ...)``, saves the raw runs to
    .npy and a learning curve to .xlsx.
    """
    from functions import average_over_repetitions

    os.makedirs("Data", exist_ok=True)
    start_time = time.time()

    learning_curve, learning_curve_std, timesteps, raw_returns = average_over_repetitions(
        method="a2c",
        n_repetitions=workers,
        n_timesteps=n_timesteps,
        eval_interval=eval_interval,
        max_episode_length=int((len(tsp_matrix) + 1) if tsp_matrix is not None else 10),
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        actor_hidden_nn=np.asarray(actor_hidden_nn, dtype=np.int32),
        critic_hidden_nn=np.asarray(critic_hidden_nn, dtype=np.int32),
        base_seed=base_seed,
        return_raw=True,
        tsp_matrix=tsp_matrix,
        TN_step=TN_step,
    )

    np.save(os.path.join("Data", path), np.array([timesteps, raw_returns], dtype=object))

    save_results_to_excel(
        excel_path=os.path.join("Data", os.path.splitext(path)[0] + ".xlsx"),
        algo_name="A2C",
        timesteps=timesteps,
        learning_curve=learning_curve,
        learning_curve_std=learning_curve_std,
        hyperparams={
            "n_repetitions": workers,
            "n_timesteps": n_timesteps,
            "eval_interval": eval_interval,
            "actor_lr": actor_lr,
            "critic_lr": critic_lr,
            "gamma": gamma,
            "actor_hidden_nn": list(actor_hidden_nn),
            "critic_hidden_nn": list(critic_hidden_nn),
            "TN_step": TN_step,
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
                    label="A2C", title="A2C - total cost / timesteps",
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
