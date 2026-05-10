"""
TSP_train_AC.py - Actor-Critic training loop for TSP.

Mirrors CartPole_PolicyBased/AC.py: a step-based training loop
(`run_TSP_ac`) that drives the DP_Table-backed TSPEnvironment until every
city has been visited, plus a `run_parallel` helper wrapping
``average_over_repetitions`` for parallel reps with progress reporting,
Excel/.npy persistence, and total-cost-vs-timesteps plotting.
"""

import os
import time

import numpy as np
import torch

from Helper import _create_step_progress_bar
from TSP_AC_Agent import TSP_AC_Agent


def run_TSP_ac(agent, env, n_timesteps=200000, eval_interval=250,
               enable_progress_bar=True, progress_bar_desc="TSP AC Steps",
               progress_bar_position=None, shared_step_counter=None):
    """Actor-Critic step-based training loop for the TSP DP_Table environment.

    Episodes run to natural termination (all cities visited). After each
    episode the actor + critic are updated on the full trajectory.

    Returns
    -------
    (eval_returns, eval_timesteps) : np.ndarray, np.ndarray
    """
    env.reseed_noise()  # Ensure env noise is different across repetitions when using the same base seed
    states, log_probs, rewards = [], [], []

    state, _ = env.reset()
    iteration = 0
    eval_return: list[float] = []
    eval_timestep: list[int] = []

    pbar = _create_step_progress_bar(
        total=n_timesteps,
        desc=progress_bar_desc,
        position=progress_bar_position,
        leave=True,
    ) if enable_progress_bar else None
    last_progress_update = 0

    try:
        episode_return = 0.0
        previous_episode_return = 0.0
        while iteration < n_timesteps:
            action, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_done = bool(terminated) or bool(truncated)

            rewards.append(float(reward))
            states.append(state)
            log_probs.append(log_prob)
            episode_return += float(reward)

            state = next_state
            iteration += 1

            if (iteration - last_progress_update) >= 512 or iteration >= n_timesteps:
                progress_delta = iteration - last_progress_update
                if pbar is not None:
                    pbar.update(progress_delta)
                if shared_step_counter is not None:
                    shared_step_counter.value = min(iteration, n_timesteps)
                last_progress_update = iteration

            if iteration % eval_interval == 0:
                eval_return.append(previous_episode_return)
                eval_timestep.append(iteration)

            if episode_done:
                state, _ = env.reset()
                previous_episode_return = episode_return
                episode_return = 0.0

                agent.update(
                    states=np.asarray(states, dtype=np.float32),
                    rewards=np.asarray(rewards, dtype=np.float32),
                    log_probs=log_probs,
                )
                rewards, log_probs, states = [], [], []
    finally:
        if shared_step_counter is not None:
            shared_step_counter.value = min(iteration, n_timesteps)
        if pbar is not None:
            pbar.close()
        env.close()

    return np.asarray(eval_return, dtype=np.float32), np.asarray(eval_timestep, dtype=np.int32)


def run_parallel(workers=5, n_timesteps=200000, eval_interval=250,
                 actor_hidden_nn=(16, 16), critic_hidden_nn=(64, 64),
                 actor_lr=0.001, critic_lr=0.001, gamma=0.99,
                 tsp_matrix=None, base_seed=42, path="TSP_AC_run.npy"):
    """Run multiple TSP AC repetitions in parallel and persist results.

    Mirrors CartPole_PolicyBased/AC.run_parallel: dispatches to
    ``average_over_repetitions(method="ac", ...)`` (which owns the
    ProcessPoolExecutor + tqdm progress bars), then saves
    ``[timesteps, raw_returns]`` to a .npy file alongside an Excel workbook.
    """
    from functions import average_over_repetitions

    os.makedirs("Data", exist_ok=True)
    start_time = time.time()

    learning_curve, learning_curve_std, timesteps, raw_returns = average_over_repetitions(
        method="ac",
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
    )

    np.save(os.path.join("Data", path), np.array([timesteps, raw_returns], dtype=object))

    save_results_to_excel(
        excel_path=os.path.join("Data", os.path.splitext(path)[0] + ".xlsx"),
        algo_name="AC",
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
                    label="AC", title="AC - total cost / timesteps",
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
