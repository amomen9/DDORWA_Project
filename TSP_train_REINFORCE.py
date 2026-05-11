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
                      eval_n_episodes=1,
                      reseed_noise_seed=None):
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

    if reseed_noise_seed is not None:
        env.reseed_noise(reseed_noise_seed)  # Deterministic reseed when caller provides a seed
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
