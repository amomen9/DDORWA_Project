import os
import time

import numpy as np
import torch

from Library.Helper_progress import _create_step_progress_bar
from TSP_AC_Agent import TSP_AC_Agent


def run_TSP_ac(agent, env, n_timesteps=200000, eval_interval=250,
               enable_progress_bar=True, progress_bar_desc="TSP AC Steps",
               progress_bar_position=None, shared_step_counter=None,
               reseed_noise_seed=None, full_episode_updates=True):
    """Actor-Critic step-based training loop for the TSP DP_Table environment.

    Episodes run to natural termination (all cities visited).

    full_episode_updates=True: actor + critic are updated once per episode on
    the full trajectory (classic Monte-Carlo Actor-Critic).
    full_episode_updates=False: actor + critic are updated after every env
    step using the trajectory accumulated so far in the current episode
    (online, bootstrapped TD updates inside the agent).

    Returns
    -------
    (eval_returns, eval_timesteps) : np.ndarray, np.ndarray
    """
    if reseed_noise_seed is not None:
        env.reseed_noise(reseed_noise_seed)  # Deterministic reseed when caller provides a seed
    states, log_probs, rewards, next_states, dones = [], [], [], [], []

    state, _ = env.reset()
    iteration = 0
    eval_return: list[float] = []
    eval_timestep: list[int] = []

    pbar = _create_step_progress_bar(
        total=n_timesteps,
        desc=progress_bar_desc,
        position=progress_bar_position,
        leave=False,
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
            next_states.append(next_state)
            dones.append(episode_done)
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

            if not full_episode_updates:
                agent.update(
                    states=np.asarray(states, dtype=np.float32),
                    rewards=np.asarray(rewards, dtype=np.float32),
                    log_probs=log_probs,
                    next_states=np.asarray(next_states, dtype=np.float32),
                    dones=np.asarray(dones, dtype=np.float32),
                )

            if episode_done:
                state, _ = env.reset()
                previous_episode_return = episode_return
                episode_return = 0.0

                if full_episode_updates:
                    agent.update(
                        states=np.asarray(states, dtype=np.float32),
                        rewards=np.asarray(rewards, dtype=np.float32),
                        log_probs=log_probs,
                        next_states=np.asarray(next_states, dtype=np.float32),
                        dones=np.asarray(dones, dtype=np.float32),
                    )
                rewards, log_probs, states, next_states, dones = [], [], [], [], []
    finally:
        if shared_step_counter is not None:
            shared_step_counter.value = min(iteration, n_timesteps)
        if pbar is not None:
            pbar.close()
        env.close()

    return np.asarray(eval_return, dtype=np.float32), np.asarray(eval_timestep, dtype=np.int32)
