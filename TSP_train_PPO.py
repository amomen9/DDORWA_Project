import math

import numpy as np
from tqdm import tqdm


def run_TSP_ppo(agent, env, n_timesteps=200000, eval_interval=250,
                truncation_step=None, enable_progress_bar=True,
                progress_bar_desc="TSP PPO Steps",
                progress_bar_position=None,
                shared_step_counter=None,
                eval_n_episodes=1,
                reseed_noise_seed=None,
                full_episode_updates=True):
    """PPO step-based training loop for the TSP DP_Table environment.

    Episodes terminate when all cities are visited.

    full_episode_updates=True: one PPO update (clipped surrogate + GAE) is
    performed at the end of each episode on the full trajectory.
    full_episode_updates=False: a PPO update is performed after every env
    step on the trajectory accumulated so far in the current episode (GAE
    bootstraps the non-terminal tail via the critic).

    eval_returns are recorded as GREEEDY evaluation returns (argmax policy),
    not the last sampled training episode return (which can be much noisier
    and can bias algorithm comparisons).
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
            states, actions, rewards, next_states, dones, masks = [], [], [], [], [], []
            state, _ = env.reset()
            episode_done = False

            for _ in range(truncation_step):
                # Capture the invalid-action mask for THIS state (env is still at
                # `state` until env.step below) so the PPO update can mask the
                # policy distribution exactly as select_action does. Without this
                # the importance ratio explodes to inf -> NaN actor weights.
                mask = agent._get_invalid_action_mask()
                action, _ = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                episode_done = bool(terminated) or bool(truncated)

                states.append(state)
                actions.append(action)
                rewards.append(float(reward))
                next_states.append(next_state)
                dones.append(episode_done)
                masks.append(mask)

                state = next_state
                global_step += 1

                if (global_step - last_progress_update) >= 512 or global_step >= n_timesteps:
                    if pbar is not None:
                        pbar.update(global_step - last_progress_update)
                    if shared_step_counter is not None:
                        shared_step_counter.value = min(global_step, n_timesteps)
                    last_progress_update = global_step

                if not full_episode_updates and states:
                    # Step-based update on the trajectory accumulated so far.
                    agent.update(
                        states=states,
                        actions=actions,
                        rewards=rewards,
                        next_states=next_states,
                        dones=dones,
                        masks=masks,
                    )

                if episode_done or global_step >= n_timesteps:
                    break

            if full_episode_updates and states:
                agent.update(
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    next_states=next_states,
                    dones=dones,
                    masks=masks,
                )
            if states:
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
