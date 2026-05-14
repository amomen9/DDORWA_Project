"""
TSP_AC_Agent.py - Actor-Critic policy-gradient agent for TSP.
"""

import numpy as np
import torch

from TSP_Policy_Based_Agent import TSP_Policy_Based_Agent


class TSP_AC_Agent(TSP_Policy_Based_Agent):
    """Actor-Critic with a state-value V critic for TSP."""

    def __init__(self, env,
                 actor_hidden_nn=np.array([16, 16]),
                 critic_hidden_nn=np.array([64, 64]),
                 actor_lr=0.001, critic_lr=0.001,
                 gamma=0.99,
                 full_episode_updates=True):
        super().__init__(
            env,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            use_critic=True,
            critic_type='V',
        )
        self.full_episode_updates = bool(full_episode_updates)

    def update(self, **kwargs):
        """Actor-critic update on a trajectory.

        full_episode_updates=True: classic Monte-Carlo AC. Returns G_t are
        accumulated from the trajectory; a non-terminal tail (next_states,
        dones) bootstraps with V(s_{T+1}) so partial trajectories remain
        unbiased.

        full_episode_updates=False: one-step TD(0) AC. Target_t = r_t +
        gamma*(1-done_t)*V(s_{t+1}); advantage_t = target_t - V(s_t).
        """
        states = kwargs["states"]
        rewards = kwargs["rewards"]
        log_probs = kwargs["log_probs"]
        next_states = kwargs.get("next_states")
        dones = kwargs.get("dones")

        log_probs_t = torch.stack(log_probs)
        states_tensor = torch.as_tensor(np.array(states), dtype=torch.float32)
        assert self.critic is not None
        assert self.critic_optimizer is not None

        if self.full_episode_updates:
            bootstrap = 0.0
            if next_states is not None and dones is not None and len(rewards) > 0:
                last_done = bool(dones[-1])
                if not last_done:
                    last_next_state = torch.as_tensor(
                        np.array(next_states[-1])[None, :], dtype=torch.float32
                    )
                    with torch.no_grad():
                        bootstrap = float(self.critic(last_next_state).squeeze().item())
            rewards_seq = list(rewards)
            G_t = torch.zeros(len(rewards_seq), dtype=torch.float32)
            running = bootstrap
            for t in reversed(range(len(rewards_seq))):
                running = float(rewards_seq[t]) + self.gamma * running
                G_t[t] = running
            G_t = G_t.detach()

            critic_values = self.critic(states_tensor).squeeze(-1)
            actor_loss = -torch.sum(G_t * log_probs_t)
            critic_loss = torch.sum((G_t - critic_values) ** 2)
        else:
            if next_states is None or dones is None:
                raise ValueError(
                    "TSP_AC_Agent.update requires next_states and dones when "
                    "full_episode_updates=False (TD(0) mode)."
                )
            next_states_tensor = torch.as_tensor(np.array(next_states), dtype=torch.float32)
            rewards_t = torch.as_tensor(np.array(rewards), dtype=torch.float32)
            dones_t = torch.as_tensor(np.array(dones), dtype=torch.float32)
            with torch.no_grad():
                v_next = self.critic(next_states_tensor).squeeze(-1)
            td_target = (rewards_t + self.gamma * (1.0 - dones_t) * v_next).detach()
            critic_values = self.critic(states_tensor).squeeze(-1)
            advantages = (td_target - critic_values).detach()
            actor_loss = -torch.sum(advantages * log_probs_t)
            critic_loss = torch.sum((td_target - critic_values) ** 2)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
