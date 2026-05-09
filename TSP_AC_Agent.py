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
                 gamma=0.99):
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

    def update(self, **kwargs):
        """Actor-critic update using Monte-Carlo returns as the critic target."""
        states = kwargs["states"]
        rewards = kwargs["rewards"]
        log_probs = kwargs["log_probs"]

        G_t = self.compute_discounted_returns(rewards).detach()
        log_probs = torch.stack(log_probs)

        actor_loss = -torch.sum(G_t * log_probs)

        states_tensor = torch.as_tensor(np.array(states), dtype=torch.float32)
        assert self.critic is not None
        assert self.critic_optimizer is not None
        critic_values = self.critic(states_tensor).squeeze()
        critic_loss = torch.sum((G_t - critic_values) ** 2)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
