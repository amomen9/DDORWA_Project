"""
TSP_REINFORCE_Agent.py - REINFORCE policy-gradient agent for TSP.
"""

import numpy as np
import torch

from TSP_Policy_Based_Agent import TSP_Policy_Based_Agent


class TSP_REINFORCE_Agent(TSP_Policy_Based_Agent):
    """REINFORCE (Monte-Carlo policy gradient) for TSP."""

    def __init__(self, env,
                 actor_hidden_nn=np.array([16, 16]),
                 actor_lr=0.001,
                 gamma=0.99):
        super().__init__(
            env,
            actor_hidden_nn=actor_hidden_nn,
            actor_lr=actor_lr,
            gamma=gamma,
            use_critic=False,
        )

    def update(self, **kwargs):
        """REINFORCE policy gradient update on a full episode trajectory."""
        log_probs = kwargs["log_probs"]
        rewards = kwargs["rewards"]

        G = self.compute_discounted_returns(rewards)
        G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)

        policy_loss = torch.stack([-lp * g for lp, g in zip(log_probs, G)]).sum()
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()
