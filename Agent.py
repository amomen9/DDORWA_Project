"""
Agent.py - compatibility helpers for legacy imports.

The DP TSP solver has been moved to TSP_DP_Agent.py as TSP_DP_Agent.
This module keeps the small utility surface that other files still import.
"""

from __future__ import annotations

from importlib import import_module, util as importlib_util
from typing import Any

_TORCH_AVAILABLE = importlib_util.find_spec("torch") is not None


class BaseAgent:
    """Minimal compatibility base class for reinforcement-learning agents."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()


def trained_nn_policy(actor, obs):
    """Map a trained actor network and observation to a discrete action."""
    if _TORCH_AVAILABLE:
        torch = import_module("torch")
        if isinstance(actor, torch.nn.Module):
            with torch.no_grad():
                state = torch.as_tensor(obs, dtype=torch.float32)
                logit = actor(state)
                prob = torch.sigmoid(logit).item()
            return int(prob >= 0.5)

    action = actor(obs)
    if isinstance(action, tuple):
        action = action[0]
    if hasattr(action, "item"):
        try:
            action = action.item()
        except Exception:
            pass
    return int(action)
