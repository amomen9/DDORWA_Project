"""Compact stochastic TSP environment.

State: current city + visited non-depot cities.  Actions 0..n-2 mean go to
city 1..n-1.  When the last non-depot city is reached, the env automatically
returns to depot 0 and terminates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal
import numpy as np

DelayDistribution = Literal["uniform", "fixed", "none"]


@dataclass(frozen=True)
class Transition:
    next_state: tuple[int, int]
    reward: float
    done: bool


class StochasticTSPEnv:
    def __init__(
        self,
        distance_matrix,
        max_delay_matrix=None,
        delay_mask=None,
        uncertain_routes: Iterable[tuple[int, int]] | None = None,  # 1-indexed
        delay_distribution: DelayDistribution = "uniform",
        seed: int | None = None,
    ):
        self.base = np.asarray(distance_matrix, dtype=np.float32)
        if self.base.ndim != 2 or self.base.shape[0] != self.base.shape[1]:
            raise ValueError("distance_matrix must be square")
        self.n = int(self.base.shape[0])
        self.n_actions = max(0, self.n - 1)
        self.max_delay = np.zeros_like(self.base) if max_delay_matrix is None else np.asarray(max_delay_matrix, dtype=np.float32)
        if delay_mask is None:
            self.delay_mask = np.zeros_like(self.base, dtype=np.float32)
            if uncertain_routes is None:
                self.delay_mask[:] = (self.max_delay > 0).astype(np.float32)
            else:
                for i, j in uncertain_routes:
                    self.delay_mask[i - 1, j - 1] = 1.0
        else:
            self.delay_mask = np.asarray(delay_mask, dtype=np.float32)
        np.fill_diagonal(self.delay_mask, 0.0)
        self.delay_distribution = delay_distribution
        self.rng = np.random.default_rng(seed)
        self.realized = self.base.copy()
        self.reset()

    def clone_with_seed(self, seed: int | None = None) -> "StochasticTSPEnv":
        return StochasticTSPEnv(self.base, self.max_delay, self.delay_mask, None, self.delay_distribution, seed)

    @property
    def start_state(self) -> tuple[int, int]:
        return (0, 0)  # current city, visited mask over cities 1..n-1

    @property
    def full_mask(self) -> int:
        return (1 << (self.n - 1)) - 1

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.realized = self._sample_realized_matrix()
        self.current, self.visited_mask, self.total_cost = 0, 0, 0.0
        return self.observation(), {}

    def _sample_realized_matrix(self) -> np.ndarray:
        if self.delay_distribution == "none":
            delay = np.zeros_like(self.base)
        elif self.delay_distribution == "fixed":
            delay = self.max_delay * self.delay_mask
        elif self.delay_distribution == "uniform":
            delay = self.rng.uniform(0.0, 1.0, self.base.shape).astype(np.float32) * self.max_delay * self.delay_mask
        else:
            raise ValueError(f"unknown delay_distribution={self.delay_distribution}")
        out = self.base + delay
        np.fill_diagonal(out, 0.0)
        return out.astype(np.float32)

    def observation(self) -> np.ndarray:
        denom = max(1, self.n - 1)
        visited_count = int(self.visited_mask.bit_count())
        return np.array([
            self.current / denom,
            visited_count / denom,
            (denom - visited_count) / denom,
            min(self.total_cost / max(1.0, float(self.base.max()) * self.n), 10.0),
        ], dtype=np.float32)

    def valid_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        for a in range(self.n_actions):
            city_bit = 1 << a
            mask[a] = (self.visited_mask & city_bit) == 0
        return mask

    def expected_edge_cost(self, i: int, j: int) -> float:
        factor = 0.5 if self.delay_distribution == "uniform" else 1.0 if self.delay_distribution == "fixed" else 0.0
        return float(self.base[i, j] + factor * self.delay_mask[i, j] * self.max_delay[i, j])

    def transition(self, state: tuple[int, int], action: int) -> Transition:
        """Expected-model transition used by value iteration."""
        current, mask = state
        next_city = int(action) + 1
        bit = 1 << (next_city - 1)
        if action < 0 or action >= self.n_actions or (mask & bit):
            return Transition(state, -1e6, True)
        new_mask = mask | bit
        cost = self.expected_edge_cost(current, next_city)
        done = new_mask == self.full_mask
        if done:
            cost += self.expected_edge_cost(next_city, 0)
            next_city = 0
        return Transition((next_city, new_mask), -cost, done)

    def step(self, action: int):
        mask = self.valid_action_mask()
        if action < 0 or action >= self.n_actions or not mask[action]:
            return self.observation(), -1e6, True, False, {"invalid": True}
        next_city = int(action) + 1
        cost = float(self.realized[self.current, next_city])
        self.visited_mask |= 1 << (next_city - 1)
        done = self.visited_mask == self.full_mask
        if done:
            cost += float(self.realized[next_city, 0])
            self.current = 0
        else:
            self.current = next_city
        self.total_cost += cost
        return self.observation(), -cost, done, False, {"cost": cost, "next_city": next_city, "current": self.current}

    def run_actions(self, actions: list[int], seed: int | None = None) -> dict:
        obs, _ = self.reset(seed)
        route, ret, done = [0], 0.0, False
        for a in actions:
            obs, r, done, _, info = self.step(a)
            ret += float(r)
            route.append(int(info.get("next_city", int(a) + 1)))
            if done:
                route.append(0)
                break
        return {"route": route, "cost": -ret, "return": ret, "done": done}


def actions_from_route(route: list[int]) -> list[int]:
    return [city - 1 for city in route[1:-1]]
