"""
Environment.py - TSP problem instance with optional realized stochastic feedback.

The class keeps the old fixed-matrix behavior by default so Dynamic Programming
code is not broken.  For online/learning agents, set use_realized_feedback=True.
Then every reset samples a hidden realized duration matrix and step() returns
rewards from that realized matrix.
"""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np

from mylibrary import (
    generate_random_duration_matrix,
    generate_random_potential_uncertainty_matrix,
    tour_cost,
)


class StochasticTSPEnvironment:
    """TSP environment with deterministic model tables and optional random feedback.

    Parameters
    ----------
    duration_matrix:
        Base travel-time matrix.  This is what fixed-matrix DP agents use.
    potential_uncertainty_matrix:
        Maximum possible delay matrix.  If None, one is generated.
    uncertain_routes:
        Optional list of 1-indexed directed edges where traffic can occur.
        If None, all edges are treated as uncertainty-active, matching the old
        behavior.
    use_realized_feedback:
        If False, step() uses duration_matrix exactly as before.
        If True, step() uses a sampled realized matrix:
            base + sampled traffic delay.
        This is intended for A2C/heuristic online interaction.
    sample_on_reset:
        If True and use_realized_feedback=True, each reset samples a new hidden
        realized traffic matrix.
    delay_distribution:
        Currently supports "uniform" and "fixed".
        "uniform": delay_ij ~ Uniform(0, potential_uncertainty_ij)
        "fixed"  : delay_ij = potential_uncertainty_ij
    """

    def __init__(
        self,
        duration_matrix,
        potential_uncertainty_matrix=None,
        uncertain_routes=None,
        uncertainty_scale=0.2,
        uncertainty_symmetric=False,
        initialize_model=True,
        seed=None,
        *,
        use_realized_feedback: bool = False,
        sample_on_reset: bool = True,
        delay_distribution: Literal["uniform", "fixed"] = "uniform",
    ):
        if uncertain_routes is not None:
            if not isinstance(uncertain_routes, list):
                raise TypeError("uncertain_routes must be a list of (city1, city2) tuples.")
            for route in uncertain_routes:
                if not isinstance(route, tuple) or len(route) != 2:
                    raise TypeError("Each uncertain route must be a tuple of two integers.")
                city1, city2 = route
                if not isinstance(city1, int) or not isinstance(city2, int):
                    raise TypeError("Each uncertain route must contain integer city indices.")
            self.uncertain_routes = uncertain_routes
        else:
            self.uncertain_routes = None

        self.duration_matrix = duration_matrix
        self.potential_uncertainty_matrix = potential_uncertainty_matrix
        self.uncertainty_scale = uncertainty_scale
        self.uncertainty_symmetric = uncertainty_symmetric
        self.initialize_model = initialize_model
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.use_realized_feedback = bool(use_realized_feedback)
        self.sample_on_reset = bool(sample_on_reset)
        self.delay_distribution = delay_distribution

        self.uncertainty_inclusion_matrix: np.ndarray | None = None
        self.stochastic_duration_matrix: np.ndarray | None = None
        self.current_realized_delay_matrix: np.ndarray | None = None
        self.current_realized_duration_matrix: np.ndarray | None = None
        self.DP_Table: np.ndarray | None = None
        self.subset_row_by_city: dict[int, dict[tuple[int, ...], int]] | None = None
        self.p_sas: np.ndarray | None = None
        self.r_sas: np.ndarray | None = None
        self.current_subset: frozenset[int] | None = None

        if self.initialize_model:
            self._construct_model()
        else:
            self.duration_matrix = np.asarray(self.duration_matrix, dtype=float)
            self.n = len(self.duration_matrix)
            self.n_states = (self.n - 1) * (2 ** max(0, self.n - 2))
            self.n_actions = self.n - 1
            self._prepare_uncertainty_matrices()

        self.current_realized_delay_matrix = np.zeros_like(self.duration_matrix, dtype=float)
        self.current_realized_duration_matrix = np.asarray(self.duration_matrix, dtype=float).copy()
        if self.use_realized_feedback and not self.sample_on_reset:
            self.sample_realized_duration_matrix()

    @classmethod
    def from_matrix(cls, matrix, **kwargs):
        """Create a TSP environment from an explicit base duration matrix."""
        return cls(matrix, **kwargs)

    @classmethod
    def random_instance(cls, n, min_durn=1, max_durn=100, symmetric=True, seed=None, **kwargs):
        """Create a random TSP instance."""
        matrix = generate_random_duration_matrix(n, min_durn, max_durn, symmetric, seed)
        return cls(matrix, seed=seed, **kwargs)

    @classmethod
    def random_uncertainty_instance(cls, n, min_durn=1, max_durn=100, symmetric=True, seed=None, **kwargs):
        """Create a random TSP instance with a random potential uncertainty matrix."""
        duration_matrix = generate_random_duration_matrix(n, min_durn, max_durn, symmetric, seed)
        potential_uncertainty_matrix = generate_random_potential_uncertainty_matrix(
            duration_matrix, 0, 10, symmetric, seed
        )
        return cls(
            duration_matrix,
            potential_uncertainty_matrix=potential_uncertainty_matrix,
            seed=seed,
            **kwargs,
        )

    def _prepare_uncertainty_matrices(self):
        self.duration_matrix = np.asarray(self.duration_matrix, dtype=float)
        self.n = len(self.duration_matrix)
        self.n_actions = self.n - 1

        if self.uncertain_routes:
            self.uncertainty_inclusion_matrix = np.zeros((self.n, self.n), dtype=float)
            for city1, city2 in self.uncertain_routes:
                if city1 < 1 or city1 > self.n or city2 < 1 or city2 > self.n:
                    raise ValueError("uncertain_routes entries must use 1-indexed city names within matrix bounds.")
                self.uncertainty_inclusion_matrix[city1 - 1, city2 - 1] = 1.0
        else:
            self.uncertainty_inclusion_matrix = np.ones((self.n, self.n), dtype=float)
            np.fill_diagonal(self.uncertainty_inclusion_matrix, 0.0)

        if self.potential_uncertainty_matrix is None:
            self.potential_uncertainty_matrix = generate_random_potential_uncertainty_matrix(
                self.duration_matrix,
                0,
                self.uncertainty_scale,
                self.uncertainty_symmetric,
                self.seed,
            )
        else:
            self.potential_uncertainty_matrix = np.asarray(self.potential_uncertainty_matrix, dtype=float)

        if self.uncertainty_inclusion_matrix.shape != self.duration_matrix.shape:
            raise ValueError("Duration and inclusion matrices must have the same dimensions.")
        if self.potential_uncertainty_matrix.shape != self.duration_matrix.shape:
            raise ValueError("Duration and potential uncertainty matrices must have the same dimensions.")

        self.stochastic_duration_matrix = (
            self.duration_matrix
            + self.uncertainty_inclusion_matrix * self.potential_uncertainty_matrix
        )

    def sample_realized_duration_matrix(self):
        """Sample the hidden matrix used for realized feedback in this episode."""
        base = np.asarray(self.duration_matrix, dtype=float)
        potential = np.asarray(self.potential_uncertainty_matrix, dtype=float)
        active = np.asarray(self.uncertainty_inclusion_matrix, dtype=float)

        if self.delay_distribution == "uniform":
            delay = self.rng.uniform(low=0.0, high=potential) * active
        elif self.delay_distribution == "fixed":
            delay = potential * active
        else:
            raise ValueError(f"Unknown delay_distribution: {self.delay_distribution}")

        np.fill_diagonal(delay, 0.0)
        self.current_realized_delay_matrix = delay
        self.current_realized_duration_matrix = base + delay
        return self.current_realized_duration_matrix

    def _feedback_matrix(self):
        """Matrix used by step() for realized interaction feedback."""
        if self.use_realized_feedback:
            if self.current_realized_duration_matrix is None:
                self.sample_realized_duration_matrix()
            return self.current_realized_duration_matrix
        return self.duration_matrix

    def _state_to_location(self, state):
        DP_Table = self.DP_Table
        if DP_Table is None:
            raise ValueError("State table has not been initialized.")
        return np.array(np.unravel_index(state, DP_Table.shape))

    def _location_to_state(self, location):
        DP_Table = self.DP_Table
        if DP_Table is None:
            raise ValueError("State table has not been initialized.")
        return int(np.ravel_multi_index(location, DP_Table.shape))

    def _subset_list_for_city(self, current_city):
        other_cities = [city for city in range(1, self.n) if city != current_city]
        subsets: list[tuple[int, ...]] = [tuple()]
        for size in range(1, len(other_cities) + 1):
            subsets.extend([tuple(combo) for combo in itertools.combinations(other_cities, size)])
        return subsets

    def _construct_state_table(self):
        if self.n < 2:
            self.DP_Table = np.empty((1, 1), dtype=object)
            self.subset_row_by_city = {}
            return
        self.DP_Table = np.empty((2 ** max(0, self.n - 2), self.n - 1), dtype=object)
        self.subset_row_by_city = {}
        for current_city in range(1, self.n):
            subsets = self._subset_list_for_city(current_city)
            self.subset_row_by_city[current_city] = {subset: row for row, subset in enumerate(subsets)}
            for row, subset in enumerate(subsets):
                self.DP_Table[row, current_city - 1] = (subset, current_city)

    def _construct_model(self):
        """Construct deterministic model tables from stochastic_duration_matrix.

        This preserves the old DP/model logic.  It does not use realized random
        feedback, because p_sas/r_sas are fixed planning tables.
        """
        self.duration_matrix = np.asarray(self.duration_matrix, dtype=float)
        self.n = len(self.duration_matrix)
        self.set_size = 0
        self.n_states = (self.n - 1) * (2 ** max(0, self.n - 2))
        self.n_actions = self.n - 1
        self.start_location = 0
        self.goal_location = 0
        self.reward_per_step = 0.0

        self._prepare_uncertainty_matrices()
        self._construct_state_table()

        if self.n <= 1:
            self.p_sas = np.zeros((1, 1, 1), dtype=float)
            self.r_sas = np.zeros((1, 1, 1), dtype=float)
            return self.p_sas, self.r_sas

        assert self.DP_Table is not None
        assert self.subset_row_by_city is not None
        assert self.stochastic_duration_matrix is not None

        self.p_sas = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        self.r_sas = np.full((self.n_states, self.n_actions, self.n_states), -1e9, dtype=float)

        for state in range(self.n_states):
            row, col = self._state_to_location(state)
            visited_before_current, current_city = self.DP_Table[row, col]
            visited = set(visited_before_current)
            visited.add(current_city)
            unvisited_cities = [city for city in range(1, self.n) if city not in visited]

            if not unvisited_cities:
                terminal_reward = -float(self.stochastic_duration_matrix[current_city, 0])
                self.p_sas[state, :, state] = 1.0
                self.r_sas[state, :, state] = terminal_reward
                continue

            for action in range(self.n_actions):
                next_city = action + 1
                if next_city == current_city or next_city in visited:
                    self.p_sas[state, action, state] = 1.0
                    self.r_sas[state, action, state] = -1e9
                    continue

                next_visited_before_current = tuple(sorted(visited))
                next_row = self.subset_row_by_city[next_city][next_visited_before_current]
                next_col = next_city - 1
                next_state = self._location_to_state((next_row, next_col))
                self.p_sas[state, action, next_state] = 1.0
                self.r_sas[state, action, next_state] = -float(self.stochastic_duration_matrix[current_city, next_city])

        return self.p_sas, self.r_sas

    def model(self, s, a):
        """Return fixed p(s'|s,a), r(s,a,s') model vectors."""
        if self.initialize_model:
            return self.p_sas[s, a], self.r_sas[s, a]
        raise ValueError("set initialize_model=True when creating Environment")

    def _build_observation(self):
        max_city_index = max(1, self.n - 1)
        max_state_index = max(1, self.n_states - 1)
        max_cost = float(max(1.0, np.max(self.duration_matrix) * max(1, self.n)))
        return np.array(
            [
                float(self.current_location) / max_city_index,
                float(self.current_state) / max_state_index,
                float(len(self.current_visited_cities)) / max(1, self.n),
                float(self.current_cost) / max_cost,
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        """Reset to depot.  Optionally sample a new realized traffic matrix."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        if self.use_realized_feedback and self.sample_on_reset:
            self.sample_realized_duration_matrix()

        self.current_location = 0
        self.current_subset = frozenset()
        self.current_state = 0
        self.current_visited_cities = {0}
        self.current_cost = 0.0
        self.current_step_count = 0
        self.done = False
        self.obs = self._build_observation()
        return self.obs, {}

    def step(self, action):
        """Advance one city-selection step and return realized feedback."""
        if not hasattr(self, "obs"):
            self.reset()
        if self.done:
            return self.obs, 0.0, True, False, {}

        action = int(action)
        next_city = action + 1
        cost_matrix = self._feedback_matrix()

        invalid_action = (
            next_city <= 0
            or next_city >= self.n
            or next_city in self.current_visited_cities
        )

        reward = 0.0
        edge_info = None
        if invalid_action:
            reward = -1e9
        else:
            from_city = int(self.current_location)
            actual_edge_cost = float(cost_matrix[from_city, next_city])
            base_edge_cost = float(self.duration_matrix[from_city, next_city])
            realized_delay = actual_edge_cost - base_edge_cost
            reward = -actual_edge_cost
            self.current_cost += actual_edge_cost
            edge_info = {
                "from_city": from_city,
                "to_city": next_city,
                "base_edge_cost": base_edge_cost,
                "realized_delay": float(realized_delay),
                "actual_edge_cost": actual_edge_cost,
            }

            self.current_location = next_city
            self.current_visited_cities.add(next_city)
            self.current_subset = frozenset(
                city for city in self.current_visited_cities
                if city not in {0, self.current_location}
            )

            if len(self.current_visited_cities) == self.n:
                return_cost = float(cost_matrix[self.current_location, 0])
                return_base = float(self.duration_matrix[self.current_location, 0])
                reward -= return_cost
                self.current_cost += return_cost
                edge_info["return_to_depot"] = {
                    "from_city": int(self.current_location),
                    "to_city": 0,
                    "base_edge_cost": return_base,
                    "realized_delay": float(return_cost - return_base),
                    "actual_edge_cost": return_cost,
                }
                self.current_location = 0
                self.current_visited_cities.add(0)
                self.current_subset = frozenset(city for city in self.current_visited_cities if city != 0)
                self.done = True
                self.current_state = 0
            elif self.DP_Table is not None and self.subset_row_by_city is not None:
                next_subset = tuple(sorted(self.current_subset))
                row_map = self.subset_row_by_city[self.current_location]
                next_row = row_map[next_subset]
                next_col = self.current_location - 1
                self.current_state = self._location_to_state((next_row, next_col))
            else:
                self.current_state = 0

        self.current_step_count += 1
        truncated = not self.done and self.current_step_count >= (self.n + 1)
        if truncated:
            self.done = True

        self.obs = self._build_observation()
        info = {
            "current_location": self.current_location,
            "current_state": self.current_state,
            "visited_cities": sorted(self.current_visited_cities),
            "invalid_action": bool(invalid_action),
            "edge_info": edge_info,
            "total_cost": float(self.current_cost),
            "feedback_mode": "realized" if self.use_realized_feedback else "base",
        }
        return self.obs, float(reward), self.done, truncated, info

    def render(self):
        if not hasattr(self, "obs"):
            self.reset()
        canvas = np.zeros((64, 64, 3), dtype=np.uint8)
        location_scale = max(1, self.n - 1)
        visited_scale = max(1, self.n)
        x_pos = int(round((self.current_location / location_scale) * 60))
        x_pos = max(0, min(60, x_pos))
        canvas[:, x_pos:x_pos + 4, 0] = 220
        canvas[:, x_pos:x_pos + 4, 1] = 180
        progress = int(round((len(self.current_visited_cities) / visited_scale) * 64))
        canvas[56:64, :progress, 1] = 220
        canvas[56:64, :progress, 2] = 80
        cost_cap = float(max(1.0, np.max(self.duration_matrix) * max(1, self.n)))
        cost_ratio = min(1.0, self.current_cost / cost_cap)
        cost_width = int(round(cost_ratio * 64))
        canvas[48:54, :cost_width, 2] = 220
        return canvas

    def close(self):
        return None

    def get_duration(self, i, j):
        return self.duration_matrix[i][j]

    def get_num_cities(self):
        return self.n

    def validate_tour(self, tour):
        if len(tour) != self.n + 1:
            return False
        if tour[0] != 0 or tour[-1] != 0:
            return False
        visited = set(tour[1:-1])
        return len(visited) == self.n - 1 and visited == set(range(1, self.n))

    def tour_cost(self, tour, *, matrix="planning"):
        """Compute tour cost.

        matrix="base"      -> duration_matrix
        matrix="planning"  -> stochastic_duration_matrix, old behavior
        matrix="realized"  -> current_realized_duration_matrix
        """
        if matrix == "base":
            cost_matrix = self.duration_matrix
        elif matrix == "realized":
            cost_matrix = self.current_realized_duration_matrix
        elif matrix == "planning":
            cost_matrix = self.stochastic_duration_matrix if self.stochastic_duration_matrix is not None else self.duration_matrix
        else:
            raise ValueError("matrix must be 'base', 'planning', or 'realized'")
        return tour_cost(cost_matrix, tour)

    def __str__(self):
        lines = [f"TSP Instance with {self.n} cities", "duration matrix:"]
        header = "     " + "".join(f"{j + 1:>6}" for j in range(self.n))
        lines.append(header)
        lines.append("     " + "-" * (6 * self.n))
        for i in range(self.n):
            row = f"{i + 1:>3} |" + "".join(f"{self.duration_matrix[i][j]:>6.1f}" for j in range(self.n))
            lines.append(row)
        return "\n".join(lines)


TSPEnvironment = StochasticTSPEnvironment
