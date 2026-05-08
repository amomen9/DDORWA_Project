"""
Environment.py - TSP problem instance (duration matrix, uncertainty matrix, and validation).
"""

import itertools

import numpy as np

from mylibrary import generate_random_duration_matrix, generate_random_potential_uncertainty_matrix, tour_cost


class StochasticTSPEnvironment:
    """Represents a TSP problem instance defined by a duration matrix."""

    def __init__(
        self,
        duration_matrix,
        potential_uncertainty_matrix=None,
        uncertain_routes=None,
        uncertainty_scale=0.3,
        uncertainty_symmetric=False,
        initialize_model=False,
        seed=None,
    ):

        self.n_cities = len(duration_matrix)
        self.duration_matrix = duration_matrix
        self.potential_uncertainty_matrix = potential_uncertainty_matrix
        self.uncertainty_scale = uncertainty_scale
        self.uncertainty_symmetric = uncertainty_symmetric
        self.initialize_model = initialize_model
        self.seed = seed
        self.uncertainty_inclusion_matrix: np.ndarray | None = None
        self.stochastic_duration_matrix: np.ndarray | None = None

        if uncertain_routes is not None:
            if not isinstance(uncertain_routes, list):
                raise TypeError("uncertain_routes must be a list of (city_i, city_j) tuples.")
            for route in uncertain_routes:
                if not isinstance(route, tuple) or len(route) != 2:
                    raise TypeError("Each uncertain route must be a tuple of two integers.")
                city_i, city_j = route
                if not isinstance(city_i, int) or not isinstance(city_j, int):
                    raise TypeError("Each uncertain route must contain integer city indices.")
            self.uncertain_routes = uncertain_routes
        else:
            self.uncertain_routes = None
            
        # Only built when initialize_model=True
        self.DP_Table: np.ndarray | None = None
        self.subset_row_by_city: dict[int, dict[tuple[int, ...], int]] | None = None
        self.p_sas: np.ndarray | None = None
        self.r_sas: np.ndarray | None = None

        self.current_subset: frozenset[int] | None = None

        self._construct_model()

    @classmethod
    def from_matrix(cls, matrix):
        """Create a TSP environment from an explicit duration matrix."""
        return cls(matrix)

    @classmethod
    def generate_stochastic_duration_matrix(cls, duration_matrix, min_uncertainty=0.0, max_uncertainty=10.0, uncertainty_scale = 0.3, uncertainty_symmetric=False, seed=None):
        """Generate a stochastic duration matrix by adding random uncertainty to a base duration matrix."""
        return generate_random_potential_uncertainty_matrix(
            matrix_length=self.n_cities,
            min_uncertainty=min_uncertainty,
            max_uncertainty=max_uncertainty,
            uncertainty_scale=self.uncertainty_scale,
            uncertainty_symmetric=uncertainty_symmetric,
            seed=seed,
        )   
        
        
    @classmethod
    def random_instance(cls, n, min_durn=1, max_durn=100, symmetric=True, seed=None):
        """Create a random TSP instance."""
        matrix = generate_random_duration_matrix(n, min_durn, max_durn, symmetric, seed)
        return cls(matrix)

    @classmethod
    def random_uncertainty_instance(cls, n, min_durn=1, max_durn=100, min_uncertainty = 0, max_uncertainty = 10, uncertainty_scale = 0.3, symmetric=True, seed=None):
        """Create a random TSP instance with a random potential uncertainty matrix."""
        duration_matrix = generate_random_duration_matrix(n, min_durn, max_durn, symmetric, seed)
        potential_uncertainty_matrix = generate_random_potential_uncertainty_matrix(
            matrix_length=self.n_cities,
            min_uncertainty=min_uncertainty,
            max_uncertainty=max_uncertainty,
            uncertainty_scale=uncertainty_scale,
            uncertainty_symmetric=symmetric,
            seed=seed,            
        )
        return cls(duration_matrix, potential_uncertainty_matrix=potential_uncertainty_matrix)

    def _state_to_location(self, state):
        """Bring a scalar state index to an (row, column) location in DP_Table."""
        DP_Table = self.DP_Table
        if DP_Table is None:
            raise ValueError("State table has not been initialized.")
        return np.array(np.unravel_index(state, DP_Table.shape))

    def _location_to_state(self, location):
        """Bring an (row, column) location in DP_Table to a scalar state index."""
        DP_Table = self.DP_Table
        if DP_Table is None:
            raise ValueError("State table has not been initialized.")
        return int(np.ravel_multi_index(location, DP_Table.shape))

    def _subset_list_for_city(self, current_city):
        """Return all subset tuples that exclude the current city."""
        other_cities = [city for city in range(1, self.n) if city != current_city]
        subsets: list[tuple[int, ...]] = [tuple()]
        for size in range(1, len(other_cities) + 1):
            subsets.extend([tuple(combo) for combo in itertools.combinations(other_cities, size)])
        return subsets

    def _construct_state_table(self):
        """Build a DP_Table of states as (visited_cities_before_current_city, current_city)."""
        self.DP_Table = np.empty((2 ** (self.n - 2), self.n - 1), dtype=object)
        self.subset_row_by_city = {}

        for current_city in range(1, self.n):
            subsets = self._subset_list_for_city(current_city)
            self.subset_row_by_city[current_city] = {subset: row for row, subset in enumerate(subsets)}

            for row, subset in enumerate(subsets):
                self.DP_Table[row, current_city - 1] = (subset, current_city)

    def _construct_model(self):
        """
        Construct the TSP environment.

        Core (always built):
        - duration_matrix
        - uncertainty inclusion matrix
        - potential uncertainty matrix
        - stochastic_duration_matrix (used for rewards and tour_cost)

        Heavy (only when initialize_model=True):
        - DP_Table and subset_row_by_city
        - p_sas/r_sas transition tensors used by env.model()
        """
        self.duration_matrix = np.asarray(self.duration_matrix, dtype=float)

        self.n = len(self.duration_matrix)
        self.set_size = 0
        self.n_states = (self.n - 1) * (2 ** (self.n - 2))
        self.n_actions = self.n - 1
        self.start_location = 0
        self.goal_location = 0
        self.reward_per_step = 0.0

        if self.uncertain_routes:
            self.uncertainty_inclusion_matrix = np.zeros((self.n, self.n), dtype=float)
            for city_i, city_j in self.uncertain_routes:
                if city_i < 1 or city_i > self.n or city_j < 1 or city_j > self.n:
                    raise ValueError(
                        "uncertain_routes entries must use 1-indexed city names within matrix bounds."
                    )
                self.uncertainty_inclusion_matrix[city_i - 1, city_j - 1] = 1.0
        else:
            self.uncertainty_inclusion_matrix = np.ones((self.n, self.n), dtype=float)

        if self.potential_uncertainty_matrix is None:
            self.potential_uncertainty_matrix = generate_random_potential_uncertainty_matrix(
                self.n_cities,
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
            self.duration_matrix + self.uncertainty_inclusion_matrix * self.potential_uncertainty_matrix
        )

        if not self.initialize_model:
            return None

        self._construct_state_table()
        assert self.DP_Table is not None
        assert self.subset_row_by_city is not None
        assert self.stochastic_duration_matrix is not None

        # Transition tensors used by env.model()
        self.p_sas = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        self.r_sas = np.full((self.n_states, self.n_actions, self.n_states), -1e9, dtype=float)

        p_sas = self.p_sas
        r_sas = self.r_sas
        stochastic_duration_matrix = self.stochastic_duration_matrix
        DP_Table = self.DP_Table
        subset_row_by_city = self.subset_row_by_city

        for state in range(self.n_states):
            row, col = self._state_to_location(state)
            visited_before_current, current_city = DP_Table[row, col]
            visited = set(visited_before_current)
            visited.add(current_city)

            unvisited_cities = [city for city in range(1, self.n) if city not in visited]

            if not unvisited_cities:
                terminal_reward = -float(stochastic_duration_matrix[current_city, 0])
                p_sas[state, :, state] = 1.0
                r_sas[state, :, state] = terminal_reward
                continue

            for action in range(self.n_actions):
                next_city = action + 1

                if next_city == current_city or next_city in visited:
                    p_sas[state, action, state] = 1.0
                    r_sas[state, action, state] = -1e9
                    continue

                next_visited_before_current = tuple(sorted(visited))
                next_row = subset_row_by_city[next_city][next_visited_before_current]
                next_col = next_city - 1
                next_state = self._location_to_state((next_row, next_col))

                p_sas[state, action, next_state] = 1.0
                r_sas[state, action, next_state] = -float(stochastic_duration_matrix[current_city, next_city])

        return p_sas, r_sas

    def model(self, s, a):
        """Returns vectors p(s'|s,a) and r(s,a,s') for given s and a."""
        if self.p_sas is None or self.r_sas is None:
            raise ValueError(
                "Transition tensors not initialized. "
                "Create TSPEnvironment with initialize_model=True to build p_sas/r_sas."
            )
        return self.p_sas[s, a], self.r_sas[s, a]

    def _build_observation(self):
        """Build a 4D observation vector for the policy network."""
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

    def reset(self):
        """Set the agent back to the start city 1 (depot) and return the initial state."""
        self.current_location = 0
        self.current_subset = frozenset()
        self.current_state = 0
        self.current_visited_cities = {0}
        self.current_cost = 0.0
        self.current_step_count = 0
        self.done = False
        self.terminated = False
        self.truncated = False
        self.obs = self._build_observation()
        return self.obs, {}

    def step(self, action):
        """Advance one step using a city-selection action."""
        if not hasattr(self, "obs"):
            self.reset()

        if self.done:
            return self.obs, 0.0, self.terminated, self.truncated, {}

        action = int(action)
        next_city = action + 1

        stochastic_duration_matrix = self.stochastic_duration_matrix
        if stochastic_duration_matrix is None:
            raise ValueError("Stochastic duration matrix has not been initialized.")

        invalid_action = (
            next_city <= 0
            or next_city >= self.n
            or next_city in self.current_visited_cities
        )

        if invalid_action:
            reward = -1e9
            self.current_step_count += 1
            self.done = True
            self.terminated = True
            self.truncated = True
            self.obs = self._build_observation()
            info = {
                "current_location": self.current_location,
                "current_state": self.current_state,
                "visited_cities": sorted(self.current_visited_cities),
                "invalid_action": True,
            }
            return self.obs, reward, self.terminated, self.truncated, info

        reward = -float(stochastic_duration_matrix[self.current_location][next_city])
        self.current_cost += -reward
        self.current_location = next_city
        self.current_visited_cities.add(next_city)
        self.current_subset = frozenset(
            city for city in self.current_visited_cities if city not in {0, self.current_location}
        )

        self.current_step_count += 1
        self.terminated = False
        self.truncated = False

        if len(self.current_visited_cities) == self.n:
            reward -= float(stochastic_duration_matrix[self.current_location][0])
            self.current_cost += float(stochastic_duration_matrix[self.current_location][0])
            self.current_location = 0
            self.current_visited_cities.add(0)
            self.current_subset = frozenset(city for city in self.current_visited_cities if city != 0)
            self.done = True
            self.terminated = True
            self.truncated = False
            self.current_state = 0
        elif self.current_step_count >= (self.n + 1):
            self.done = True
            self.terminated = False
            self.truncated = True
        elif self.DP_Table is not None and self.subset_row_by_city is not None:
            subset_row_by_city = self.subset_row_by_city
            next_subset = tuple(sorted(self.current_subset))
            row_map = subset_row_by_city[self.current_location]
            next_row = row_map[next_subset]
            next_col = self.current_location - 1
            self.current_state = self._location_to_state((next_row, next_col))
        else:
            self.current_state = 0

        self.obs = self._build_observation()
        info = {
            "current_location": self.current_location,
            "current_state": self.current_state,
            "visited_cities": sorted(self.current_visited_cities),
        }
        return self.obs, reward, self.terminated, self.truncated, info

    def render(self):
        """Return a lightweight RGB visualization of the current episode state."""
        if not hasattr(self, "obs"):
            self.reset()

        canvas = np.zeros((64, 64, 3), dtype=np.uint8)
        location_scale = max(1, self.n - 1)
        visited_scale = max(1, self.n)

        x_pos = int(round((self.current_location / location_scale) * 60))
        x_pos = max(0, min(60, x_pos))
        canvas[:, x_pos : x_pos + 4, 0] = 220
        canvas[:, x_pos : x_pos + 4, 1] = 180

        progress = int(round((len(self.current_visited_cities) / visited_scale) * 64))
        canvas[56:64, :progress, 1] = 220
        canvas[56:64, :progress, 2] = 80

        cost_cap = float(max(1.0, np.max(self.duration_matrix) * max(1, self.n)))
        cost_ratio = min(1.0, self.current_cost / cost_cap)
        cost_width = int(round(cost_ratio * 64))
        canvas[48:54, :cost_width, 2] = 220

        return canvas

    def close(self):
        """Compatibility no-op."""
        return None

    def get_duration(self, i, j):
        return self.duration_matrix[i][j]

    def get_num_cities(self):
        return self.n

    def validate_tour(self, tour):
        """Check Hamiltonian-tour validity (Ref: slide 15 TSP constraints intuition)."""
        if len(tour) != self.n + 1:
            return False
        if tour[0] != 0 or tour[-1] != 0:
            return False
        visited = set(tour[1:-1])
        return len(visited) == self.n - 1 and visited == set(range(1, self.n))

    def tour_cost(self, tour):
        """Compute the total travel cost of a tour."""
        cost_matrix = (
            self.stochastic_duration_matrix
            if self.stochastic_duration_matrix is not None
            else self.duration_matrix
        )
        return tour_cost(cost_matrix, tour)

    def __str__(self):
        lines = [f"TSP Instance with {self.n} cities", "duration matrix:"]
        header = "     " + "".join(f"{j + 1:>6}" for j in range(self.n))
        lines.append(header)
        lines.append("     " + "-" * (6 * self.n))
        for i in range(self.n):
            row = f"{i + 1:>3} |" + "".join(f"{self.duration_matrix[i][j]:>6}" for j in range(self.n))
            lines.append(row)
        return "\n".join(lines)


TSPEnvironment = StochasticTSPEnvironment
