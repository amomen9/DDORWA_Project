"""
Agent.py - TSP solver using Dynamic Programming (Held-Karp algorithm).

Implements both bottom-up and top-down approaches using human-readable
subset tuples instead of bitmask integers. Finds ALL optimal tours
(up to a configurable limit).
"""

from mylibrary import subsets_of_size, format_tour

_EPS = 1e-9  # tolerance for floating-point cost comparison


class TSPAgentDP:
    """Solves TSP exactly using the Held-Karp DP algorithm."""

    def __init__(self, env):
        self.env = env
        self.n = env.get_num_cities()
        self.dist = env.dist
        self.optimal_cost = None
        self.optimal_tours = []

    def solve(self, method="bottom_up", max_tours=1000):
        """Solve the TSP instance.

        Parameters
        ----------
        method : str
            "bottom_up" or "top_down".
        max_tours : int
            Maximum number of optimal tours to enumerate.

        Returns
        -------
        (optimal_cost, list_of_tours)
        """
        if method == "bottom_up":
            return self._solve_bottom_up(max_tours)
        if method == "top_down":
            return self._solve_top_down(max_tours)
        raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def _remove_city(cities: tuple[int, ...], city: int) -> tuple[int, ...]:
        """Return a tuple with one city removed."""
        return tuple(c for c in cities if c != city)

    # ------------------------------------------------------------------
    # Bottom-up DP
    # ------------------------------------------------------------------

    def _solve_bottom_up(self, max_tours=1000):
        """Bottom-up (iterative) Held-Karp algorithm with tuple subsets."""
        n = self.n
        dist = self.dist

        if n <= 1:
            self.optimal_cost = 0
            self.optimal_tours = [[0, 0]] if n == 1 else []
            return self.optimal_cost, self.optimal_tours

        if n == 2:
            cost = dist[0][1] + dist[1][0]
            self.optimal_cost = cost
            self.optimal_tours = [[0, 1, 0]]
            return self.optimal_cost, self.optimal_tours

        dp = {}

        for city in range(1, n):
            subset = (city,)
            dp[(subset, city)] = dist[0][city]

        for size in range(2, n):
            for subset in subsets_of_size(n, size):
                subset = tuple(sorted(subset))
                for last in subset:
                    prev_subset = self._remove_city(subset, last)
                    best = float("inf")
                    for prev in prev_subset:
                        candidate = dp[(prev_subset, prev)] + dist[prev][last]
                        if candidate < best:
                            best = candidate
                    dp[(subset, last)] = best

        full_subset = tuple(range(1, n))
        best_cost = float("inf")
        for last in full_subset:
            candidate = dp[(full_subset, last)] + dist[last][0]
            if candidate < best_cost:
                best_cost = candidate

        self.optimal_cost = best_cost

        last_cities = [
            last
            for last in full_subset
            if abs(dp[(full_subset, last)] + dist[last][0] - best_cost) < _EPS
        ]

        self.optimal_tours = []
        for last in last_cities:
            remaining = max_tours - len(self.optimal_tours)
            for path in self._backtrack_bu(dp, full_subset, last, remaining):
                self.optimal_tours.append([0] + path + [0])
                if len(self.optimal_tours) >= max_tours:
                    break
            if len(self.optimal_tours) >= max_tours:
                break

        return self.optimal_cost, self.optimal_tours

    def _backtrack_bu(self, dp, subset, last, remaining):
        """Recover all optimal paths from the bottom-up DP table."""
        if remaining <= 0:
            return []
        if len(subset) == 1:
            return [[last]]

        prev_subset = self._remove_city(subset, last)
        target = dp[(subset, last)]
        paths = []

        for prev in prev_subset:
            if abs(dp[(prev_subset, prev)] + self.dist[prev][last] - target) < _EPS:
                subpaths = self._backtrack_bu(dp, prev_subset, prev, remaining - len(paths))
                for subpath in subpaths:
                    paths.append(subpath + [last])
                    if len(paths) >= remaining:
                        return paths

        return paths

    # ------------------------------------------------------------------
    # Top-down DP
    # ------------------------------------------------------------------

    def _solve_top_down(self, max_tours=1000):
        """Top-down (recursive + memoization) Held-Karp algorithm with tuple subsets."""
        n = self.n
        dist = self.dist

        if n <= 1:
            self.optimal_cost = 0
            self.optimal_tours = [[0, 0]] if n == 1 else []
            return self.optimal_cost, self.optimal_tours

        if n == 2:
            cost = dist[0][1] + dist[1][0]
            self.optimal_cost = cost
            self.optimal_tours = [[0, 1, 0]]
            return self.optimal_cost, self.optimal_tours

        memo = {}
        choices = {}  # (current_city, remaining_subset) -> list of optimal next cities

        def dp(current_city: int, remaining: tuple[int, ...]):
            remaining = tuple(remaining)
            if not remaining:
                return dist[current_city][0]

            key = (current_city, remaining)
            if key in memo:
                return memo[key]

            best = float("inf")
            best_next_cities = []

            for next_city in remaining:
                next_remaining = self._remove_city(remaining, next_city)
                candidate = dist[current_city][next_city] + dp(next_city, next_remaining)
                if candidate < best - _EPS:
                    best = candidate
                    best_next_cities = [next_city]
                elif abs(candidate - best) < _EPS:
                    best_next_cities.append(next_city)

            memo[key] = best
            choices[key] = best_next_cities
            return best

        full_remaining = tuple(range(1, n))
        self.optimal_cost = dp(0, full_remaining)

        self.optimal_tours = []
        self._backtrack_td(choices, 0, full_remaining, [0], max_tours)

        return self.optimal_cost, self.optimal_tours

    def _backtrack_td(self, choices, current_city: int, remaining: tuple[int, ...], path, max_tours):
        """Recover all optimal tours from the top-down choices map."""
        if len(self.optimal_tours) >= max_tours:
            return

        remaining = tuple(sorted(remaining))
        if not remaining:
            self.optimal_tours.append(path + [0])
            return

        for next_city in choices.get((current_city, remaining), []):
            next_remaining = self._remove_city(remaining, next_city)
            self._backtrack_td(choices, next_city, next_remaining, path + [next_city], max_tours)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_results_summary(self, max_display=20):
        """Return a formatted summary of results."""
        if self.optimal_cost is None:
            return "No solution computed yet."

        lines = [
            f"Optimal cost: {self.optimal_cost}",
            f"Number of optimal tours found: {len(self.optimal_tours)}",
            "Optimal tour(s):",
        ]
        display = min(len(self.optimal_tours), max_display)
        for i in range(display):
            lines.append(f"  {format_tour(self.optimal_tours[i])}")
        if len(self.optimal_tours) > max_display:
            lines.append(f"  ... and {len(self.optimal_tours) - max_display} more")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Memory estimation
    # ------------------------------------------------------------------

    @staticmethod
    def dp_memory_estimation(n, method="bottom_up"):
        """Estimate the RAM needed for the Held-Karp DP tables."""
        if n <= 2:
            total = 0
        elif method == "bottom_up":
            # Number of valid DP states: (n-1) * 2^(n-2)
            num_states = (n - 1) * (2 ** (n - 2))
            # Rough estimate for dict-based DP entries
            per_state = 72 + 28 + 52
            total = num_states * per_state
        elif method == "top_down":
            # Number of DP states:
            #   current_city=0: 2^(n-1) subsets
            #   current_city=j (j>=1): 2^(n-2) subsets each
            num_states = (2 ** (n - 1)) + (n - 1) * (2 ** (n - 2))
            memo_per = 72 + 28 + 52
            choices_per = 72 + 64 + 52
            total = num_states * (memo_per + choices_per)
        else:
            raise ValueError(f"Unknown method: {method}")

        return {
            "bytes": total,
            "MB": round(total / (1024 ** 2), 2),
            "GB": round(total / (1024 ** 3), 4),
        }


if __name__ == "__main__":
    print("This module defines the TSPAgentDP class for solving TSP using DP.")
    print("Run Experiment.py to execute scaling experiments and see results.")
