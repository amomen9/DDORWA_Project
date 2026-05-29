"""
TSP_DP_Agent.py - TSP solver using Dynamic Programming (Held-Karp algorithm).

Implements both bottom-up (Section 5.3, Ref: slides 16-17) and
top-down (Section 5.4, Ref: slides 19-21) approaches.
Finds ALL optimal tours (up to a configurable limit).
"""

from Library.Library_env_elements import subsets_of_size, format_tour
from TSP_Base_Agent import TSP_Base_Agent

_EPS = 1e-9  # tolerance for floating-point cost comparison


class TSP_DP_Agent(TSP_Base_Agent):
    """Solves TSP exactly using the Held-Karp DP algorithm."""

    def __init__(self, env, scenario_choice="expected"):
        super().__init__(env)
        # Held-Karp starts and ends at the environment's active depot, which
        # may be any city (it is randomised per instance and cycles on reset).
        self.depot = int(getattr(env, "current_depot_city", 0))
        # The classic DP solver receives the *known* expected stochastic
        # matrix D + U * I * 0.5 (provided by the Environment), not the
        # random per-instance sample used by the training agents.

        if scenario_choice != "deterministic" and scenario_choice != "expected"  and scenario_choice != "noise":
            raise ValueError(f"Invalid scenario_choice: {scenario_choice}. Expected 'expected' or 'noise' or 'deterministic'.")
        
        if scenario_choice == "deterministic":
            self.duration_matrix = getattr(env, "duration_matrix", None)
            if self.duration_matrix is None:
                raise ValueError(
                    "Environment must expose duration_matrix for the deterministic DP solver."
                )
        elif scenario_choice == "expected":
            self.duration_matrix = getattr(env, "expected_stochastic_duration_matrix", None)
            if self.duration_matrix is None:    
                raise ValueError(
                    "Environment must expose expected_stochastic_duration_matrix for the expected DP solver."
                )
        elif scenario_choice == "noise":
            self.duration_matrix = getattr(env, "stochastic_duration_matrix", None)
            if self.duration_matrix is None:
                raise ValueError(
                    "Environment must expose stochastic_duration_matrix for the noise DP solver."
                )
    
    def solve(self, method="bottom_up", max_optimal_tours=1000, objective="min"):
        """Solve the TSP instance.

        Parameters
        ----------
        method : str
            "bottom_up" (Section 5.3, Ref: slides 16-17) or
            "top_down" (Section 5.4, Ref: slides 19-21).
        max_optimal_tours : int
            Maximum number of optimal tours to enumerate.
        objective : str
            "min" to minimize tour cost, "max" to maximize tour cost.

        Returns
        -------
        (optimal_cost, list_of_tours)
        """
        if objective not in {"min", "max"}:
            raise ValueError(f"Unknown objective: {objective}. Expected 'min' or 'max'.")
        maximize = objective == "max"
        if method == "bottom_up":
            return self._solve_bottom_up(max_optimal_tours, maximize=maximize)
        elif method == "top_down":
            return self._solve_top_down(max_optimal_tours, maximize=maximize)
        else:
            raise ValueError(f"Unknown method: {method}")

    # ------------------------------------------------------------------
    # Bottom-up DP  (Section 5.3, Ref: slides 16-17)
    # ------------------------------------------------------------------

    def _solve_bottom_up(self, max_optimal_tours=1000, maximize=False):
        """
        Bottom-up (iterative) Held-Karp algorithm.

        Reference: Section 5.3, slides 16-17.

        State  : (S, l)  where  S ⊆ (cities \\ {depot}),  l ∈ S
        Meaning: minimum-cost path from the depot visiting every city in S,
                 ending at city l. When ``maximize`` is True, the same state
                 stores the maximum-cost path instead.

        Base case   : C({l}, l) = dist[depot][l]
        Recurrence  : C(S, l)  = min_{m ∈ S\\{l}} { C(S\\{l}, m) + dist[m][l] }
        Final answer: min_{l}  { C(cities\\{depot}, l) + dist[l][depot] }
        """
        n = self.n
        dist = self.duration_matrix
        depot = self.depot
        INF = float("-inf") if maximize else float("inf")

        # Handle trivial cases
        if n <= 1:
            self.optimal_cost = 0
            self.optimal_tours = [[depot, depot]] if n == 1 else []
            return self.optimal_cost, self.optimal_tours
        if n == 2:
            other = next(c for c in range(n) if c != depot)
            cost = dist[depot][other] + dist[other][depot]
            self.optimal_cost = cost
            self.optimal_tours = [[depot, other, depot]]
            return self.optimal_cost, self.optimal_tours

        n_subset_count = 2**n
        dp = [[INF] * n for _ in range(n_subset_count)]

        # Base cases: singleton subsets (Ref: slide 16)
        for l in range(n):
            if l == depot:
                continue
            dp[2**l][l] = dist[depot][l]

        # Fill DP table for subsets of increasing size (Ref: slide 17 example)
        for size in range(2, n):
            for S in subsets_of_size(n, size, depot=depot):
                for l in range(n):
                    if l == depot or not (S // 2**l) % 2:
                        continue
                    S_no_l = S - 2**l
                    best = INF
                    for m in range(n):
                        if m == depot or not (S_no_l // 2**m) % 2:
                            continue
                        val = dp[S_no_l][m] + dist[m][l]
                        if (val > best) if maximize else (val < best):
                            best = val
                    dp[S][l] = best

        # Close the tour by returning to the depot (Ref: slide 16 final step)
        full = (2**n - 1) - 2**depot  # all non-depot cities included
        best_cost = INF
        for l in range(n):
            if l == depot:
                continue
            val = dp[full][l] + dist[l][depot]
            if (val > best_cost) if maximize else (val < best_cost):
                best_cost = val

        self.optimal_cost = best_cost

        # Find all last cities that achieve the optimum
        last_cities = [
            l for l in range(n)
            if l != depot and abs(dp[full][l] + dist[l][depot] - best_cost) < _EPS
        ]

        # Reconstruct all optimal tours via backtracking
        self.optimal_tours = []
        for last in last_cities:
            for path in self._backtrack_bu(
                dp,
                full,
                last,
                max_optimal_tours - len(self.optimal_tours),
                maximize=maximize,
            ):
                self.optimal_tours.append([depot] + path + [depot])
                if len(self.optimal_tours) >= max_optimal_tours:
                    break
            if len(self.optimal_tours) >= max_optimal_tours:
                break

        return self.optimal_cost, self.optimal_tours

    def _backtrack_bu(self, dp, S, l, remaining, maximize=False):
        """Backtrack through the bottom-up DP table to recover optimal paths."""
        if remaining <= 0:
            return []
        if S == 2**l:
            return [[l]]

        S_no_l = S - 2**l
        target = dp[S][l]
        paths = []
        for m in range(self.n):
            if m == self.depot or not (S_no_l // 2**m) % 2:
                continue
            candidate = dp[S_no_l][m] + self.duration_matrix[m][l]
            if abs(candidate - target) < _EPS:
                for sub in self._backtrack_bu(dp, S_no_l, m, remaining - len(paths), maximize=maximize):
                    paths.append(sub + [l])
                    if len(paths) >= remaining:
                        return paths
        return paths

    # ------------------------------------------------------------------
    # Top-down DP  (Section 5.4, Ref: slides 19-21)
    # ------------------------------------------------------------------

    def _solve_top_down(self, max_optimal_tours=1000, maximize=False):
        """
        Top-down (recursive + memoization) Held-Karp algorithm.

        Reference: Section 5.4, slides 19-21.

        State  : (i, S)  where i = current city,
                 S ⊆ (cities \\ {depot}) \\ {i} = cities still to visit
        Meaning: minimum cost to start from city i, visit all cities in S,
                 then return to the depot. When ``maximize`` is True, the same
                 state stores the maximum-cost path instead.

        Base case   : C(i, ∅) = dist[i][depot]
        Recurrence  : C(i, S)  = min_{j ∈ S} { dist[i][j] + C(j, S\\{j}) }
        Final answer: C(depot, cities\\{depot})
        """
        n = self.n
        dist = self.duration_matrix
        depot = self.depot

        if n <= 1:
            self.optimal_cost = 0
            self.optimal_tours = [[depot, depot]] if n == 1 else []
            return self.optimal_cost, self.optimal_tours
        if n == 2:
            other = next(c for c in range(n) if c != depot)
            cost = dist[depot][other] + dist[other][depot]
            self.optimal_cost = cost
            self.optimal_tours = [[depot, other, depot]]
            return self.optimal_cost, self.optimal_tours

        memo = {}
        choices = {}  # (i, S) -> list of optimal next cities

        def dp(i, S):
            if S == 0:
                return dist[i][depot]
            key = (i, S)
            if key in memo:
                return memo[key]

            best = float("-inf") if maximize else float("inf")
            best_js = []
            for j in range(n):
                if j == depot or not (S // 2**j) % 2:
                    continue
                val = dist[i][j] + dp(j, S - 2**j)
                if (val > best + _EPS) if maximize else (val < best - _EPS):
                    best = val
                    best_js = [j]
                elif abs(val - best) < _EPS:
                    best_js.append(j)

            memo[key] = best
            choices[key] = best_js
            return best

        full = (2**n - 1) - 2**depot
        self.optimal_cost = dp(depot, full)

        # Reconstruct all optimal tours (same recurrence structure as slides 20-21)
        self.optimal_tours = []
        self._backtrack_td(choices, depot, full, [depot], max_optimal_tours)

        return self.optimal_cost, self.optimal_tours

    def _backtrack_td(self, choices, i, S, path, max_optimal_tours):
        """Backtrack through the top-down choices to recover optimal tours."""
        if len(self.optimal_tours) >= max_optimal_tours:
            return
        if S == 0:
            self.optimal_tours.append(path + [self.depot])
            return
        for j in choices.get((i, S), []):
            self._backtrack_td(choices, j, S - 2**j, path + [j], max_optimal_tours)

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
            "Optimal tour(s):"
        ]
        display = min(len(self.optimal_tours), max_display)
        for i in range(display):
            lines.append(f"  {format_tour(self.optimal_tours[i])}")
        if len(self.optimal_tours) > max_display:
            lines.append(f"  ... and {len(self.optimal_tours) - max_display} more")
        return "\n".join(lines)



if __name__ == "__main__":
    print("This module defines the TSP_DP_Agent class for solving TSP using DP.")
    print("Run Experiment.py to execute scaling experiments and see results.")
