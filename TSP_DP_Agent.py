"""
TSP_DP_Agent.py - TSP solver using Dynamic Programming (Held-Karp algorithm).

Implements both bottom-up (Section 5.3, Ref: slides 16-17) and
top-down (Section 5.4, Ref: slides 19-21) approaches.
Finds ALL optimal tours (up to a configurable limit).
"""

from mylibrary import subsets_of_size, format_tour
from TSP_Base_Agent import TSP_Base_Agent

_EPS = 1e-9  # tolerance for floating-point cost comparison


class TSP_DP_Agent(TSP_Base_Agent):
    """Solves TSP exactly using the Held-Karp DP algorithm."""

    def __init__(self, env, scenario_choice):
        super().__init__(env)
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

        
    def solve(self, method="bottom_up", max_optimal_tours=1000):
        """Solve the TSP instance.

        Parameters
        ----------
        method : str
            "bottom_up" (Section 5.3, Ref: slides 16-17) or
            "top_down" (Section 5.4, Ref: slides 19-21).
        max_optimal_tours : int
            Maximum number of optimal tours to enumerate.

        Returns
        -------
        (optimal_cost, list_of_tours)
        """
        if method == "bottom_up":
            return self._solve_bottom_up(max_optimal_tours)
        elif method == "top_down":
            return self._solve_top_down(max_optimal_tours)
        else:
            raise ValueError(f"Unknown method: {method}")

    # ------------------------------------------------------------------
    # Bottom-up DP  (Section 5.3, Ref: slides 16-17)
    # ------------------------------------------------------------------

    def _solve_bottom_up(self, max_optimal_tours=1000):
        """
        Bottom-up (iterative) Held-Karp algorithm.

        Reference: Section 5.3, slides 16-17.

        State  : (S, l)  where  S ⊆ {1,…,n-1},  l ∈ S
        Meaning: minimum-cost path from city 0 visiting every city in S,
                 ending at city l.

        Base case   : C({l}, l) = dist[0][l]
        Recurrence  : C(S, l)  = min_{m ∈ S\\{l}} { C(S\\{l}, m) + dist[m][l] }
        Final answer: min_{l}  { C({1,…,n-1}, l) + dist[l][0] }
        """
        n = self.n
        dist = self.duration_matrix
        INF = float("inf")

        # Handle trivial cases
        if n <= 1:
            self.optimal_cost = 0
            self.optimal_tours = [[0, 0]] if n == 1 else []
            return self.optimal_cost, self.optimal_tours
        if n == 2:
            cost = dist[0][1] + dist[1][0]
            self.optimal_cost = cost
            self.optimal_tours = [[0, 1, 0]]
            return self.optimal_cost, self.optimal_tours

        n_subset_count = 2**n
        dp = [[INF] * n for _ in range(n_subset_count)]

        # Base cases: singleton subsets (Ref: slide 16)
        for l in range(1, n):
            dp[2**l][l] = dist[0][l]

        # Fill DP table for subsets of increasing size (Ref: slide 17 example)
        for size in range(2, n):
            for S in subsets_of_size(n, size):
                for l in range(1, n):
                    if not (S // 2**l) % 2:
                        continue
                    S_no_l = S - 2**l
                    best = INF
                    for m in range(1, n):
                        if not (S_no_l // 2**m) % 2:
                            continue
                        val = dp[S_no_l][m] + dist[m][l]
                        if val < best:
                            best = val
                    dp[S][l] = best

        # Close the tour by returning to city 0 (Ref: slide 16 final step)
        full = 2**n - 2  # cities 1..n-1 all included
        best_cost = INF
        for l in range(1, n):
            val = dp[full][l] + dist[l][0]
            if val < best_cost:
                best_cost = val

        self.optimal_cost = best_cost

        # Find all last cities that achieve the optimum
        last_cities = [
            l for l in range(1, n)
            if abs(dp[full][l] + dist[l][0] - best_cost) < _EPS
        ]

        # Reconstruct all optimal tours via backtracking
        self.optimal_tours = []
        for last in last_cities:
            for path in self._backtrack_bu(
                dp, full, last, max_optimal_tours - len(self.optimal_tours)
            ):
                self.optimal_tours.append([0] + path + [0])
                if len(self.optimal_tours) >= max_optimal_tours:
                    break
            if len(self.optimal_tours) >= max_optimal_tours:
                break

        return self.optimal_cost, self.optimal_tours

    def _backtrack_bu(self, dp, S, l, remaining):
        """Backtrack through the bottom-up DP table to recover optimal paths."""
        if remaining <= 0:
            return []
        if S == 2**l:
            return [[l]]

        S_no_l = S - 2**l
        target = dp[S][l]
        paths = []
        for m in range(1, self.n):
            if not (S_no_l // 2**m) % 2:
                continue
            if abs(dp[S_no_l][m] + self.duration_matrix[m][l] - target) < _EPS:
                for sub in self._backtrack_bu(dp, S_no_l, m, remaining - len(paths)):
                    paths.append(sub + [l])
                    if len(paths) >= remaining:
                        return paths
        return paths

    # ------------------------------------------------------------------
    # Top-down DP  (Section 5.4, Ref: slides 19-21)
    # ------------------------------------------------------------------

    def _solve_top_down(self, max_optimal_tours=1000):
        """
        Top-down (recursive + memoization) Held-Karp algorithm.

        Reference: Section 5.4, slides 19-21.

        State  : (i, S)  where i = current city,
                 S ⊆ {1,…,n-1}\\{i} = cities still to visit
        Meaning: minimum cost to start from city i, visit all cities in S,
                 then return to city 0.

        Base case   : C(i, ∅) = dist[i][0]
        Recurrence  : C(i, S)  = min_{j ∈ S} { dist[i][j] + C(j, S\\{j}) }
        Final answer: C(0, {1,…,n-1})
        """
        n = self.n
        dist = self.duration_matrix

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
        choices = {}  # (i, S) -> list of optimal next cities

        def dp(i, S):
            if S == 0:
                return dist[i][0]
            key = (i, S)
            if key in memo:
                return memo[key]

            best = float("inf")
            best_js = []
            for j in range(1, n):
                if not (S // 2**j) % 2:
                    continue
                val = dist[i][j] + dp(j, S - 2**j)
                if val < best - _EPS:
                    best = val
                    best_js = [j]
                elif abs(val - best) < _EPS:
                    best_js.append(j)

            memo[key] = best
            choices[key] = best_js
            return best

        full = 2**n - 2
        self.optimal_cost = dp(0, full)

        # Reconstruct all optimal tours (same recurrence structure as slides 20-21)
        self.optimal_tours = []
        self._backtrack_td(choices, 0, full, [0], max_optimal_tours)

        return self.optimal_cost, self.optimal_tours

    def _backtrack_td(self, choices, i, S, path, max_optimal_tours):
        """Backtrack through the top-down choices to recover optimal tours."""
        if len(self.optimal_tours) >= max_optimal_tours:
            return
        if S == 0:
            self.optimal_tours.append(path + [0])
            return
        for j in choices.get((i, S), []):
            self._backtrack_td(choices, j, S - 2**j, path + [j], max_optimal_tours)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_results_summary(self, max_equivalency_table_rows=20):
        """Return a formatted summary of results."""
        if self.optimal_cost is None:
            return "No solution computed yet."
        lines = [
            f"Optimal cost: {self.optimal_cost}",
            f"Number of optimal tours found: {len(self.optimal_tours)}",
            "Optimal tour(s):"
        ]
        display = min(len(self.optimal_tours), max_equivalency_table_rows)
        for i in range(display):
            lines.append(f"  {format_tour(self.optimal_tours[i])}")
        if len(self.optimal_tours) > max_equivalency_table_rows:
            lines.append(
                f"  ... and {len(self.optimal_tours) - max_equivalency_table_rows} more"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Memory estimation
    # ------------------------------------------------------------------

    @staticmethod
    def dp_memory_estimation(n, method="bottom_up"):
        """Estimate the RAM needed for the Held-Karp DP tables.

        Parameters
        ----------
        n : int
            Number of cities.
        method : str
            ``"bottom_up"`` or ``"top_down"``.

        Returns
        -------
        dict
            ``{"bytes": int, "MB": float, "GB": float}``
        """
        if n <= 2:
            total = 0
        elif method == "bottom_up":
            n_subset_count = 2**n
            # Outer list: 56-byte header + 8 bytes per pointer
            outer_list = 56 + n_subset_count * 8
            # Each inner list: 56-byte header + n * 8-byte pointers
            inner_lists = n_subset_count * (56 + n * 8)
            # Unique float objects stored in valid (S, l) cells:
            #   sum_{k=1}^{n-1} k * C(n-1, k) = (n-1) * 2^{n-2}
            num_floats = (n - 1) * 2**(n - 2)
            float_objects = num_floats * 28  # CPython float is 28 bytes
            total = outer_list + inner_lists + float_objects
        elif method == "top_down":
            # Number of DP states:
            #   i=0: 2^{n-1} subsets; i=j (j>=1): 2^{n-2} subsets each
            #   total = 2^{n-1} + (n-1)*2^{n-2} = (n+1)*2^{n-2}
            num_states = (n + 1) * 2**(n - 2)
            # memo dict – key: (int,int) tuple ~72 B, value: float 28 B,
            #              dict-entry overhead ~52 B
            memo_per = 72 + 28 + 52
            # choices dict – key: same tuple, value: small list ~64 B,
            #                dict-entry overhead ~52 B
            choices_per = 72 + 64 + 52
            total = num_states * (memo_per + choices_per)
        else:
            raise ValueError(f"Unknown method: {method}")

        return {
            "bytes": total,
            "MB": round(total / (1024**2), 2),
            "GB": round(total / (1024**3), 4),
        }

    @staticmethod
    def get_free_os_memory_bytes() -> int:
        """Best-effort free available RAM in bytes.

        Prefer psutil.virtual_memory().available when available.
        Fallback to Windows GlobalMemoryStatusEx via ctypes.
        """
        try:
            import psutil  # type: ignore

            return int(psutil.virtual_memory().available)
        except Exception:
            pass

        # Windows fallback
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullAvailPhys)
        except Exception:
            # Unknown free memory
            return 0

    @staticmethod
    def should_skip_dp_due_to_memory(n: int, method: str, total_dp_runs: int) -> tuple[bool, int, int]:
        """Return (skip, needed_bytes, free_bytes)."""
        free_bytes = TSP_DP_Agent.get_free_os_memory_bytes()
        per_run = TSP_DP_Agent.dp_memory_estimation(n, method=method).get("bytes", 0)
        needed_bytes = int(per_run) * int(max(1, total_dp_runs))
        skip = free_bytes > 0 and needed_bytes > free_bytes
        return skip, needed_bytes, free_bytes

    @staticmethod
    def maybe_warn_and_should_skip(n: int, method: str, total_dp_runs: int) -> bool:
        """|!!!Immutable!!!| If insufficient memory, print the requested warning and return True."""
        skip, needed_bytes, free_bytes = TSP_DP_Agent.should_skip_dp_due_to_memory(
            n=n, method=method, total_dp_runs=total_dp_runs
        )
        needed_GB=needed_bytes/(1024.0**3)
        free_GB=free_bytes/(1024.0**3)
        if skip:
            print(
                f"!!!Memory not enough to run the DP solution!!! Needed memory: {needed_GB:.2f}GB <-> Free OS memory: {free_GB:.2f}GB."
            )
        return skip


if __name__ == "__main__":
    print("This module defines the TSP_DP_Agent class for solving TSP using DP.")
    print("Run Experiment.py to execute scaling experiments and see results.")
