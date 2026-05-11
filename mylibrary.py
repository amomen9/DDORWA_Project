"""
mylibrary.py - Utility functions for TSP Dynamic Programming solver.
"""
import numpy as np
import random
import itertools


def stochasticity_distribution_sampler(lower_bound=0, upper_bound = 1, distribution_type="uniform", seed=None):
    """Sample a value based on the given stochasticity distribution."""
    
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    if distribution_type == "uniform":
        return random.uniform(lower_bound, upper_bound)
    elif distribution_type == "normal":
        mean = (lower_bound + upper_bound) / 2
        stddev = (upper_bound - lower_bound) / 4  # 95% of values within bounds
        sample = random.gauss(mean, stddev)
        return max(lower_bound, min(sample, upper_bound))  # Clamp to bounds
    else:
        raise ValueError(f"Unsupported distribution type: {distribution_type}")
    


def generate_random_duration_matrix(n, min_durn=1, max_durn=100, symmetric=True, seed=None):
    """Generate a random duration matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    duration_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = int(
                stochasticity_distribution_sampler(
                    lower_bound=min_durn,
                    upper_bound=max_durn + 1,
                    distribution_type="uniform",
                )
            )
            duration_matrix[i][j] = d
            if symmetric:
                duration_matrix[j][i] = d
            else:
                duration_matrix[j][i] = int(
                    stochasticity_distribution_sampler(
                        lower_bound=min_durn,
                        upper_bound=max_durn + 1,
                        distribution_type="uniform",
                    )
                )
    return duration_matrix


def generate_random_potential_uncertainty_matrix(
    duration_matrix,
    min_uncertainty=0.0,
    max_uncertainty=10.0,
    uncertainty_scale = 1.0,
    uncertainty_symmetric=False,
    seed=None
    ):
    """Generate a random uncertainty matrix for n cities."""
    n = len(duration_matrix)
    min_element = np.min(duration_matrix)
    max_element = np.max(duration_matrix)
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    unc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = stochasticity_distribution_sampler(
                lower_bound=min_element,
                upper_bound=max_element,
                distribution_type="uniform",
            ) * uncertainty_scale
            u = round(u, 2)  # Round to 2 decimal places for cleaner output
            if u < min_uncertainty:
                u = min_uncertainty
            elif u > max_uncertainty:
                u = max_uncertainty
            unc_matrix[i][j] = u
            if uncertainty_symmetric:
                unc_matrix[j][i] = u
            else:
                u = stochasticity_distribution_sampler(
                    lower_bound=min_element,
                    upper_bound=max_element,
                    distribution_type="uniform",
                ) * uncertainty_scale
                u = round(u, 2)  # Round to 2 decimal places for cleaner output
                if u < min_uncertainty:
                    u = min_uncertainty
                elif u > max_uncertainty:
                    u = max_uncertainty
                unc_matrix[j][i] = u
                
    return unc_matrix


def generate_dynamic_noise_matrix(
    potential_uncertainty_matrix,
    min_uncertainty=0.0,
    max_uncertainty=10.0,
    uncertainty_symmetric=False,
    seed=None,
):
    """Generate a random noise matrix for n cities.

    Noise for element (i,j) is sampled uniformly from [0, potential_uncertainty_matrix[i][j]]
    and then clamped to [min_uncertainty, max_uncertainty].
    """
    n = len(potential_uncertainty_matrix)
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()

    unc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = stochasticity_distribution_sampler(
                lower_bound=0,
                upper_bound=potential_uncertainty_matrix[i][j],
                distribution_type="uniform",
            )
            u = round(u, 2)  # Round to 2 decimal places for cleaner output
            if u < min_uncertainty:
                u = min_uncertainty
            elif u > max_uncertainty:
                u = max_uncertainty
            unc_matrix[i][j] = u

            if uncertainty_symmetric:
                unc_matrix[j][i] = u
            else:
                u = stochasticity_distribution_sampler(
                    lower_bound=0,
                    upper_bound=potential_uncertainty_matrix[j][i],
                    distribution_type="uniform",
                )
                u = round(u, 2)  # Round to 2 decimal places for cleaner output
                if u < min_uncertainty:
                    u = min_uncertainty
                elif u > max_uncertainty:
                    u = max_uncertainty
                unc_matrix[j][i] = u

    return unc_matrix



def format_tour(tour):
    """Format a tour as '1→2→3→...→1' (1-indexed display)."""
    return "→".join(str(city + 1) for city in tour)


def tour_cost(duration_matrix, tour):
    """Calculate total cost of a tour."""
    return sum(duration_matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


def subsets_of_size(n, size):
    """Generate all subset codes for subsets of {1,...,n-1} with given number of elements.

    Each subset is encoded as an integer where 2**j is added for each city j in the subset.
    City 0 is never included (it is the depot).
    """
    for combo in itertools.combinations(range(1, n), size):
        subset_cities_code = 0
        for c in combo:
            subset_cities_code += 2**c
        yield subset_cities_code


def print_duration_matrix(duration_matrix):
    """Pretty-print a duration matrix with row/column headers (1-indexed)."""
    n = len(duration_matrix)
    header = "     " + "".join(f"{j + 1:>6}" for j in range(n))
    print(header)
    print("     " + "-" * (6 * n))
    for i in range(n):
        row = f"{i + 1:>3} |" + "".join(f"{duration_matrix[i][j]:>6}" for j in range(n))
        print(row)



# ------------------------------------------------------------------
# DP memory estimation helpers (moved from TSP_DP_Agent.py)
# ------------------------------------------------------------------

@staticmethod
def dp_memory_estimation(n, method="bottom_up"):
    """Estimate the RAM needed for the Held-Karp DP tables.

    Parameters
    ----------
    n : int
        Number of cities.
    method : str
        '"bottom_up"' or '"top_down"'.

    Returns
    -------
    dict
        '{"bytes": int, "MB": float, "GB": float}'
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
def should_skip_dp_due_to_memory(n: int, total_dp_runs: int, method: str = "bottom_up") -> tuple[bool, int, int]:
    """Return (skip, needed_bytes, free_bytes)."""
    free_bytes = get_free_os_memory_bytes()
    per_run = dp_memory_estimation(n, method=method).get("bytes", 0)
    needed_bytes = int(per_run) * int(max(1, total_dp_runs))
    skip = free_bytes > 0 and needed_bytes > free_bytes
    return skip, needed_bytes, free_bytes
