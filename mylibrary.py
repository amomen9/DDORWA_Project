"""
mylibrary.py - Utility functions for TSP Dynamic Programming solver.
"""

import random
import itertools


def generate_random_duration_matrix(n, min_durn=1, max_durn=100, symmetric=True, seed=None):
    """Generate a random duration matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    durn = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = random.randint(min_durn, max_durn)
            durn[i][j] = d
            if symmetric:
                durn[j][i] = d
            else:
                durn[j][i] = random.randint(min_durn, max_durn)
    return durn


def generate_random_uncertainty_matrix(n, min_uncertainty=0, max_uncertainty=10, symmetric=False, seed=None):
    """Generate a random uncertainty matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    unc = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            u = random.randint(min_uncertainty, max_uncertainty)
            unc[i][j] = u
            if symmetric:
                unc[j][i] = u
            else:
                unc[j][i] = random.randint(min_uncertainty, max_uncertainty)
    return unc



def format_tour(tour):
    """Format a tour as '1→2→3→...→1' (1-indexed display)."""
    return "→".join(str(city + 1) for city in tour)


def tour_cost(durn, tour):
    """Calculate total cost of a tour."""
    return sum(durn[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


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


def print_duration_matrix(durn):
    """Pretty-print a duration matrix with row/column headers (1-indexed)."""
    n = len(durn)
    header = "     " + "".join(f"{j + 1:>6}" for j in range(n))
    print(header)
    print("     " + "-" * (6 * n))
    for i in range(n):
        row = f"{i + 1:>3} |" + "".join(f"{durn[i][j]:>6}" for j in range(n))
        print(row)
