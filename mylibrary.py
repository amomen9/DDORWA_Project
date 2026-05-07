"""
mylibrary.py - Utility functions for TSP Dynamic Programming solver.
"""
import numpy as np
import random
import itertools


def generate_random_duration_matrix(n, min_durn=1, max_durn=100, symmetric=True, seed=None):
    """Generate a random duration matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    duration_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = random.randint(min_durn, max_durn)
            duration_matrix[i][j] = d
            if symmetric:
                duration_matrix[j][i] = d
            else:
                duration_matrix[j][i] = random.randint(min_durn, max_durn)
    return duration_matrix


def generate_random_potential_uncertainty_matrix(duration_matrix, min_uncertainty=0.0, max_uncertainty=10.0, uncertainty_scale = 1.0, uncertainty_symmetric=False, seed=None):
    """Generate a random uncertainty matrix for n cities."""
    n = len(duration_matrix)
    if seed is not None:
        random.seed(seed)
    unc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = random.uniform(min_uncertainty, max_uncertainty) * uncertainty_scale
            unc_matrix[i][j] = u
            if uncertainty_symmetric:
                unc_matrix[j][i] = u
            else:
                unc_matrix[j][i] = random.uniform(min_uncertainty, max_uncertainty) * uncertainty_scale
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
