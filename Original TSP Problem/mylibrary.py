"""
Q1_Group10_mylibrary.py - Utility functions for TSP Dynamic Programming solver.
"""

import random
import itertools


def generate_random_distance_matrix(n, min_dist=1, max_dist=100, symmetric=True, seed=None):
    """Generate a random distance matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    dist = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = random.randint(min_dist, max_dist)
            dist[i][j] = d
            if symmetric:
                dist[j][i] = d
            else:
                dist[j][i] = random.randint(min_dist, max_dist)
    return dist


def format_tour(tour):
    """Format a tour as '1→2→3→...→1' (1-indexed display)."""
    return "→".join(str(city + 1) for city in tour)


def tour_cost(dist, tour):
    """Calculate total cost of a tour."""
    return sum(dist[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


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


def print_distance_matrix(dist):
    """Pretty-print a distance matrix with row/column headers (1-indexed)."""
    n = len(dist)
    header = "     " + "".join(f"{j + 1:>6}" for j in range(n))
    print(header)
    print("     " + "-" * (6 * n))
    for i in range(n):
        row = f"{i + 1:>3} |" + "".join(f"{dist[i][j]:>6}" for j in range(n))
        print(row)
