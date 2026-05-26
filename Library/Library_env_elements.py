"""
Library_problem.py - TSP problem instance generation and tour helpers.

Contents
--------
Random-instance generators:
    stochasticity_distribution_sampler
    generate_random_duration_matrix
    generate_random_potential_uncertainty_matrix
    generate_dynamic_noise_matrix

Tour and subset utilities:
    format_tour
    tour_cost
    subsets_of_size
    print_duration_matrix
"""
import numpy as np
import random
import itertools


def stochasticity_distribution_sampler(lower_bound=0, upper_bound=1, distribution_type="uniform", seed=None):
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
    uncertainty_scale=1.0,
    uncertainty_symmetric=False,
    seed=None,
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
