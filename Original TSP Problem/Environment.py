"""
Q1_Group10_Environment.py - TSP problem instance (distance matrix and validation).
"""

from Q1_Group10_mylibrary import generate_random_distance_matrix, tour_cost


class TSPEnvironment:
    """Represents a TSP problem instance defined by a distance matrix."""

    def __init__(self, dist_matrix):
        self.dist = [row[:] for row in dist_matrix]  # deep copy
        self.n = len(dist_matrix)

    @classmethod
    def from_matrix(cls, matrix):
        """Create a TSP environment from an explicit distance matrix."""
        return cls(matrix)

    @classmethod
    def random_instance(cls, n, min_dist=1, max_dist=100, symmetric=True, seed=None):
        """Create a random TSP instance."""
        matrix = generate_random_distance_matrix(n, min_dist, max_dist, symmetric, seed)
        return cls(matrix)

    def get_distance(self, i, j):
        return self.dist[i][j]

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
        return tour_cost(self.dist, tour)

    def __str__(self):
        lines = [f"TSP Instance with {self.n} cities", "Distance matrix:"]
        header = "     " + "".join(f"{j + 1:>6}" for j in range(self.n))
        lines.append(header)
        lines.append("     " + "-" * (6 * self.n))
        for i in range(self.n):
            row = f"{i + 1:>3} |" + "".join(f"{self.dist[i][j]:>6}" for j in range(self.n))
            lines.append(row)
        return "\n".join(lines)
