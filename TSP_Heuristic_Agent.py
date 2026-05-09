"""
TSP_Heuristic_Agent.py - Lightweight score-based heuristic agent for stochastic TSP.

The agent does not train.  At each state it scores every feasible next-city
selection and chooses the feasible action with the highest score.

Action convention matches the existing TSP environment:
    action 0 -> city 1, action 1 -> city 2, ..., action n-2 -> city n-1
City 0 is the depot.
"""

from __future__ import annotations

import numpy as np


class TSP_Heuristic_Agent:
    """Simple traffic-aware greedy/lookahead heuristic for TSP.

    The driver is assumed to know:
      1. the base duration matrix; and
      2. which roads may currently have traffic, represented by either
         env.uncertainty_inclusion_matrix or an explicit traffic matrix.

    The exact realized delay is not known to the agent.  Therefore the score
    uses a risk penalty rather than the realized travel time.
    """

    def __init__(
        self,
        env,
        *,
        traffic_matrix=None,
        uncertainty_matrix=None,
        risk_weight: float = 0.5,
        lookahead_weight: float = 0.25,
        return_weight: float = 0.10,
        traffic_penalty_if_binary: float = 5.0,
        tie_break: str = "lowest_city",
        local_traffic_only: bool = True,
    ):
        self.env = env
        self.base_matrix = np.asarray(env.duration_matrix, dtype=float)
        self.n = self.base_matrix.shape[0]

        if traffic_matrix is not None:
            self.traffic_matrix = np.asarray(traffic_matrix, dtype=float)
        elif getattr(env, "uncertainty_inclusion_matrix", None) is not None:
            self.traffic_matrix = np.asarray(env.uncertainty_inclusion_matrix, dtype=float)
        elif getattr(env, "potential_uncertainty_matrix", None) is not None:
            self.traffic_matrix = (np.asarray(env.potential_uncertainty_matrix, dtype=float) > 0).astype(float)
        else:
            self.traffic_matrix = np.zeros_like(self.base_matrix, dtype=float)

        if uncertainty_matrix is not None:
            self.uncertainty_matrix = np.asarray(uncertainty_matrix, dtype=float)
        elif getattr(env, "potential_uncertainty_matrix", None) is not None:
            self.uncertainty_matrix = np.asarray(env.potential_uncertainty_matrix, dtype=float)
        else:
            # Fallback for a purely binary traffic matrix: approximate possible
            # delay by a fixed value on traffic edges.
            self.uncertainty_matrix = self.traffic_matrix * float(traffic_penalty_if_binary)

        self.risk_weight = float(risk_weight)
        self.lookahead_weight = float(lookahead_weight)
        self.return_weight = float(return_weight)
        self.tie_break = tie_break
        self.local_traffic_only = bool(local_traffic_only)

    def feasible_actions(self):
        """Return feasible city-selection actions from the current env state."""
        visited = set(getattr(self.env, "current_visited_cities", {0}))
        current = int(getattr(self.env, "current_location", 0))
        return [city - 1 for city in range(1, self.n) if city not in visited and city != current]

    def _edge_risk_cost(self, i: int, j: int) -> float:
        """Expected/risk-adjusted traffic cost used for scoring, not actual reward."""
        has_traffic = float(self.traffic_matrix[i, j])
        possible_delay = float(self.uncertainty_matrix[i, j])
        return self.risk_weight * has_traffic * possible_delay

    def score_action(self, action: int) -> float:
        """Score one action. Larger is better."""
        current = int(getattr(self.env, "current_location", 0))
        next_city = int(action) + 1
        visited = set(getattr(self.env, "current_visited_cities", {0}))

        if next_city <= 0 or next_city >= self.n or next_city in visited:
            return -np.inf

        remaining_after = [city for city in range(1, self.n) if city not in visited and city != next_city]

        immediate = float(self.base_matrix[current, next_city])
        risk = self._edge_risk_cost(current, next_city)

        # Cheap one-step lookahead: prefer next cities that leave a cheap onward edge.
        if remaining_after:
            onward = float(np.min(self.base_matrix[next_city, remaining_after]))
        else:
            onward = 0.0

        # Weak depot-return term prevents the agent from ending far away from depot.
        return_to_depot = float(self.base_matrix[next_city, 0])

        estimated_cost = (
            immediate
            + risk
            + self.lookahead_weight * onward
            + self.return_weight * return_to_depot
        )
        return -estimated_cost

    def score_feasible_actions(self):
        actions = self.feasible_actions()
        return {action: self.score_action(action) for action in actions}

    def select_action(self, state=None):
        """Return (action, info), matching the style used by existing agents."""
        scores = self.score_feasible_actions()
        if not scores:
            # No unvisited city remains. The environment will already be terminal
            # after the last city is selected, so this is only a safety fallback.
            return 0, {"scores": scores}

        max_score = max(scores.values())
        best_actions = [a for a, s in scores.items() if np.isclose(s, max_score)]

        if self.tie_break == "random":
            action = int(np.random.choice(best_actions))
        else:
            action = int(min(best_actions))

        return action, {"scores": scores, "selected_score": scores[action]}
