import os
import sys

import numpy as np

# Ensure current working directory is on sys.path.
sys.path.insert(0, os.getcwd())

from TSP_solve_classic_DP import _format_route_equivalency_table

# Minimal DP row (only the keys that _format_route_equivalency_table reads)
dp_rows = [
    {
        "tour": [1, 2, 3],
        "deterministic_route": "DetRouteX",
        "uncertain_route": "UncRouteY",
        "deterministic_cost": "10.0",
        "uncertain_cost": "12.0",
        "extra_cost": "2.0",
        "deterministic_individual_route_costs": "N/A",
        "uncertain_individual_route_costs": "N/A",
    }
]

# Minimal model rows containing rep_* keys
model_rows = [
    {
        "row_label": "M·det",
        "tour": [1, 2, 3],
        "deterministic_route": "DetRouteX",
        "uncertain_route": "UncRouteY",
        "model_route": "ModelRouteZ",
        "deterministic_cost": "10.0",
        "uncertain_cost": "12.0",
        "model_cost": "9.5",
        "extra_cost": "0.5",
        "rep_1": "9.6",
        "rep_2": "9.4",
    }
]

lines = _format_route_equivalency_table(
    dp_rows,
    max_equivalency_table_rows=10,
    show_cost_chain=False,
    model_rows=model_rows,
    model_best_tour=None,
    expected_matrix=None,
)

print("\n".join(lines))

header_line = next((l for l in lines if "rep_1" in l), "")
print("\nHEADER_WITH_REP_COLS:", header_line)
if "rep_1" not in header_line or "rep_2" not in header_line:
    raise RuntimeError("rep_* columns were not emitted as expected by _format_route_equivalency_table")
