"""Instance registry and environment construction helpers.

Instances are selected by numeric id. Each instance has:
  1. distance_matrix: base deterministic travel times;
  2. max_delay_matrix: maximum possible delay on every directed edge;
  3. uncertain_routes: selected 1-indexed directed edges where delay is active.

Design rule: max_delay_matrix is NOT pre-masked.  To test another traffic
condition on the same map, change only uncertain_routes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
import json
import numpy as np


@dataclass
class TSPInstance:
    id: str
    name: str
    distance_matrix: np.ndarray
    max_delay_matrix: np.ndarray | None = None
    uncertain_routes: list[tuple[int, int]] | None = None  # 1-indexed directed edges
    delay_mask: np.ndarray | None = None                   # compatibility for external JSON
    delay_distribution: str = "uniform"
    aliases: tuple[str, ...] = ()

    @property
    def n(self) -> int:
        return int(self.distance_matrix.shape[0])

    def env_kwargs(self, delay_distribution: str | None = None) -> dict[str, Any]:
        return {
            "distance_matrix": self.distance_matrix,
            "max_delay_matrix": self.max_delay_matrix,
            "uncertain_routes": self.uncertain_routes,
            "delay_mask": self.delay_mask,
            "delay_distribution": delay_distribution or self.delay_distribution,
        }


def all_directed_routes(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]


def directed_routes_between(nodes_1indexed: list[int]) -> list[tuple[int, int]]:
    return [(i, j) for i in nodes_1indexed for j in nodes_1indexed if i != j]


def builtin_instances() -> list[TSPInstance]:
    # 1. Original 4-node assignment example.
    d4 = np.asarray([
        [0, 8.0, 13, 16.0],
        [8.0, 0, 4.0, 7.0],
        [13, 4.0, 0, 8.0],
        [16.0, 7.0, 8.0, 0],
    ], dtype=float)
    unc4 = np.asarray([
        [0, 9.1, 1.8, 8.0],
        [2.7, 0, 8.4, 4.3],
        [9.0, 1.7, 0, 2.2],
        [7.4, 6.2, 4.0, 0],
    ], dtype=float)

    # 2. Original 5-node lecture example.
    d5 = np.asarray([
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ], dtype=float)
    unc5 = np.asarray([
        [0, 2.0, 4.6, 9.0, 2.7],
        [3.1, 0, 6.0, 1.3, 6.0],
        [2.5, 4.8, 0, 3.2, 1.9],
        [9.0, 6.4, 2.1, 0, 4.3],
        [5.1, 3.0, 1.8, 8.4, 0],
    ], dtype=float)

    # 3. 6-node capacity case. Traffic active between nodes {2, 3, 4}.
    # Delays inside that zone are large enough to affect the expected optimum,
    # but the full max-delay matrix is still provided.
    d6 = np.asarray([
        [0, 10, 14, 18, 11, 16],
        [10, 0, 5, 9, 8, 13],
        [14, 5, 0, 6, 10, 9],
        [18, 9, 6, 0, 7, 11],
        [11, 8, 10, 7, 0, 6],
        [16, 13, 9, 11, 6, 0],
    ], dtype=float)
    unc6 = np.asarray([
        [0, 3.0, 4.5, 5.5, 3.2, 4.0],
        [3.3, 0, 24.0, 22.0, 5.0, 4.6],
        [4.8, 23.0, 0, 25.0, 5.5, 4.2],
        [5.2, 21.0, 24.0, 0, 4.8, 5.3],
        [3.4, 5.1, 5.7, 4.6, 0, 3.5],
        [4.1, 4.7, 4.4, 5.0, 3.6, 0],
    ], dtype=float)

    # 4. 10-node capacity case. Traffic active between nodes {3, 5, 7, 9}.
    d10 = np.asarray([
        [0, 9, 15, 18, 20, 24, 22, 27, 30, 26],
        [9, 0, 7, 12, 14, 18, 19, 21, 25, 20],
        [15, 7, 0, 11, 8, 13, 15, 17, 19, 16],
        [18, 12, 11, 0, 9, 16, 8, 14, 20, 22],
        [20, 14, 8, 9, 0, 10, 12, 9, 14, 17],
        [24, 18, 13, 16, 10, 0, 18, 11, 9, 7],
        [22, 19, 15, 8, 12, 18, 0, 13, 16, 23],
        [27, 21, 17, 14, 9, 11, 13, 0, 6, 15],
        [30, 25, 19, 20, 14, 9, 16, 6, 0, 12],
        [26, 20, 16, 22, 17, 7, 23, 15, 12, 0],
    ], dtype=float)
    unc10 = np.asarray([
        [0, 3.0, 5.0, 4.2, 5.8, 4.5, 6.0, 4.0, 5.5, 4.4],
        [3.2, 0, 5.6, 4.6, 5.3, 4.1, 6.2, 4.4, 5.9, 4.7],
        [5.1, 5.8, 0, 5.0, 30.0, 5.4, 28.0, 5.7, 32.0, 5.2],
        [4.4, 4.8, 5.2, 0, 5.9, 4.8, 5.5, 4.9, 6.1, 4.6],
        [5.7, 5.1, 29.0, 5.6, 0, 5.3, 31.0, 5.0, 27.0, 5.8],
        [4.8, 4.5, 5.6, 4.9, 5.5, 0, 6.0, 5.2, 6.4, 4.1],
        [6.1, 5.9, 31.0, 5.2, 28.0, 5.8, 0, 5.4, 30.0, 6.0],
        [4.5, 4.7, 5.8, 5.1, 5.3, 5.5, 5.9, 0, 6.2, 4.8],
        [5.9, 6.0, 33.0, 5.7, 29.0, 6.1, 32.0, 5.6, 0, 5.3],
        [4.6, 4.9, 5.4, 4.8, 6.0, 4.3, 6.3, 5.0, 5.7, 0],
    ], dtype=float)

    return [
        TSPInstance("1", "Example_4_nodes", d4, unc4, uncertain_routes=[(1, 2), (1, 3)], aliases=("assignment4", "Example_4_nodes")),
        TSPInstance("2", "Example_5_nodes", d5, unc5, uncertain_routes=all_directed_routes(5), aliases=("lecture5", "Example_5_nodes")),
        TSPInstance("3", "Capacity_6_delay_between_3_nodes", d6, unc6, uncertain_routes=directed_routes_between([2, 3, 4]), aliases=("capacity6", "Delay3Nodes_6")),
        TSPInstance("4", "Capacity_10_delay_between_4_nodes", d10, unc10, uncertain_routes=directed_routes_between([3, 5, 7, 9]), aliases=("capacity10", "Delay4Nodes_10")),
    ]


def _as_instance(raw: dict[str, Any]) -> TSPInstance:
    matrix = np.asarray(raw["distance_matrix"], dtype=float)
    max_delay = raw.get("max_delay_matrix")
    delay_mask = raw.get("delay_mask")
    routes = raw.get("uncertain_routes")
    if routes is not None:
        routes = [tuple(map(int, r)) for r in routes]
    return TSPInstance(
        id=str(raw.get("id", raw.get("name", f"n{len(matrix)}"))),
        name=str(raw.get("name", raw.get("id", f"n{len(matrix)}"))),
        distance_matrix=matrix,
        max_delay_matrix=None if max_delay is None else np.asarray(max_delay, dtype=float),
        uncertain_routes=routes,
        delay_mask=None if delay_mask is None else np.asarray(delay_mask, dtype=float),
        delay_distribution=str(raw.get("delay_distribution", "uniform")),
        aliases=tuple(map(str, raw.get("aliases", ()))),
    )


def load_instances(json_path: str | None = None) -> list[TSPInstance]:
    instances = builtin_instances()
    if not json_path:
        return instances
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_instances = payload.get("instances", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_instances, list):
        raise ValueError("instance JSON must be a list or {'instances': [...]} object")
    return instances + [_as_instance(x) for x in raw_instances]


def resolve_instance_ids(instances: list[TSPInstance], requested: Iterable[str] | None) -> list[TSPInstance]:
    if not requested:
        return instances
    by_key: dict[str, TSPInstance] = {}
    for pos, inst in enumerate(instances, start=1):
        by_key[str(pos)] = inst
        by_key[inst.id] = inst
        for alias in inst.aliases:
            by_key[alias] = inst
    out: list[TSPInstance] = []
    for token in requested:
        token = str(token)
        if token not in by_key:
            known = ", ".join(f"{inst.id}:{inst.name}" for inst in instances)
            raise ValueError(f"Unknown instance id '{token}'. Known numeric ids: {known}")
        out.append(by_key[token])
    return out


def list_instance_text(instances: list[TSPInstance]) -> str:
    rows = []
    for inst in instances:
        alias = f" aliases={','.join(inst.aliases)}" if inst.aliases else ""
        n_routes = 0 if inst.uncertain_routes is None else len(inst.uncertain_routes)
        rows.append(f"  {inst.id}: name={inst.name:<38} n={inst.n:<3} uncertain_routes={n_routes:<4}{alias}")
    return "\n".join(rows)
