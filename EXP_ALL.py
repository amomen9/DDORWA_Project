"""
EXP_ALL.py - Unified stochastic TSP comparison experiment.

Includes two fixed examples from the original code:
  - 4-node assignment example
  - 5-node lecture example

Agents:
  - DP: fixed-matrix Held-Karp planner.  The "training" stage is solve() and
        saving the optimal fixed route.  For stochastic evaluation, the same
        route is executed over many realized traffic matrices.
  - A2C: trained by interacting with realized random feedback from the env.
  - Heuristic: no training; local-traffic step-by-step score policy.

The environment remains deterministic by default.  This script explicitly sets
use_realized_feedback=True for online/evaluation interaction.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import torch

# Small TSP episodes are faster and more reproducible with one CPU thread.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# Allow running this file from anywhere while importing sibling project files.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from Environment import TSPEnvironment
from TSP_A2C_Agent import TSP_A2C_Agent
from TSP_DP_Agent import TSP_DP_Agent
from TSP_Heuristic_Agent import TSP_Heuristic_Agent
from TSP_train_A2C import run_TSP_a2c
from mylibrary import format_tour


@dataclass
class ExperimentConfig:
    # Reproducibility
    base_seed: int = 42

    # Evaluation
    n_eval_runs: int = 20

    # Stochastic feedback model
    delay_distribution: str = "uniform"  # "uniform" or "fixed"
    expected_delay_factor_for_dp: float = 0.5  # Uniform(0, max_delay) expectation

    # A2C training: intentionally small defaults for efficiency on 4/5 nodes.
    a2c_timesteps_4: int = 1000
    a2c_timesteps_5: int = 1500
    a2c_eval_interval: int = 250
    actor_hidden_nn: tuple[int, ...] = (32, 32)
    critic_hidden_nn: tuple[int, ...] = (64, 64)
    actor_lr: float = 0.001
    critic_lr: float = 0.003
    gamma: float = 0.99
    tn_step: int = 5

    # Heuristic scoring
    heuristic_risk_weight: float = 0.5
    heuristic_lookahead_weight: float = 0.25
    heuristic_return_weight: float = 0.10

    # Output
    output_dir: str = "Results_EXP_ALL"
    save_models: bool = True


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def all_directed_routes(n: int) -> list[tuple[int, int]]:
    """Return all non-diagonal directed edges in 1-indexed city labels."""
    return [(i, j) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]


def get_instances() -> list[dict[str, Any]]:
    """Original 4-node and 5-node examples from the project code."""
    d_example = np.asarray([
        [0, 8.0, 13, 16.0],
        [8.0, 0, 4.0, 7.0],
        [13, 4.0, 0, 8.0],
        [16.0, 7.0, 8.0, 0],
    ], dtype=float)
    unc_mat4 = np.asarray([
        [0, 9.1, 1.8, 8.0],
        [2.7, 0, 8.4, 4.3],
        [9.0, 1.7, 0, 2.2],
        [7.4, 6.2, 4.0, 0],
    ], dtype=float)

    d_lecture = np.asarray([
        [0, 10, 12, 19, 8],
        [10, 0, 5, 7, 11],
        [12, 5, 0, 9, 7],
        [19, 7, 9, 0, 3],
        [8, 11, 7, 3, 0],
    ], dtype=float)
    unc_mat5 = np.asarray([
        [0, 2.0, 4.6, 9.0, 2.7],
        [3.1, 0, 6.0, 1.3, 6.0],
        [2.5, 4.8, 0, 3.2, 1.9],
        [9.0, 6.4, 2.1, 0, 4.3],
        [5.1, 3.0, 1.8, 8.4, 0],
    ], dtype=float)

    return [
        {
            "name": "Example_4_nodes",
            "duration_matrix": d_example,
            "potential_uncertainty_matrix": unc_mat4,
            # Original code used [(1,2), (1,3)] for the 4-node uncertainty example.
            "uncertain_routes": [(1, 2), (1, 3)],
        },
        {
            "name": "Example_5_nodes",
            "duration_matrix": d_lecture,
            "potential_uncertainty_matrix": unc_mat5,
            # Original Experiment.py used all directed non-diagonal roads for 5 nodes.
            "uncertain_routes": all_directed_routes(5),
        },
    ]


def make_env(
    instance: dict[str, Any],
    *,
    seed: int,
    use_realized_feedback: bool,
    delay_distribution: str,
    duration_override: np.ndarray | None = None,
) -> TSPEnvironment:
    matrix = instance["duration_matrix"] if duration_override is None else duration_override
    return TSPEnvironment(
        matrix,
        potential_uncertainty_matrix=instance["potential_uncertainty_matrix"],
        uncertain_routes=instance["uncertain_routes"],
        uncertainty_scale=0.0,
        uncertainty_symmetric=False,
        seed=seed,
        use_realized_feedback=use_realized_feedback,
        sample_on_reset=True,
        delay_distribution=delay_distribution,
    )


def traffic_matrix_for(instance: dict[str, Any]) -> np.ndarray:
    env = make_env(
        instance,
        seed=0,
        use_realized_feedback=False,
        delay_distribution="uniform",
    )
    return np.asarray(env.uncertainty_inclusion_matrix, dtype=float)


def expected_planning_matrix(instance: dict[str, Any], cfg: ExperimentConfig) -> np.ndarray:
    base = np.asarray(instance["duration_matrix"], dtype=float)
    potential = np.asarray(instance["potential_uncertainty_matrix"], dtype=float)
    traffic = traffic_matrix_for(instance)
    mat = base + float(cfg.expected_delay_factor_for_dp) * traffic * potential
    np.fill_diagonal(mat, 0.0)
    return mat


def train_dp_agent(instance: dict[str, Any], cfg: ExperimentConfig, out_dir: str) -> dict[str, Any]:
    """Solve fixed expected matrix and save the DP solution."""
    planning_matrix = expected_planning_matrix(instance, cfg)
    env = TSPEnvironment(
        planning_matrix,
        potential_uncertainty_matrix=np.zeros_like(planning_matrix),
        uncertain_routes=[],
        uncertainty_scale=0.0,
        seed=cfg.base_seed,
        use_realized_feedback=False,
    )
    agent = TSP_DP_Agent(env)
    start = time.perf_counter()
    cost, tours = agent.solve(method="bottom_up", max_tours=20)
    elapsed = time.perf_counter() - start
    best_route = tours[0]

    payload = {
        "agent": "DP",
        "instance": instance["name"],
        "planning_matrix_type": "base + expected traffic delay",
        "expected_delay_factor": cfg.expected_delay_factor_for_dp,
        "planning_cost": float(cost),
        "route": best_route,
        "route_text": format_tour(best_route),
        "n_optimal_tours_saved": len(tours),
        "elapsed_seconds": elapsed,
    }
    if cfg.save_models:
        path = os.path.join(out_dir, f"{instance['name']}_DP_solution.pkl")
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        payload["save_path"] = path
    return payload




def _a2c_valid_action_mask(env, n_actions: int) -> torch.Tensor:
    """Boolean mask for actions that choose an unvisited non-depot city."""
    visited = set(getattr(env, "current_visited_cities", {0}))
    mask = torch.zeros(int(n_actions), dtype=torch.bool)
    for action in range(int(n_actions)):
        city = action + 1
        mask[action] = city not in visited
    if not bool(mask.any()):
        mask[:] = True
    return mask


def select_a2c_action_masked(agent: TSP_A2C_Agent, obs, env: TSPEnvironment, *, greedy: bool = False, return_tensor_log_prob: bool = False):
    """Select an A2C action without modifying TSP_Policy_Base_Agent.

    Your original TSP_Policy_Base_Agent.select_action(obs) has no greedy argument
    and does not mask already-visited cities.  EXP_ALL uses this local helper so
    the rest of your project files can stay unchanged.
    """
    state = torch.as_tensor(obs, dtype=torch.float32)
    logits = agent.actor(state)
    mask = _a2c_valid_action_mask(env, agent.n_actions)
    masked_logits = logits.clone()
    masked_logits[~mask] = -1e9
    dist = torch.distributions.Categorical(logits=masked_logits)

    if greedy:
        action_tensor = torch.argmax(masked_logits)
    else:
        action_tensor = dist.sample()

    log_prob = dist.log_prob(action_tensor).squeeze()
    action = int(action_tensor.item())
    if return_tensor_log_prob:
        return action, log_prob
    return action, {
        "log_prob": float(log_prob.detach().cpu().item()),
        "masked_logits": masked_logits.detach().cpu().numpy(),
        "valid_actions": np.where(mask.detach().cpu().numpy())[0].tolist(),
    }


def train_a2c_agent(instance: dict[str, Any], cfg: ExperimentConfig, out_dir: str) -> dict[str, Any]:
    """Train A2C against realized stochastic feedback and save state dicts."""
    n = len(instance["duration_matrix"])
    n_timesteps = cfg.a2c_timesteps_4 if n == 4 else cfg.a2c_timesteps_5
    set_global_seeds(cfg.base_seed + n)
    env = make_env(
        instance,
        seed=cfg.base_seed + n,
        use_realized_feedback=True,
        delay_distribution=cfg.delay_distribution,
    )
    agent = TSP_A2C_Agent(
        env,
        actor_hidden_nn=np.asarray(cfg.actor_hidden_nn, dtype=np.int32),
        critic_hidden_nn=np.asarray(cfg.critic_hidden_nn, dtype=np.int32),
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        gamma=cfg.gamma,
        TN_step=cfg.tn_step,
    )

    # Keep your original TSP_Policy_Base_Agent unchanged, but make A2C training
    # valid for TSP by masking already-visited cities inside this experiment.
    def _masked_training_select_action(obs, _agent=agent, _env=env):
        return select_a2c_action_masked(
            _agent, obs, _env, greedy=False, return_tensor_log_prob=True
        )

    agent.select_action = _masked_training_select_action

    start = time.perf_counter()
    returns, timesteps = run_TSP_a2c(
        agent,
        env,
        n_timesteps=n_timesteps,
        eval_interval=cfg.a2c_eval_interval,
        truncation_step=n + 1,
        enable_progress_bar=False,
    )
    elapsed = time.perf_counter() - start

    payload = {
        "agent": "A2C",
        "instance": instance["name"],
        "n_timesteps": int(n_timesteps),
        "elapsed_seconds": elapsed,
        "final_training_return": float(returns[-1]) if len(returns) else None,
        "timesteps_logged": timesteps.tolist(),
        "returns_logged": returns.tolist(),
        "agent_object": agent,
    }
    if cfg.save_models:
        path = os.path.join(out_dir, f"{instance['name']}_A2C_agent.pt")
        torch.save(
            {
                "actor_state_dict": agent.actor.state_dict(),
                "critic_state_dict": agent.critic.state_dict() if agent.critic is not None else None,
                "config": asdict(cfg),
                "instance_name": instance["name"],
            },
            path,
        )
        payload["save_path"] = path
    return payload


def run_policy_episode(env: TSPEnvironment, agent, *, greedy: bool = True) -> dict[str, Any]:
    obs, _ = env.reset()
    route = [0]
    total_return = 0.0
    done = False
    truncated = False
    step_records = []

    while not (done or truncated):
        if isinstance(agent, TSP_A2C_Agent):
            agent.env = env
            action, action_info = select_a2c_action_masked(agent, obs, env, greedy=greedy)
        else:
            action, action_info = agent.select_action(obs)

        intended_city = int(action) + 1
        obs, reward, done, truncated, info = env.step(action)
        total_return += float(reward)
        step_records.append({
            "action": int(action),
            "intended_city": intended_city,
            "reward": float(reward),
            "env_info": info,
            "agent_info": _json_safe(action_info),
        })
        if info.get("invalid_action", False) or reward <= -1e8:
            break
        route.append(intended_city)

    if route[-1] != 0:
        route.append(0)

    return {
        "route": route,
        "route_text": format_tour(route),
        "total_cost": -float(total_return),
        "valid_tour": bool(env.validate_tour(route)),
        "truncated": bool(truncated),
        "steps": step_records,
    }


def evaluate_fixed_route(env: TSPEnvironment, route: list[int]) -> dict[str, Any]:
    obs, _ = env.reset()
    total_return = 0.0
    done = False
    truncated = False
    step_records = []

    # route includes starting depot and final depot; env automatically returns to depot
    # after selecting the final unvisited city, so skip route[-1].
    for city in route[1:-1]:
        if done or truncated:
            break
        action = int(city) - 1
        obs, reward, done, truncated, info = env.step(action)
        total_return += float(reward)
        step_records.append({
            "action": action,
            "intended_city": int(city),
            "reward": float(reward),
            "env_info": info,
        })
        if info.get("invalid_action", False) or reward <= -1e8:
            break

    evaluated_route = list(route)
    return {
        "route": evaluated_route,
        "route_text": format_tour(evaluated_route),
        "total_cost": -float(total_return),
        "valid_tour": bool(env.validate_tour(evaluated_route)),
        "truncated": bool(truncated),
        "steps": step_records,
    }


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def summarize_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    keys = sorted({(r["instance"], r["agent"]) for r in records})
    for instance_name, agent_name in keys:
        costs = np.asarray([
            r["total_cost"] for r in records
            if r["instance"] == instance_name and r["agent"] == agent_name
        ], dtype=float)
        n = len(costs)
        std = float(np.std(costs, ddof=1)) if n > 1 else 0.0
        se = std / np.sqrt(n) if n > 0 else float("nan")
        summary.append({
            "instance": instance_name,
            "agent": agent_name,
            "n_runs": n,
            "mean_cost": float(np.mean(costs)) if n else float("nan"),
            "se_cost": float(se),
            "std_cost": std,
            "min_cost": float(np.min(costs)) if n else float("nan"),
            "max_cost": float(np.max(costs)) if n else float("nan"),
        })
    return summary


def print_summary_table(summary: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 88)
    print("Comparison summary: realized total cost over repeated traffic realizations")
    print("=" * 88)
    print(f"{'Instance':<18} | {'Agent':<10} | {'Runs':>4} | {'Mean':>10} | {'SE':>10} | {'Std':>10} | {'Min':>10} | {'Max':>10}")
    print("-" * 88)
    for row in summary:
        print(
            f"{row['instance']:<18} | {row['agent']:<10} | {row['n_runs']:>4} | "
            f"{row['mean_cost']:>10.3f} | {row['se_cost']:>10.3f} | {row['std_cost']:>10.3f} | "
            f"{row['min_cost']:>10.3f} | {row['max_cost']:>10.3f}"
        )


def print_solution_logs(records: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 88)
    print("Per-run solutions")
    print("=" * 88)
    current_key = None
    for r in records:
        key = (r["instance"], r["agent"])
        if key != current_key:
            current_key = key
            print(f"\n[{r['instance']}] {r['agent']}")
            print(f"{'Run':>4} | {'Route':<28} | {'Cost':>10} | {'Valid':>5}")
            print("-" * 58)
        print(f"{r['run']:>4} | {r['route_text']:<28} | {r['total_cost']:>10.3f} | {str(r['valid_tour']):>5}")


def save_outputs(out_dir: str, summary: list[dict[str, Any]], records: list[dict[str, Any]], cfg: ExperimentConfig) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else [])
        if summary:
            writer.writeheader()
            writer.writerows(summary)

    simple_records = []
    for r in records:
        simple_records.append({
            "instance": r["instance"],
            "agent": r["agent"],
            "run": r["run"],
            "route_text": r["route_text"],
            "total_cost": r["total_cost"],
            "valid_tour": r["valid_tour"],
            "truncated": r["truncated"],
        })
    with open(os.path.join(out_dir, "solutions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(simple_records[0].keys()) if simple_records else [])
        if simple_records:
            writer.writeheader()
            writer.writerows(simple_records)

    with open(os.path.join(out_dir, "solutions_detailed.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(records), f, indent=2)


def run_all(cfg: ExperimentConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    os.makedirs(cfg.output_dir, exist_ok=True)
    set_global_seeds(cfg.base_seed)
    instances = get_instances()

    all_records: list[dict[str, Any]] = []

    print("\n" + "=" * 88)
    print("Training / solving agents")
    print("=" * 88)

    trained_by_instance = {}
    for instance in instances:
        instance_dir = os.path.join(cfg.output_dir, instance["name"])
        os.makedirs(instance_dir, exist_ok=True)
        print(f"\nInstance: {instance['name']}")

        dp_payload = train_dp_agent(instance, cfg, instance_dir)
        print(f"  DP solved: route={dp_payload['route_text']}, planning_cost={dp_payload['planning_cost']:.3f}")

        a2c_payload = train_a2c_agent(instance, cfg, instance_dir)
        print(
            f"  A2C trained: timesteps={a2c_payload['n_timesteps']}, "
            f"final_return={a2c_payload['final_training_return']}, "
            f"saved={a2c_payload.get('save_path', 'not saved')}"
        )

        trained_by_instance[instance["name"]] = {
            "dp": dp_payload,
            "a2c": a2c_payload,
        }

    for instance in instances:
        instance_name = instance["name"]
        traffic = traffic_matrix_for(instance)
        dp_route = trained_by_instance[instance_name]["dp"]["route"]
        a2c_agent = trained_by_instance[instance_name]["a2c"]["agent_object"]

        for run_idx in range(cfg.n_eval_runs):
            run_seed = cfg.base_seed + 10_000 + run_idx

            # DP fixed route evaluated under this run's realized traffic.
            env_dp = make_env(
                instance,
                seed=run_seed,
                use_realized_feedback=True,
                delay_distribution=cfg.delay_distribution,
            )
            dp_eval = evaluate_fixed_route(env_dp, dp_route)
            all_records.append({
                "instance": instance_name,
                "agent": "DP",
                "run": run_idx + 1,
                **dp_eval,
            })

            # A2C greedy policy evaluated under the same realized-traffic seed.
            env_a2c = make_env(
                instance,
                seed=run_seed,
                use_realized_feedback=True,
                delay_distribution=cfg.delay_distribution,
            )
            a2c_eval = run_policy_episode(env_a2c, a2c_agent, greedy=True)
            all_records.append({
                "instance": instance_name,
                "agent": "A2C",
                "run": run_idx + 1,
                **a2c_eval,
            })

            # Heuristic policy evaluated under the same realized-traffic seed.
            env_h = make_env(
                instance,
                seed=run_seed,
                use_realized_feedback=True,
                delay_distribution=cfg.delay_distribution,
            )
            heuristic = TSP_Heuristic_Agent(
                env_h,
                traffic_matrix=traffic,
                uncertainty_matrix=instance["potential_uncertainty_matrix"],
                risk_weight=cfg.heuristic_risk_weight,
                lookahead_weight=cfg.heuristic_lookahead_weight,
                return_weight=cfg.heuristic_return_weight,
                local_traffic_only=True,
            )
            h_eval = run_policy_episode(env_h, heuristic, greedy=True)
            all_records.append({
                "instance": instance_name,
                "agent": "Heuristic",
                "run": run_idx + 1,
                **h_eval,
            })

    # Print comparison table first, then individual solutions.
    all_records.sort(key=lambda r: (r["instance"], r["agent"], r["run"]))
    summary = summarize_results(all_records)
    print_summary_table(summary)
    print_solution_logs(all_records)
    save_outputs(cfg.output_dir, summary, all_records, cfg)
    print(f"\nSaved outputs to: {os.path.abspath(cfg.output_dir)}")
    return summary, all_records


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Run unified stochastic TSP comparison.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test settings.")
    parser.add_argument("--runs", type=int, default=None, help="Number of evaluation runs per instance.")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed.")
    parser.add_argument("--out", type=str, default=None, help="Output directory.")
    parser.add_argument("--a2c4", type=int, default=None, help="A2C training timesteps for 4-node instance.")
    parser.add_argument("--a2c5", type=int, default=None, help="A2C training timesteps for 5-node instance.")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    if args.quick:
        cfg.n_eval_runs = 3
        cfg.a2c_timesteps_4 = 100
        cfg.a2c_timesteps_5 = 150
        cfg.a2c_eval_interval = 100
        cfg.output_dir = "Results_EXP_ALL_quick"
    if args.runs is not None:
        cfg.n_eval_runs = args.runs
    if args.seed is not None:
        cfg.base_seed = args.seed
    if args.out is not None:
        cfg.output_dir = args.out
    if args.a2c4 is not None:
        cfg.a2c_timesteps_4 = args.a2c4
    if args.a2c5 is not None:
        cfg.a2c_timesteps_5 = args.a2c5
    return cfg


if __name__ == "__main__":
    run_all(parse_args())
