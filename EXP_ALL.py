"""Fair stochastic-TSP comparison on selected instances.


Main controls:
  --instances assignment4 lecture5   selected instance ids or indexes
  --timesteps 5000                   one RL training step budget for any n
  --method A2C                       RL method: REINFORCE, AC, A2C
  --runs 50 --seed 42                independent repeated stochastic runs
"""
from __future__ import annotations
from dataclasses import dataclass
import argparse, csv, os, random
from collections import Counter
import numpy as np
import torch

from env import StochasticTSPEnv, actions_from_route
from value_iteration import value_iteration
from classic_DP import solve_classic_dp
from RL_policy_based import AgentConfig
from RL_trainer import TrainConfig, train_agent
from heuristic import HeuristicAgent
from instances import TSPInstance, load_instances, resolve_instance_ids, list_instance_text

try:
    torch.set_num_threads(1)
except Exception:
    pass


@dataclass
class Config:
    seed: int = 42
    runs: int = 20
    eval_seed_offset: int = 10_000
    output_dir: str = "Results_all"
    instance_file: str | None = None
    instance_ids: tuple[str, ...] = ()       # empty means all loaded instances
    delay_distribution: str | None = None    # None means use each instance default

    method: str = "A2C"
    timesteps: int = 2_000                   # one controller for every instance size
    save_models: bool = True

    actor_lr: float = 1e-2
    critic_lr: float = 3e-3
    gamma: float = 1.0
    entropy_coef: float = 0.01
    n_step: int = 5
    actor_hidden: tuple[int, ...] = (32, 32)
    critic_hidden: tuple[int, ...] = (64, 64)


def set_global_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def parse_hidden(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.replace(";", ",").split(",") if x.strip())


def eval_seed(cfg: Config, run_idx: int) -> int:
    return int(cfg.seed + cfg.eval_seed_offset + run_idx)


def make_env(inst: TSPInstance, seed: int | None, cfg: Config) -> StochasticTSPEnv:
    return StochasticTSPEnv(**inst.env_kwargs(cfg.delay_distribution), seed=seed)


def run_actions(inst: TSPInstance, cfg: Config, actions: list[int], seed: int) -> dict:
    return make_env(inst, seed, cfg).run_actions(actions, seed=seed)


def summarize(records: list[dict]) -> list[dict]:
    rows = []
    for inst in sorted({r["instance"] for r in records}):
        for agent in sorted({r["agent"] for r in records if r["instance"] == inst}):
            vals = np.asarray([r["cost"] for r in records if r["instance"] == inst and r["agent"] == agent], dtype=float)
            rows.append({
                "instance": inst,
                "agent": agent,
                "mean_cost": float(vals.mean()),
                "std_cost": float(vals.std(ddof=0)),
                "min_cost": float(vals.min()),
                "max_cost": float(vals.max()),
            })
    return rows


def print_table(rows: list[dict]) -> None:
    print("\n" + "=" * 92)
    print("Fair comparison results: all methods evaluated on the same realized seeds per run")
    print("=" * 92)
    print(f"{'Instance':<18} | {'Agent':<16} | {'Mean cost':>10} | {'Std':>8} | {'Min':>8} | {'Max':>8}")
    print("-" * 92)
    for r in rows:
        print(f"{r['instance']:<18} | {r['agent']:<16} | {r['mean_cost']:>10.3f} | {r['std_cost']:>8.3f} | {r['min_cost']:>8.3f} | {r['max_cost']:>8.3f}")


def print_solution_summary(records: list[dict], planned: dict[str, dict[str, list[int]]]) -> None:
    print("\n" + "=" * 92)
    print("Solutions / routes used during fair evaluation")
    print("=" * 92)
    for inst in sorted({r["instance"] for r in records}):
        print(f"\n{inst}")
        for agent, route in planned.get(inst, {}).items():
            print(f"  planned {agent:<16}: {route}")
        for agent in sorted({r["agent"] for r in records if r["instance"] == inst}):
            routes = [tuple(r["route"]) for r in records if r["instance"] == inst and r["agent"] == agent]
            common = Counter(routes).most_common(3)
            text = "; ".join(f"{list(route)} x{count}" for route, count in common)
            print(f"  evaluated {agent:<14}: {text}")


def save_records(cfg: Config, rows: list[dict], records: list[dict]) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)
    summary_path = os.path.join(cfg.output_dir, "comparison_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance", "agent", "mean_cost", "std_cost", "min_cost", "max_cost"])
        w.writeheader(); w.writerows(rows)
    detail_path = os.path.join(cfg.output_dir, "comparison_records.csv")
    with open(detail_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance", "agent", "run", "seed", "cost", "return", "done", "route"])
        w.writeheader(); w.writerows(records)
    print(f"\nSaved fair-comparison files to: {os.path.abspath(cfg.output_dir)}")


def train_rl_for_instance(inst: TSPInstance, cfg: Config):
    train_seed = cfg.seed + 1_000 + inst.n
    env = make_env(inst, train_seed, cfg)
    agent_cfg = AgentConfig(
        method=cfg.method,
        actor_hidden=cfg.actor_hidden,
        critic_hidden=cfg.critic_hidden,
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        gamma=cfg.gamma,
        entropy_coef=cfg.entropy_coef,
        n_step=cfg.n_step,
    )
    model_path = os.path.join(cfg.output_dir, f"{inst.id}_{cfg.method}.pt") if cfg.save_models else None
    train_cfg = TrainConfig(
        timesteps=cfg.timesteps,
        eval_interval=10**12,
        eval_episodes=0,
        seed=train_seed,
        log_path=None,
        model_path=model_path,
    )
    agent, _ = train_agent(env, agent_cfg, train_cfg)
    return agent, model_path


def run_all(cfg: Config):
    set_global_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    all_instances = load_instances(cfg.instance_file)
    selected = resolve_instance_ids(all_instances, cfg.instance_ids)

    print("\nSelected instances")
    print("-" * 92)
    print(list_instance_text(selected))
    print(f"\nRL method={cfg.method}, train steps per selected instance={cfg.timesteps}, eval runs={cfg.runs}, base seed={cfg.seed}")

    records: list[dict] = []
    planned: dict[str, dict[str, list[int]]] = {}

    for inst in selected:
        vi = value_iteration(make_env(inst, cfg.seed, cfg))
        dp = solve_classic_dp(inst.distance_matrix, max_tours=1)
        dp_actions = actions_from_route(dp["routes"][0])
        rl_agent, model_path = train_rl_for_instance(inst, cfg)

        if model_path:
            print(f"  trained {cfg.method} for {inst.id}; model saved to {model_path}")
        else:
            print(f"  trained {cfg.method} for {inst.id}")

        planned[inst.name] = {
            "VI_optimal": vi["route"],
            "Classic_DP_base": dp["routes"][0],
        }

        for run_idx in range(cfg.runs):
            seed = eval_seed(cfg, run_idx)
            for agent_name, actions in (("VI_optimal", vi["actions"]), ("Classic_DP_base", dp_actions)):
                res = run_actions(inst, cfg, actions, seed)
                records.append({"instance": inst.name, "agent": agent_name, "run": run_idx + 1, "seed": seed, **res})

            env_rl = make_env(inst, seed, cfg)
            rl_agent.env = env_rl
            res = rl_agent.run_episode(greedy=True, seed=seed)
            records.append({"instance": inst.name, "agent": cfg.method, "run": run_idx + 1, "seed": seed, "route": res["route"], "cost": res["cost"], "return": res["return"], "done": res["done"]})

            res = HeuristicAgent(make_env(inst, seed, cfg)).run_episode(seed=seed)
            records.append({"instance": inst.name, "agent": "Heuristic", "run": run_idx + 1, "seed": seed, **res})

    rows = summarize(records)
    print_table(rows)
    print_solution_summary(records, planned)
    print(f"\nRepeated-run control: run k uses evaluation seed = {cfg.seed} + {cfg.eval_seed_offset} + k. Every method receives the same seed for that run.")
    save_records(cfg, rows, records)
    return rows, records


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Fair stochastic TSP comparison.")
    p.add_argument("--quick", action="store_true", help="Fast smoke test.")
    p.add_argument("--list-instances", action="store_true", help="Print known instance ids and exit.")
    p.add_argument("--instance-file", type=str, default=None, help="Optional JSON file with extra instances.")
    p.add_argument("--instances", nargs="*", default=None, help="Instance ids or indexes. Empty/default = all.")
    p.add_argument("--runs", type=int, default=None, help="Independent stochastic evaluation runs.")
    p.add_argument("--seed", type=int, default=None, help="Base random seed.")
    p.add_argument("--out", type=str, default=None, help="Output directory.")
    p.add_argument("--distribution", choices=["uniform", "fixed", "none"], default=None, help="Override instance delay distribution.")
    p.add_argument("--method", choices=["REINFORCE", "AC", "A2C"], default="A2C", help="RL method.")
    p.add_argument("--timesteps", type=int, default=None, help="RL env-step budget for every selected instance.")
    p.add_argument("--actor-lr", type=float, default=None)
    p.add_argument("--critic-lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--entropy", type=float, default=None)
    p.add_argument("--n-step", type=int, default=None)
    p.add_argument("--actor-hidden", type=str, default=None, help="Example: 32,32")
    p.add_argument("--critic-hidden", type=str, default=None, help="Example: 64,64")
    p.add_argument("--no-save-models", action="store_true")
    args = p.parse_args()

    cfg = Config(method=args.method)
    cfg.instance_file = args.instance_file
    if args.quick:
        cfg.runs = 3
        cfg.timesteps = 120
        cfg.output_dir = "Results_all_quick"
    if args.instances is not None: cfg.instance_ids = tuple(args.instances)
    if args.runs is not None: cfg.runs = args.runs
    if args.seed is not None: cfg.seed = args.seed
    if args.out is not None: cfg.output_dir = args.out
    if args.distribution is not None: cfg.delay_distribution = args.distribution
    if args.timesteps is not None: cfg.timesteps = args.timesteps
    if args.actor_lr is not None: cfg.actor_lr = args.actor_lr
    if args.critic_lr is not None: cfg.critic_lr = args.critic_lr
    if args.gamma is not None: cfg.gamma = args.gamma
    if args.entropy is not None: cfg.entropy_coef = args.entropy
    if args.n_step is not None: cfg.n_step = args.n_step
    if args.actor_hidden is not None: cfg.actor_hidden = parse_hidden(args.actor_hidden)
    if args.critic_hidden is not None: cfg.critic_hidden = parse_hidden(args.critic_hidden)
    if args.no_save_models: cfg.save_models = False

    if args.list_instances:
        print(list_instance_text(load_instances(cfg.instance_file)))
        raise SystemExit(0)
    return cfg


if __name__ == "__main__":
    run_all(parse_args())
