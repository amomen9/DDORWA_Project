"""RL-only hyper-parameter sweep for stochastic TSP.

One command runs one sweep.  Each curve is one config averaged over seeds and
plotted against the VI expected-return benchmark.

Examples
--------
A2C actor-lr sweep:
    python EXP_RL.py --instance 3 --method A2C --sweep actor_lr \
        --actor-lrs 1e-4 1e-3 1e-2 --timesteps 10000

AC critic-lr sweep:
    python EXP_RL.py --instance 3 --method AC --sweep critic_lr \
        --critic-lrs 3e-4 1e-3 3e-3

REINFORCE actor-network sweep:
    python EXP_RL.py --instance 3 --method REINFORCE --sweep actor_hidden \
        --actor-hidden 32 32,32 64,64
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import argparse
import os
import re

from instances import load_instances, resolve_instance_ids, list_instance_text
from RL_policy_based import AgentConfig
from RL_trainer import TrainConfig
from helper import train_rl_experiment, load_and_plot_curves, vi_benchmark


@dataclass(frozen=True)
class RLExpConfig:
    out_dir: str = "Results_RL"
    instance_file: str | None = None
    instance_id: str = "2"
    method: str = "A2C"
    sweep: str = "actor_lr"

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    timesteps: int = 2_000
    eval_interval: int = 100
    eval_episodes: int = 10

    actor_lrs: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
    critic_lrs: tuple[float, ...] = (3e-4, 1e-3, 3e-3)
    actor_hidden_values: tuple[tuple[int, ...], ...] = ((32,), (32, 32), (64, 64))
    critic_hidden_values: tuple[tuple[int, ...], ...] = ((32, 32), (64, 64), (128, 128))
    entropy_values: tuple[float, ...] = (0.0, 0.005, 0.01)
    gamma_values: tuple[float, ...] = (0.95, 0.99, 1.0)
    n_step_values: tuple[int, ...] = (1, 3, 5)

    # Base values used for all non-swept parameters.
    actor_lr: float = 1e-3
    critic_lr: float = 3e-3
    actor_hidden: tuple[int, ...] = (32, 32)
    critic_hidden: tuple[int, ...] = (64, 64)
    gamma: float = 1.0
    entropy_coef: float = 0.01
    n_step: int = 5
    delay_distribution: str | None = None


def parse_hidden(text: str) -> tuple[int, ...]:
    vals = [int(x) for x in text.replace(";", ",").split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("hidden layer spec cannot be empty")
    if any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("hidden widths must be positive integers")
    return tuple(vals)


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _fmt_hidden(v: tuple[int, ...]) -> str:
    return "x".join(str(x) for x in v)


def _base_agent_cfg(cfg: RLExpConfig) -> AgentConfig:
    return AgentConfig(
        method=cfg.method,
        actor_hidden=cfg.actor_hidden,
        critic_hidden=cfg.critic_hidden,
        actor_lr=cfg.actor_lr,
        critic_lr=cfg.critic_lr,
        gamma=cfg.gamma,
        entropy_coef=cfg.entropy_coef,
        n_step=cfg.n_step,
    )


def _sweep_configs(cfg: RLExpConfig) -> list[tuple[str, AgentConfig]]:
    """Return (label, AgentConfig) pairs for the requested single-parameter sweep."""
    base = _base_agent_cfg(cfg)
    sweep = cfg.sweep

    if cfg.method.upper() == "REINFORCE" and sweep in {"critic_lr", "critic_hidden", "n_step"}:
        raise ValueError(f"{sweep} is not meaningful for REINFORCE because it has no critic/n-step bootstrap.")
    if cfg.method.upper() != "A2C" and sweep == "n_step":
        raise ValueError("n_step sweep is only meaningful for A2C.")

    if sweep == "actor_lr":
        return [(f"actor_lr={v:g}", replace(base, actor_lr=float(v))) for v in cfg.actor_lrs]
    if sweep == "critic_lr":
        return [(f"critic_lr={v:g}", replace(base, critic_lr=float(v))) for v in cfg.critic_lrs]
    if sweep == "actor_hidden":
        return [(f"actor_hidden={_fmt_hidden(v)}", replace(base, actor_hidden=v)) for v in cfg.actor_hidden_values]
    if sweep == "critic_hidden":
        return [(f"critic_hidden={_fmt_hidden(v)}", replace(base, critic_hidden=v)) for v in cfg.critic_hidden_values]
    if sweep == "entropy":
        return [(f"entropy={v:g}", replace(base, entropy_coef=float(v))) for v in cfg.entropy_values]
    if sweep == "gamma":
        return [(f"gamma={v:g}", replace(base, gamma=float(v))) for v in cfg.gamma_values]
    if sweep == "n_step":
        return [(f"n_step={v}", replace(base, n_step=int(v))) for v in cfg.n_step_values]
    raise ValueError(f"Unknown sweep: {sweep}")


def run_exp(cfg: RLExpConfig):
    os.makedirs(cfg.out_dir, exist_ok=True)
    instances = load_instances(cfg.instance_file)
    inst = resolve_instance_ids(instances, [cfg.instance_id])[0]
    env_kwargs = inst.env_kwargs(cfg.delay_distribution)
    vi = vi_benchmark(env_kwargs)

    train_cfg = TrainConfig(
        timesteps=cfg.timesteps,
        eval_interval=cfg.eval_interval,
        eval_episodes=cfg.eval_episodes,
        seed=0,
    )

    csv_files, labels = [], []
    for label, agent_cfg in _sweep_configs(cfg):
        labels.append(label)
        csv_path = os.path.join(
            cfg.out_dir,
            f"inst{inst.id}_{cfg.method}_{cfg.sweep}_{_safe(label)}.csv",
        )
        print(f"Running instance={inst.id} {inst.name} | method={cfg.method} | {label}")
        print(f"  seeds={list(cfg.seeds)} timesteps={cfg.timesteps} eval_interval={cfg.eval_interval}")
        train_rl_experiment(env_kwargs, agent_cfg, train_cfg, list(cfg.seeds), csv_path)
        csv_files.append(csv_path)

    plot_path = os.path.join(cfg.out_dir, f"inst{inst.id}_{cfg.method}_{cfg.sweep}_sweep.png")
    load_and_plot_curves(csv_files, labels=labels, vi_return=vi["value"], out_path=plot_path)

    print("\nRL sweep finished")
    print(f"Instance: {inst.id} | {inst.name} | n={inst.n}")
    print(f"Method: {cfg.method}; sweep: {cfg.sweep}")
    print(f"VI benchmark return: {vi['value']:.3f}; route: {vi['route']}")
    print(f"CSV files: {csv_files}")
    print(f"Plot: {os.path.abspath(plot_path)}")
    return csv_files, plot_path


def parse_args() -> RLExpConfig:
    p = argparse.ArgumentParser(description="Single-parameter HPO sweep for REINFORCE / AC / A2C on stochastic TSP.")
    p.add_argument("--quick", action="store_true", help="Fast smoke-test settings.")
    p.add_argument("--list-instances", action="store_true")
    p.add_argument("--instance-file", type=str, default=None)
    p.add_argument("--instance", type=str, default="2", help="Numeric id or alias, e.g. 3 or capacity6.")
    p.add_argument("--out", type=str, default="Results_RL")
    p.add_argument("--method", choices=["REINFORCE", "AC", "A2C"], default="A2C")
    p.add_argument("--sweep", choices=["actor_lr", "critic_lr", "actor_hidden", "critic_hidden", "entropy", "gamma", "n_step"], default="actor_lr")

    p.add_argument("--timesteps", type=int, default=2_000)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])

    # Sweep values.
    p.add_argument("--actor-lrs", "--lrs", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--critic-lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--actor-hidden", type=parse_hidden, nargs="+", default=[(32,), (32, 32), (64, 64)])
    p.add_argument("--critic-hidden", type=parse_hidden, nargs="+", default=[(32, 32), (64, 64), (128, 128)])
    p.add_argument("--entropy-values", type=float, nargs="+", default=[0.0, 0.005, 0.01])
    p.add_argument("--gamma-values", type=float, nargs="+", default=[0.95, 0.99, 1.0])
    p.add_argument("--n-step-values", type=int, nargs="+", default=[1, 3, 5])

    # Base values for non-swept parameters.
    p.add_argument("--base-actor-lr", type=float, default=1e-3)
    p.add_argument("--base-critic-lr", type=float, default=3e-3)
    p.add_argument("--base-actor-hidden", type=parse_hidden, default=(32, 32))
    p.add_argument("--base-critic-hidden", type=parse_hidden, default=(64, 64))
    p.add_argument("--base-gamma", type=float, default=1.0)
    p.add_argument("--base-entropy", type=float, default=0.01)
    p.add_argument("--base-n-step", type=int, default=5)
    p.add_argument("--distribution", choices=["uniform", "fixed", "none"], default=None)
    args = p.parse_args()

    cfg = RLExpConfig(
        out_dir=args.out,
        instance_file=args.instance_file,
        instance_id=args.instance,
        method=args.method,
        sweep=args.sweep,
        seeds=tuple(args.seeds),
        timesteps=args.timesteps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        actor_lrs=tuple(args.actor_lrs),
        critic_lrs=tuple(args.critic_lrs),
        actor_hidden_values=tuple(args.actor_hidden),
        critic_hidden_values=tuple(args.critic_hidden),
        entropy_values=tuple(args.entropy_values),
        gamma_values=tuple(args.gamma_values),
        n_step_values=tuple(args.n_step_values),
        actor_lr=args.base_actor_lr,
        critic_lr=args.base_critic_lr,
        actor_hidden=args.base_actor_hidden,
        critic_hidden=args.base_critic_hidden,
        gamma=args.base_gamma,
        entropy_coef=args.base_entropy,
        n_step=args.base_n_step,
        delay_distribution=args.distribution,
    )

    if args.quick:
        cfg = replace(cfg, out_dir="Results_RL_quick", timesteps=40, eval_interval=20, eval_episodes=3, seeds=(0, 1))

    if args.list_instances:
        print(list_instance_text(load_instances(cfg.instance_file)))
        raise SystemExit(0)
    return cfg


if __name__ == "__main__":
    run_exp(parse_args())
