"""Generic RL training loop and learning-curve plotting.

Training budget is measured in environment steps.  Because one TSP episode is a
complete tour, the policy update is applied episode-by-episode after a tour
finishes.  In short: step-budgeted training, episode-based updates.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import csv, os
import numpy as np
import matplotlib.pyplot as plt
import torch
from env import StochasticTSPEnv
from RL_policy_based import PolicyBasedAgent, AgentConfig


@dataclass
class TrainConfig:
    timesteps: int = 2_000          # total env-step budget
    eval_interval: int = 250        # evaluate every this many env steps
    eval_episodes: int = 10         # set to 0 to train without learning-curve eval
    seed: int = 0
    log_path: str | None = None     # set None to avoid saving learning logs
    model_path: str | None = None


def set_seed(seed: int):
    np.random.seed(seed); torch.manual_seed(seed)


def evaluate(agent: PolicyBasedAgent, n_episodes: int = 10, seed: int = 0) -> dict:
    vals = [agent.run_episode(greedy=True, seed=seed + i)["return"] for i in range(n_episodes)]
    return {"mean_return": float(np.mean(vals)), "std_return": float(np.std(vals)), "mean_cost": float(-np.mean(vals))}


def train_agent(env: StochasticTSPEnv, agent_cfg: AgentConfig | None = None, train_cfg: TrainConfig | None = None) -> tuple[PolicyBasedAgent, list[dict]]:
    cfg = train_cfg or TrainConfig()
    set_seed(cfg.seed)
    agent = PolicyBasedAgent(env, agent_cfg)
    logs, steps = [], 0

    while steps < cfg.timesteps:
        traj = agent.run_episode(greedy=False)
        loss = agent.update(traj)
        steps += len(traj["rewards"])

        should_eval = cfg.eval_episodes > 0 and (steps >= cfg.eval_interval * (len(logs) + 1) or steps >= cfg.timesteps)
        if should_eval:
            ev = evaluate(agent, cfg.eval_episodes, seed=10_000 + cfg.seed + len(logs) * 100)
            logs.append({"step": int(steps), **ev, **loss, "episode_return": float(traj["return"])})

    if cfg.log_path and logs:
        save_logs(logs, cfg.log_path, {**asdict(cfg), **asdict(agent.cfg)})
    if cfg.model_path:
        os.makedirs(os.path.dirname(cfg.model_path) or ".", exist_ok=True)
        agent.save(cfg.model_path)
    return agent, logs


def save_logs(logs: list[dict], path: str, meta: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = sorted(set().union(*[r.keys() for r in logs])) if logs else ["step"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step"] + [k for k in keys if k != "step"])
        w.writeheader(); w.writerows(logs)


def plot_learning_curve(logs: list[dict], benchmark: float | None = None, out_path: str | None = None):
    x = [r["step"] for r in logs]; y = [r["mean_return"] for r in logs]
    plt.figure(figsize=(6, 4)); plt.plot(x, y, label="RL eval mean return")
    if benchmark is not None:
        plt.axhline(benchmark, linestyle="--", label="VI optimal expected return")
    plt.xlabel("Environment steps"); plt.ylabel("Return"); plt.legend(); plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True); plt.savefig(out_path, dpi=160)
    return plt.gcf()
