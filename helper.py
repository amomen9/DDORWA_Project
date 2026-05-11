"""Experiment helpers: multi-seed RL runs and CSV learning-curve plots."""
from __future__ import annotations
from dataclasses import asdict
import csv, os
import numpy as np
import matplotlib.pyplot as plt
from env import StochasticTSPEnv
from RL_policy_based import AgentConfig
from RL_trainer import TrainConfig, train_agent
from value_iteration import value_iteration


def train_rl_experiment(env_kwargs: dict, agent_cfg: AgentConfig, train_cfg: TrainConfig, seeds: list[int], csv_path: str) -> str:
    """Run one RL config across independent seeds; save all logs in one CSV."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rows = []
    for seed in seeds:
        env = StochasticTSPEnv(**env_kwargs, seed=seed)
        cfg = TrainConfig(**{**asdict(train_cfg), "seed": seed, "log_path": None, "model_path": None})
        _, logs = train_agent(env, agent_cfg, cfg)
        for r in logs:
            rows.append({"seed": seed, **asdict(agent_cfg), **r})
    keys = ["seed", "step"] + [k for k in sorted(set().union(*[r.keys() for r in rows])) if k not in {"seed", "step"}]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return csv_path


def load_and_plot_curves(csv_files: list[str], labels: list[str] | None = None, vi_return: float | None = None, out_path: str | None = None):
    """Each CSV is one curve. Plot mean across seeds with one-std variance band."""
    import pandas as pd

    plt.figure(figsize=(7, 4.5))
    labels = labels or [os.path.splitext(os.path.basename(p))[0] for p in csv_files]
    for path, label in zip(csv_files, labels):
        df = pd.read_csv(path)
        if df.empty:
            continue
        grouped = df.groupby("step")["mean_return"]
        x = grouped.mean().index.to_numpy(dtype=float)
        m = grouped.mean().to_numpy(dtype=float)
        sd = grouped.std(ddof=0).fillna(0.0).to_numpy(dtype=float)
        plt.plot(x, m, label=label)
        plt.fill_between(x, m - sd, m + sd, alpha=0.18)
    if vi_return is not None:
        plt.axhline(vi_return, linestyle="--", label="VI optimal expected return")
    plt.xlabel("Environment steps"); plt.ylabel("Evaluation return"); plt.legend(); plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True); plt.savefig(out_path, dpi=160)
    return plt.gcf()


def vi_benchmark(env_kwargs: dict) -> dict:
    env = StochasticTSPEnv(**env_kwargs, seed=0)
    return value_iteration(env)
