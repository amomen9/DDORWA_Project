"""Policy-gradient agents for stochastic TSP: REINFORCE, AC, and A2C."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from env import StochasticTSPEnv


def mlp(input_dim: int, hidden: tuple[int, ...], output_dim: int) -> nn.Sequential:
    layers, d = [], input_dim
    for h in hidden:
        layers += [nn.Linear(d, int(h)), nn.ReLU()]
        d = int(h)
    layers.append(nn.Linear(d, output_dim))
    return nn.Sequential(*layers)


@dataclass
class AgentConfig:
    method: str = "A2C"          # REINFORCE, AC, A2C
    actor_hidden: tuple[int, ...] = (32, 32)
    critic_hidden: tuple[int, ...] = (64, 64)
    actor_lr: float = 1e-3
    critic_lr: float = 3e-3
    gamma: float = 1.0
    entropy_coef: float = 0.01
    n_step: int = 5


class PolicyBasedAgent:
    def __init__(self, env: StochasticTSPEnv, config: AgentConfig | None = None):
        self.env = env
        self.cfg = config or AgentConfig()
        self.method = self.cfg.method.upper()
        self.actor = mlp(4, self.cfg.actor_hidden, env.n_actions)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic = None if self.method == "REINFORCE" else mlp(4, self.cfg.critic_hidden, 1)
        self.critic_opt = None if self.critic is None else torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

    def _masked_dist(self, obs: np.ndarray):
        x = torch.as_tensor(obs, dtype=torch.float32)
        logits = self.actor(x)
        mask = torch.as_tensor(self.env.valid_action_mask(), dtype=torch.bool)
        logits = logits.masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits), logits

    def act(self, obs: np.ndarray, greedy: bool = False):
        dist, logits = self._masked_dist(obs)
        action = int(torch.argmax(logits).item()) if greedy else int(dist.sample().item())
        return action, dist.log_prob(torch.tensor(action)), dist.entropy()

    def run_episode(self, greedy: bool = False, seed: int | None = None) -> dict:
        obs, _ = self.env.reset(seed)
        traj = {"states": [], "actions": [], "rewards": [], "log_probs": [], "entropies": [], "next_states": [], "dones": []}
        route, total_return, done = [0], 0.0, False
        while not done:
            action, logp, ent = self.act(obs, greedy=greedy)
            next_obs, reward, done, _, info = self.env.step(action)
            for k, v in zip(["states", "actions", "rewards", "log_probs", "entropies", "next_states", "dones"], [obs, action, float(reward), logp, ent, next_obs, done]):
                traj[k].append(v)
            obs, total_return = next_obs, total_return + float(reward)
            route.append(int(info.get("next_city", action + 1)))
        route.append(0)
        traj.update({"route": route, "return": total_return, "cost": -total_return, "done": done})
        return traj

    def _discounted_returns(self, rewards: list[float]) -> torch.Tensor:
        out, g = [], 0.0
        for r in reversed(rewards):
            g = float(r) + self.cfg.gamma * g
            out.append(g)
        return torch.tensor(list(reversed(out)), dtype=torch.float32)

    def _n_step_returns(self, rewards, next_states, dones) -> torch.Tensor:
        T = len(rewards)
        out = torch.zeros(T, dtype=torch.float32)
        with torch.no_grad():
            next_v = self.critic(torch.as_tensor(np.asarray(next_states), dtype=torch.float32)).squeeze(-1) if self.critic else torch.zeros(T)
        for t in range(T):
            g = 0.0
            for k in range(self.cfg.n_step):
                if t + k >= T:
                    break
                g += (self.cfg.gamma ** k) * float(rewards[t + k])
                if dones[t + k]:
                    break
            else:
                idx = min(t + self.cfg.n_step - 1, T - 1)
                g += (self.cfg.gamma ** self.cfg.n_step) * float(next_v[idx])
            out[t] = g
        return out

    def update(self, traj: dict) -> dict:
        states = torch.as_tensor(np.asarray(traj["states"]), dtype=torch.float32)
        actions = torch.as_tensor(traj["actions"], dtype=torch.long)
        old_logps = torch.stack(traj["log_probs"])
        entropy = torch.stack(traj["entropies"]).mean()
        if self.method == "REINFORCE":
            returns = self._discounted_returns(traj["rewards"])
            adv = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
            actor_loss = -(old_logps * adv.detach()).sum() - self.cfg.entropy_coef * entropy
            self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
            return {"actor_loss": float(actor_loss.detach()), "critic_loss": 0.0}

        target = self._discounted_returns(traj["rewards"]) if self.method == "AC" else self._n_step_returns(traj["rewards"], traj["next_states"], traj["dones"])
        values = self.critic(states).squeeze(-1)
        adv = target - values
        critic_loss = F.mse_loss(values, target)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        logits = self.actor(states)
        # Re-mask with recorded states by reconstructing mask from state is awkward; use sampled log_probs from rollout.
        actor_loss = -(old_logps * adv.detach()).sum() - self.cfg.entropy_coef * entropy
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
        return {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach())}

    def save(self, path: str) -> None:
        torch.save({"config": asdict(self.cfg), "actor": self.actor.state_dict(), "critic": None if self.critic is None else self.critic.state_dict()}, path)

    @classmethod
    def load(cls, path: str, env: StochasticTSPEnv) -> "PolicyBasedAgent":
        data = torch.load(path, map_location="cpu")
        agent = cls(env, AgentConfig(**data["config"]))
        agent.actor.load_state_dict(data["actor"])
        if agent.critic is not None and data.get("critic") is not None:
            agent.critic.load_state_dict(data["critic"])
        return agent
