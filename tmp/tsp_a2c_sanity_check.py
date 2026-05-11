import os
import sys

# Ensure project root is on sys.path even when running from ./tmp
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch

from Environment import TSPEnvironment
from TSP_DP_Agent import TSP_DP_Agent
from TSP_A2C_Agent import TSP_A2C_Agent
import functions as fn


class DummyCritic(torch.nn.Module):
    def __init__(self, values: list[float]):
        super().__init__()
        self._values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        vals = self._values[:batch]
        return vals.unsqueeze(-1)  # (batch, 1)


def unit_test_compute_returns_bootstrap_index() -> None:
    # Arrange: small episode
    gamma = 0.5
    tn_step = 2
    episode_length = 5

    rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
    dones = [False, False, False, False, False]

    # next_states shape matters only for batch dim; features can be anything
    next_states = [[0.0, 0.0, 0.0, 0.0] for _ in range(episode_length)]

    # Critic value V(s_{t}) we want to be unambiguous by index
    # v_s_next[i] corresponds to index i in next_states_t
    v_s_next = [10.0, 20.0, 30.0, 40.0, 50.0]

    # Use a real env just to satisfy agent construction; noise is zero anyway.
    duration_matrix = np.array(
        [
            [0, 1, 2, 3, 4],
            [1, 0, 1, 2, 3],
            [2, 1, 0, 1, 2],
            [3, 2, 1, 0, 1],
            [4, 3, 2, 1, 0],
        ],
        dtype=float,
    )
    env = TSPEnvironment(
        duration_matrix=duration_matrix,
        potential_uncertainty_matrix=np.zeros_like(duration_matrix),
        uncertain_routes=None,
        uncertainty_scale=0.0,
        uncertainty_symmetric=True,
        initialize_dp_table=False,
        initialize_noise=False,
        seed=123,
    )

    agent = TSP_A2C_Agent(env=env, gamma=gamma, TN_step=tn_step)

    # Override critic with deterministic dummy
    agent.critic = DummyCritic(v_s_next)
    # compute_returns uses agent.critic_optimizer only in update(), not here.

    # Act
    q_hat = agent.compute_returns(rewards, next_states, dones).detach().cpu().numpy().tolist()

    # Assert expected bootstrap index:
    # For tn_step=2, the correct bootstrap state for t is s_{t+TN_step} which corresponds
    # to next_states_t[t+TN_step-1] because next_states_t[t] = s_{t+1}.
    # So boot index = t + 1.
    expected = []
    for t in range(episode_length):
        # Monte-carlo portion: rewards[t] + gamma*rewards[t+1] (since tn_step=2 and no dones)
        # then bootstrap: gamma^2 * V(next_states_t[t+1])
        if t + tn_step - 1 >= episode_length - 1:
            # In this test, for t=4 there is no full bootstrap path; compute_returns
            # still runs the inner loop then hits "break" condition on episode_length.
            # We'll let the agent's logic define expected in that edge case by computing it directly.
            pass
        ret = 0.0
        # sum k=0..TN_step-1 but clamp by episode_length
        for k in range(tn_step):
            if t + k >= episode_length:
                break
            ret += (gamma ** k) * rewards[t + k]
        else:
            boot_idx = min(t + tn_step - 1, episode_length - 1)
            ret += (gamma ** tn_step) * v_s_next[boot_idx]
        expected.append(ret)

    # Numeric compare
    for i, (got, exp) in enumerate(zip(q_hat, expected)):
        if not np.isclose(got, exp, atol=1e-6):
            raise AssertionError(f"compute_returns mismatch at t={i}: got={got} expected={exp}")

    print("[unit_test] compute_returns bootstrap-index test: PASSED")


def run_small_deterministic_end_to_end() -> None:
    # Use a deterministic env (potential_uncertainty_matrix = 0 => effective noise = 0).
    duration_matrix = np.array(
        [
            [0, 2, 9, 10, 7],
            [2, 0, 6, 4, 3],
            [9, 6, 0, 8, 5],
            [10, 4, 8, 0, 6],
            [7, 3, 5, 6, 0],
        ],
        dtype=float,
    )

    env = TSPEnvironment(
        duration_matrix=duration_matrix,
        potential_uncertainty_matrix=np.zeros_like(duration_matrix),
        uncertain_routes=None,
        uncertainty_scale=0.0,
        uncertainty_symmetric=True,
        initialize_dp_table=False,
        initialize_noise=False,
        seed=777,
    )

    dp_agent = TSP_DP_Agent(env=env, scenario_choice="deterministic")
    dp_cost, dp_tours = dp_agent.solve(method="bottom_up", max_optimal_tours=10)
    print(f"[det_check] DP deterministic optimal cost = {dp_cost}")

    # Training: moderate budget to see whether it actually reaches the DP optimum.
    n_timesteps = 20000
    eval_interval = 250
    max_episode_length = env.n + 1

    # average_over_repetitions (in this codebase) expects a module-level `env`
    # variable inside functions.py. For this deterministic sanity-check script,
    # wire it in explicitly.
    fn.env = env

    # For reward sign: env.step reward = -stochastic_duration_matrix edge_cost,
    # so total episode return is -total tour cost.
    actor_lr = 4e-4
    critic_lr = 1e-2
    gamma = 0.99

    for TN_step in [1, 10]:
        print(f"[det_check] Running A2C with TN_step={TN_step}...")
        learning_curve, learning_curve_std, timesteps = fn.average_over_repetitions(
            method="a2c",
            n_repetitions=1,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            max_episode_length=max_episode_length,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            actor_hidden_nn=np.array([64, 64], dtype=np.int32),
            critic_hidden_nn=np.array([128, 128], dtype=np.int32),
            base_seed=42,
            plot_smoothing_window=None,
            return_raw=False,
            TN_step=TN_step,
        )

        last_return = float(learning_curve[-1])
        last_cost = -last_return
        print(f"[det_check] TN_step={TN_step} last eval mean return = {last_return}, cost = {last_cost}")
        print(f"[det_check] TN_step={TN_step} cost gap to DP optimum = {last_cost - float(dp_cost)}")


if __name__ == "__main__":
    unit_test_compute_returns_bootstrap_index()
    run_small_deterministic_end_to_end()
