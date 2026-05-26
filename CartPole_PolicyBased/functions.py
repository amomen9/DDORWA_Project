import os
import time
import time as _time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import Manager

import matplotlib.pyplot as plt
import matplotlib.pyplot as visplt
import numpy as np
import torch
import torch.nn as nn

import Environment as environ
from A2C import A2C_Agent, run_a2c
from Library.Helper_math import smooth
from Library.Helper_progress_bar import _create_step_progress_bar
from Library.Library_plotting import LearningCurvePlot


# Begin Class CartPoleAgentPlot ##############################################################
class CartPoleAgentPlot:
    """Class for plotting CartPole agent behavior during training."""

    def __init__(self, env, title=None, curve_plot=False, animation_plot=False):
        self.env = env
        if curve_plot:
            self.fig, self.ax = visplt.subplots()
            self.ax.set_xlim(-2.4, 2.4)
            self.ax.set_ylim(-0.5, 0.5)
            self.ax.set_xlabel("Cart Position")
            self.ax.set_ylabel("Pole Angle (radians)")
            visplt.rcParams["figure.figsize"] = (8, 6)
            visplt.rcParams["animation.embed_limit"] = (1000 * 1000) * 10 * 10
            visplt.rc("font", size=14)
            visplt.rc("axes", labelsize=14, titlesize=14)
            visplt.rc("legend", fontsize=14)
            visplt.rc("xtick", labelsize=10)
            visplt.rc("ytick", labelsize=10)
            visplt.rc("animation", html="jshtml")
            if title is not None:
                self.ax.set_title(title)

    def add_episode(self, obs_history, label=None, ls="solid"):
        """Plot one episode trajectory."""
        cart_positions = [obs[0] for obs in obs_history]
        pole_angles = [obs[2] for obs in obs_history]
        if label is not None:
            self.ax.plot(cart_positions, pole_angles, label=label, ls=ls)
        else:
            self.ax.plot(cart_positions, pole_angles, ls=ls)

    def plot_environment(self, env, figsize=(5, 4)):
        visplt.figure(figsize=figsize)
        img = env.render()
        visplt.imshow(img)
        visplt.axis("off")
        return img

    def update_scene(self, num, frames, patch):
        patch.set_data(frames[num])
        return patch,

    def plot_animation(self, frames, repeat=False, interval=40):
        fig = visplt.figure()
        patch = visplt.imshow(frames[0])
        visplt.axis("off")
        visplt.tight_layout(pad=0)

        pause_sec = interval / 1000.0
        visplt.ion()
        try:
            while True:
                for frame in frames:
                    if not visplt.fignum_exists(fig.number):
                        print(f"\nNumber of frames: {len(frames)}")
                        return fig
                    patch.set_data(frame)
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
                    visplt.pause(pause_sec)
                if not repeat:
                    break
        finally:
            visplt.ioff()

        self._last_anim = fig
        print(f"Number of frames: {len(frames)}")
        return fig

    @staticmethod
    def _resolve_action(policy, obs):
        """Resolve either a callable policy or a torch module into an action."""
        if isinstance(policy, nn.Module):
            with torch.no_grad():
                state = torch.as_tensor(obs, dtype=torch.float32)
                logit = policy(state)
                prob = torch.sigmoid(logit).item()
            return int(prob >= 0.5)

        action = policy(obs)
        if isinstance(action, tuple):
            action = action[0]
        if torch.is_tensor(action):
            action = action.item()
        return int(action)

    def test_one_episode(self, env, policy=None):
        """Test one episode of the environment with the given policy."""
        if policy is None:
            policy = test_policy
        if not callable(policy):
            raise TypeError("policy must be callable")

        frames = []
        obs = env.obs
        while True:
            frames.append(env.render())
            action = self._resolve_action(policy, obs)
            obs, reward, done, truncated, info = env.step(action)
            if done or truncated:
                break
        env.close()
        return self.plot_animation(frames), len(frames)


# End Class CartPoleAgentPlot ##############################################################


def test_policy(obs):
    """Simple heuristic CartPole policy."""
    angle = obs[2]
    return 0 if angle < 0 else 1


# End test policy definition ##############################################################


################[ Value_NN (Critic) ]################
class Value_NN(nn.Module):
    """State-value critic V_phi(s), or Q-value critic Q_phi(s) when used per-action."""

    def __init__(self, nn_hidden_layer_widths=np.array([64, 64]), output_size=1):
        super().__init__()
        hidden_widths = np.asarray(nn_hidden_layer_widths, dtype=np.int32).tolist()
        if len(hidden_widths) == 0:
            raise ValueError("nn_hidden_layer_widths must contain at least one hidden-layer width")

        layers = []
        input_size = 4
        for width in hidden_widths:
            layers.append(nn.Linear(input_size, int(width)))
            layers.append(nn.ReLU())
            input_size = int(width)
        layers.append(nn.Linear(input_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)


#########################################################


################[ Policy_NN Class              ]################
class Policy_NN(nn.Module):
    def __init__(self, nn_hidden_layer_widths=np.array([5])):
        super().__init__()
        hidden_widths = np.asarray(nn_hidden_layer_widths, dtype=np.int32).tolist()
        if len(hidden_widths) == 0:
            raise ValueError("nn_hidden_layer_widths must contain at least one hidden-layer width")

        layers = []
        input_layer_size = 4
        for width in hidden_widths:
            layers.append(nn.Linear(input_layer_size, int(width)))
            layers.append(nn.ReLU())
            input_layer_size = int(width)
        layers.append(nn.Linear(input_layer_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)


####################################################################


def _build_a2c_jobs(*, algo_config, n_repetitions, n_timesteps, eval_interval,
                    max_episode_length, base_seed):
    """Build the A2C setting list from a configuration dictionary."""
    cfg = algo_config or {}
    gammas = np.atleast_1d(np.asarray(cfg.get("gamma", np.array([0.99])), dtype=np.float32))
    actor_learning_rates = np.atleast_1d(np.asarray(cfg.get("actor_lr", np.array([0.001])), dtype=np.float32))
    actor_hidden = cfg.get("actor_hidden_nn", [[64, 64]])
    if isinstance(actor_hidden, np.ndarray) and actor_hidden.ndim == 1:
        actor_architectures = [np.asarray(actor_hidden, dtype=np.int32)]
    elif isinstance(actor_hidden, list) and len(actor_hidden) > 0 and not isinstance(actor_hidden[0], (list, np.ndarray)):
        actor_architectures = [np.asarray(actor_hidden, dtype=np.int32)]
    else:
        actor_architectures = [np.asarray(arch, dtype=np.int32) for arch in actor_hidden]

    critic_learning_rates = np.atleast_1d(np.asarray(cfg.get("critic_lr", np.array([0.001])), dtype=np.float32))
    critic_hidden = cfg.get("critic_hidden_nn", [[64, 64]])
    if isinstance(critic_hidden, np.ndarray) and critic_hidden.ndim == 1:
        critic_architectures = [np.asarray(critic_hidden, dtype=np.int32)]
    elif isinstance(critic_hidden, list) and len(critic_hidden) > 0 and not isinstance(critic_hidden[0], (list, np.ndarray)):
        critic_architectures = [np.asarray(critic_hidden, dtype=np.int32)]
    else:
        critic_architectures = [np.asarray(arch, dtype=np.int32) for arch in critic_hidden]

    tn_steps = np.atleast_1d(np.asarray(cfg.get("TN_step", np.array([10])), dtype=np.int32))
    full_episode_updates_sweep = np.atleast_1d(np.asarray(cfg.get("FULL_EPISODE_UPDATES", np.array([True]))))

    setting_jobs = []
    for gamma_val in gammas:
        gamma_val = float(gamma_val)
        for actor_nn in actor_architectures:
            for actor_lr_val in actor_learning_rates:
                actor_lr_val = float(actor_lr_val)
                for critic_nn in critic_architectures:
                    for critic_lr_val in critic_learning_rates:
                        critic_lr_val = float(critic_lr_val)
                        for tn_step in tn_steps:
                            tn_step = int(tn_step)
                            for full_ep_val in full_episode_updates_sweep:
                                full_ep_bool = bool(full_ep_val)
                                curve_label = (
                                    f"A2C, gamma={gamma_val:g}, actor_lr={actor_lr_val:g}, "
                                    f"critic_lr={critic_lr_val:g}, full_ep={full_ep_bool}, TN={tn_step}"
                                )
                                setting_jobs.append({
                                    "curve_label": curve_label,
                                    "kwargs": dict(
                                        policy_based_method="a2c",
                                        n_repetitions=n_repetitions,
                                        n_timesteps=n_timesteps,
                                        eval_interval=eval_interval,
                                        max_episode_length=max_episode_length,
                                        actor_lr=actor_lr_val,
                                        critic_lr=critic_lr_val,
                                        gamma=gamma_val,
                                        actor_hidden_nn=actor_nn,
                                        critic_hidden_nn=critic_nn,
                                        TN_step=tn_step,
                                        full_episode_updates=full_ep_bool,
                                        base_seed=base_seed,
                                    ),
                                    "hyperparams": {
                                        "n_repetitions": n_repetitions,
                                        "n_timesteps": n_timesteps,
                                        "eval_interval": eval_interval,
                                        "max_episode_length": max_episode_length,
                                        "actor_lr": actor_lr_val,
                                        "critic_lr": critic_lr_val,
                                        "gamma": gamma_val,
                                        "actor_hidden_nn": str(actor_nn.tolist()),
                                        "critic_hidden_nn": str(critic_nn.tolist()),
                                        "TN_step": tn_step,
                                        "FULL_EPISODE_UPDATES": full_ep_bool,
                                    },
                                })
    return setting_jobs


# ── Helper functions ─────────────────────────────────────────────────────────

def _apply_optional_smoothing(learning_curve, plot_smoothing_window):
    if plot_smoothing_window is None:
        return learning_curve
    max_window = len(learning_curve) if len(learning_curve) % 2 == 1 else len(learning_curve) - 1
    window = min(int(plot_smoothing_window), max_window)
    if window >= 3:
        return smooth(learning_curve, window)
    return learning_curve


def _load_benchmark_curve(
    benchmark_curve,
    project_eval_interval,
    project_n_timesteps,
    benchmark_eval_interval=250,
    episode_return_column="Episode_Return",
):
    benchmark_files = {
        1: os.path.join("Baseline data", "BaselineDataCartPole_run1.csv"),
        2: os.path.join("Baseline data", "BaselineDataCartPole_run2.csv"),
    }
    if benchmark_curve not in benchmark_files:
        raise ValueError("benchmark_curve must be 1 or 2.")

    data = np.genfromtxt(benchmark_files[benchmark_curve], delimiter=",", names=True)
    if data.dtype.names is None or episode_return_column not in data.dtype.names:
        raise ValueError(
            f"Selected benchmark file does not contain requested column '{episode_return_column}'."
        )

    env_steps = np.atleast_1d(np.asarray(data["env_step"], dtype=np.float32))
    returns = np.atleast_1d(np.asarray(data[episode_return_column], dtype=np.float32))

    if env_steps.size == 0 or returns.size == 0:
        raise ValueError("Selected benchmark file has no usable data.")

    valid_rows = np.isfinite(env_steps) & np.isfinite(returns)
    env_steps = env_steps[valid_rows]
    returns = returns[valid_rows]

    if env_steps.size == 0:
        raise ValueError("Selected benchmark file contains only invalid rows.")

    sort_idx = np.argsort(env_steps)
    env_steps = env_steps[sort_idx]
    returns = returns[sort_idx]

    if project_eval_interval != benchmark_eval_interval and env_steps.size >= 2:
        normalized_steps = np.arange(
            env_steps[0],
            env_steps[-1] + project_eval_interval,
            project_eval_interval,
            dtype=np.float32,
        )
        normalized_steps = normalized_steps[normalized_steps <= env_steps[-1]]
        returns = np.interp(normalized_steps, env_steps, returns).astype(np.float32)
        env_steps = normalized_steps

    in_horizon = env_steps <= float(project_n_timesteps)
    if not np.any(in_horizon):
        print(
            f"[benchmark] No benchmark points fall within project_n_timesteps={project_n_timesteps}; "
            "using the full benchmark curve instead."
        )
        return env_steps.astype(np.int32), returns

    env_steps = env_steps[in_horizon]
    returns = returns[in_horizon]
    return env_steps.astype(np.int32), returns


def average_over_repetitions(
    method,
    n_repetitions,
    n_timesteps,
    eval_interval,
    max_episode_length,
    actor_lr,
    gamma,
    actor_hidden_nn=np.array([16, 16]),
    critic_hidden_nn=np.array([64, 64]),
    critic_lr=0.001,
    base_seed=42,
    plot_smoothing_window=None,
    return_raw=False,
):
    """Run ``n_repetitions`` of A2C and return curve statistics."""

    if str(method).upper() != "A2C":
        raise ValueError("This trimmed CartPole project only supports A2C.")

    returns_over_repetitions = []
    timesteps = None

    cpu_count = os.cpu_count() or 1
    unused_cores = max(0, int(os.environ.get("MIN_UNUSED_CPU_CORES", 2)))
    available_workers = max(1, cpu_count - unused_cores)
    parallel_workers = max(1, min(n_repetitions, available_workers))
    use_parallel = parallel_workers > 1 and n_repetitions > 1

    if use_parallel:
        manager = Manager()
        step_counters = [manager.Value("i", 0) for _ in range(n_repetitions)]
        try:
            with ProcessPoolExecutor(max_workers=parallel_workers) as executor:
                future_to_rep = {}
                for rep in range(n_repetitions):
                    run_seed = base_seed + rep
                    future = executor.submit(
                        _run_single_repetition,
                        policy_based_method="a2c",
                        actor_hidden_nn=actor_hidden_nn,
                        critic_hidden_nn=critic_hidden_nn,
                        actor_lr=actor_lr,
                        critic_lr=critic_lr,
                        gamma=gamma,
                        max_episode_length=max_episode_length,
                        n_timesteps=n_timesteps,
                        eval_interval=eval_interval,
                        run_seed=run_seed,
                        rep_index=rep,
                        n_repetitions=n_repetitions,
                        enable_progress_bar=False,
                        shared_step_counter=step_counters[rep],
                    )
                    future_to_rep[future] = rep

                pbars = [
                    _create_step_progress_bar(
                        total=n_timesteps,
                        desc=f"A2C Rep {rep + 1}/{n_repetitions}",
                        position=rep,
                        leave=False,
                    )
                    for rep in range(n_repetitions)
                ]

                done_futures = set()
                try:
                    while len(done_futures) < n_repetitions:
                        for rep in range(n_repetitions):
                            current = step_counters[rep].value
                            delta = current - pbars[rep].n
                            if delta > 0:
                                pbars[rep].update(delta)

                        for future in list(future_to_rep):
                            if future not in done_futures and future.done():
                                done_futures.add(future)
                                rep = future_to_rep[future]
                                rep_returns, rep_timesteps = future.result()
                                returns_over_repetitions.append(np.asarray(rep_returns, dtype=np.float32))
                                if timesteps is None:
                                    timesteps = np.asarray(rep_timesteps, dtype=np.int32)
                                remaining = n_timesteps - pbars[rep].n
                                if remaining > 0:
                                    pbars[rep].update(remaining)

                        _time.sleep(0.25)
                finally:
                    for pb in pbars:
                        pb.close()
                    print()
        finally:
            manager.shutdown()
    else:
        for rep in range(n_repetitions):
            run_seed = base_seed + rep
            rep_returns, rep_timesteps = _run_single_repetition(
                policy_based_method="a2c",
                actor_hidden_nn=actor_hidden_nn,
                critic_hidden_nn=critic_hidden_nn,
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                gamma=gamma,
                max_episode_length=max_episode_length,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                run_seed=run_seed,
                rep_index=rep,
                n_repetitions=n_repetitions,
                enable_progress_bar=True,
            )
            returns_over_repetitions.append(np.asarray(rep_returns, dtype=np.float32))
            if timesteps is None:
                timesteps = np.asarray(rep_timesteps, dtype=np.int32)

    min_length = min(len(rep_returns) for rep_returns in returns_over_repetitions)
    returns_over_repetitions = [
        np.asarray(rep_returns[:min_length], dtype=np.float32)
        for rep_returns in returns_over_repetitions
    ]
    if timesteps is not None:
        timesteps = np.asarray(timesteps[:min_length], dtype=np.int32)

    all_returns = np.array(returns_over_repetitions)
    learning_curve = np.mean(all_returns, axis=0)
    learning_curve_std = (
        np.std(all_returns, axis=0, ddof=1)
        if all_returns.shape[0] > 1
        else np.zeros_like(learning_curve)
    )
    learning_curve = _apply_optional_smoothing(learning_curve, plot_smoothing_window)
    learning_curve_std = _apply_optional_smoothing(learning_curve_std, plot_smoothing_window)

    if return_raw:
        raw_returns = np.asarray(returns_over_repetitions, dtype=np.float32)
        return learning_curve, learning_curve_std, timesteps, raw_returns
    return learning_curve, learning_curve_std, timesteps


def _run_single_repetition(
    policy_based_method,
    actor_hidden_nn,
    critic_hidden_nn=np.array([64, 64]),
    actor_lr=0.001,
    critic_lr=0.001,
    gamma=0.99,
    max_episode_length=500,
    n_timesteps=1000000,
    eval_interval=250,
    run_seed=42,
    rep_index=0,
    n_repetitions=1,
    enable_progress_bar=True,
    shared_step_counter=None,
    n_agent_state_elements=4,
    n_actions=2,
    TN_step=10,
):
    """Run one A2C training repetition (pickle-safe for ProcessPoolExecutor)."""

    if str(policy_based_method).lower() != "a2c":
        raise ValueError("This trimmed CartPole project only supports A2C.")

    torch.manual_seed(run_seed)

    agent = A2C_Agent(
        critic_lr=critic_lr,
        critic_hidden_nn=critic_hidden_nn,
        TN_step=TN_step,
        n_actions=n_actions,
        n_agent_state_elements=n_agent_state_elements,
        actor_hidden_nn=actor_hidden_nn,
        actor_lr=actor_lr,
        gamma=gamma,
    )
    env = environ.CartPoleEnvironment(
        max_episode_length=max_episode_length,
        render_mode="rgb_array",
    )
    rep_returns, rep_timesteps = run_a2c(
        agent,
        env,
        n_timesteps=n_timesteps,
        eval_interval=eval_interval,
        truncation_step=max_episode_length,
        enable_progress_bar=enable_progress_bar,
        progress_bar_desc=f"A2C Rep {rep_index + 1}/{n_repetitions}",
        progress_bar_position=rep_index if enable_progress_bar else None,
        shared_step_counter=shared_step_counter,
    )
    return rep_returns, rep_timesteps
