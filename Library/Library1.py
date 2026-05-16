"""
library.py - Utility functions for TSP Dynamic Programming solver.
"""
import numpy as np
import random
import itertools
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.pyplot as visplt
import matplotlib.animation
import torch
import torch.nn as nn

import os
import time
import time as _time
from datetime import datetime
from typing import cast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
import copy


def stochasticity_distribution_sampler(lower_bound=0, upper_bound = 1, distribution_type="uniform", seed=None):
    """Sample a value based on the given stochasticity distribution."""
    
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    if distribution_type == "uniform":
        return random.uniform(lower_bound, upper_bound)
    elif distribution_type == "normal":
        mean = (lower_bound + upper_bound) / 2
        stddev = (upper_bound - lower_bound) / 4  # 95% of values within bounds
        sample = random.gauss(mean, stddev)
        return max(lower_bound, min(sample, upper_bound))  # Clamp to bounds
    else:
        raise ValueError(f"Unsupported distribution type: {distribution_type}")
    


def generate_random_duration_matrix(n, min_durn=1, max_durn=100, symmetric=True, seed=None):
    """Generate a random duration matrix for n cities."""
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    duration_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = int(
                stochasticity_distribution_sampler(
                    lower_bound=min_durn,
                    upper_bound=max_durn + 1,
                    distribution_type="uniform",
                )
            )
            duration_matrix[i][j] = d
            if symmetric:
                duration_matrix[j][i] = d
            else:
                duration_matrix[j][i] = int(
                    stochasticity_distribution_sampler(
                        lower_bound=min_durn,
                        upper_bound=max_durn + 1,
                        distribution_type="uniform",
                    )
                )
    return duration_matrix


def generate_random_potential_uncertainty_matrix(
    duration_matrix,
    min_uncertainty=0.0,
    max_uncertainty=10.0,
    uncertainty_scale = 1.0,
    uncertainty_symmetric=False,
    seed=None
    ):
    """Generate a random uncertainty matrix for n cities."""
    n = len(duration_matrix)
    min_element = np.min(duration_matrix)
    max_element = np.max(duration_matrix)
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()
        
    unc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = stochasticity_distribution_sampler(
                lower_bound=min_element,
                upper_bound=max_element,
                distribution_type="uniform",
            ) * uncertainty_scale
            u = round(u, 2)  # Round to 2 decimal places for cleaner output
            if u < min_uncertainty:
                u = min_uncertainty
            elif u > max_uncertainty:
                u = max_uncertainty
            unc_matrix[i][j] = u
            if uncertainty_symmetric:
                unc_matrix[j][i] = u
            else:
                u = stochasticity_distribution_sampler(
                    lower_bound=min_element,
                    upper_bound=max_element,
                    distribution_type="uniform",
                ) * uncertainty_scale
                u = round(u, 2)  # Round to 2 decimal places for cleaner output
                if u < min_uncertainty:
                    u = min_uncertainty
                elif u > max_uncertainty:
                    u = max_uncertainty
                unc_matrix[j][i] = u
                
    return unc_matrix


def generate_dynamic_noise_matrix(
    potential_uncertainty_matrix,
    min_uncertainty=0.0,
    max_uncertainty=10.0,
    uncertainty_symmetric=False,
    seed=None,
):
    """Generate a random noise matrix for n cities.

    Noise for element (i,j) is sampled uniformly from [0, potential_uncertainty_matrix[i][j]]
    and then clamped to [min_uncertainty, max_uncertainty].
    """
    n = len(potential_uncertainty_matrix)
    if seed is not None:
        random.seed(seed)
    else:
        random.seed()

    unc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = stochasticity_distribution_sampler(
                lower_bound=0,
                upper_bound=potential_uncertainty_matrix[i][j],
                distribution_type="uniform",
            )
            u = round(u, 2)  # Round to 2 decimal places for cleaner output
            if u < min_uncertainty:
                u = min_uncertainty
            elif u > max_uncertainty:
                u = max_uncertainty
            unc_matrix[i][j] = u

            if uncertainty_symmetric:
                unc_matrix[j][i] = u
            else:
                u = stochasticity_distribution_sampler(
                    lower_bound=0,
                    upper_bound=potential_uncertainty_matrix[j][i],
                    distribution_type="uniform",
                )
                u = round(u, 2)  # Round to 2 decimal places for cleaner output
                if u < min_uncertainty:
                    u = min_uncertainty
                elif u > max_uncertainty:
                    u = max_uncertainty
                unc_matrix[j][i] = u

    return unc_matrix



def format_tour(tour):
    """Format a tour as '1→2→3→...→1' (1-indexed display)."""
    return "→".join(str(city + 1) for city in tour)


def tour_cost(duration_matrix, tour):
    """Calculate total cost of a tour."""
    return sum(duration_matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


def subsets_of_size(n, size):
    """Generate all subset codes for subsets of {1,...,n-1} with given number of elements.

    Each subset is encoded as an integer where 2**j is added for each city j in the subset.
    City 0 is never included (it is the depot).
    """
    for combo in itertools.combinations(range(1, n), size):
        subset_cities_code = 0
        for c in combo:
            subset_cities_code += 2**c
        yield subset_cities_code


def print_duration_matrix(duration_matrix):
    """Pretty-print a duration matrix with row/column headers (1-indexed)."""
    n = len(duration_matrix)
    header = "     " + "".join(f"{j + 1:>6}" for j in range(n))
    print(header)
    print("     " + "-" * (6 * n))
    for i in range(n):
        row = f"{i + 1:>3} |" + "".join(f"{duration_matrix[i][j]:>6}" for j in range(n))
        print(row)



# ------------------------------------------------------------------
# DP memory estimation helpers (moved from TSP_DP_Agent.py)
# ------------------------------------------------------------------

@staticmethod
def dp_memory_estimation(n, method="bottom_up"):
    """Estimate the RAM needed for the Held-Karp DP tables.

    Parameters
    ----------
    n : int
        Number of cities.
    method : str
        '"bottom_up"' or '"top_down"'.

    Returns
    -------
    dict
        '{"bytes": int, "MB": float, "GB": float}'
    """
    if n <= 2:
        total = 0
    elif method == "bottom_up":
        n_subset_count = 2**n
        # Outer list: 56-byte header + 8 bytes per pointer
        outer_list = 56 + n_subset_count * 8
        # Each inner list: 56-byte header + n * 8-byte pointers
        inner_lists = n_subset_count * (56 + n * 8)
        # Unique float objects stored in valid (S, l) cells:
        #   sum_{k=1}^{n-1} k * C(n-1, k) = (n-1) * 2^{n-2}
        num_floats = (n - 1) * 2**(n - 2)
        float_objects = num_floats * 28  # CPython float is 28 bytes
        total = outer_list + inner_lists + float_objects
    elif method == "top_down":
        # Number of DP states:
        #   i=0: 2^{n-1} subsets; i=j (j>=1): 2^{n-2} subsets each
        #   total = 2^{n-1} + (n-1)*2^{n-2} = (n+1)*2^{n-2}
        num_states = (n + 1) * 2**(n - 2)
        # memo dict – key: (int,int) tuple ~72 B, value: float 28 B,
        #              dict-entry overhead ~52 B
        memo_per = 72 + 28 + 52
        # choices dict – key: same tuple, value: small list ~64 B,
        #                dict-entry overhead ~52 B
        choices_per = 72 + 64 + 52
        total = num_states * (memo_per + choices_per)
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "bytes": total,
        "MB": round(total / (1024**2), 2),
        "GB": round(total / (1024**3), 4),
    }

@staticmethod
def get_free_os_memory_bytes() -> int:
    """Best-effort free available RAM in bytes.

    Prefer psutil.virtual_memory().available when available.
    Fallback to Windows GlobalMemoryStatusEx via ctypes.
    """
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        pass

    # Windows fallback
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return int(stat.ullAvailPhys)
    except Exception:
        # Unknown free memory
        return 0

@staticmethod
def should_skip_dp_due_to_memory(n: int, total_dp_runs: int, method: str = "bottom_up") -> tuple[bool, int, int]:
    """Return (skip, needed_bytes, free_bytes)."""
    free_bytes = get_free_os_memory_bytes()
    per_run = dp_memory_estimation(n, method=method).get("bytes", 0)
    needed_bytes = int(per_run) * int(max(1, total_dp_runs))
    skip = free_bytes > 0 and needed_bytes > free_bytes
    return skip, needed_bytes, free_bytes





# Begin Class TSPAgentPlot ##############################################################
class TSPAgentPlot:
    ''' Class for plotting TSP agent behavior during training '''
    def __init__(self, env, title=None, curve_plot=False, animation_plot=False):
        self.env = env
        if curve_plot:
            self.fig,self.ax = visplt.subplots()
            ###### Setting plot parameters for better visualization
            self.ax.set_xlim(-2.4,2.4)
            self.ax.set_ylim(-0.5,0.5)
            self.ax.set_xlabel('Cart Position')
            self.ax.set_ylabel('Pole Angle (radians)')      
            visplt.rcParams['figure.figsize'] = (8,6) # set default figure size
            visplt.rcParams['animation.embed_limit'] = (1000*1000)*10*10  # 100 MB
            mpl.rcParamsDefault.update(visplt.rcParams)
            visplt.rc('font', size=14)
            visplt.rc('axes', labelsize=14, titlesize=14)
            visplt.rc('legend', fontsize=14)
            visplt.rc('xtick', labelsize=10)
            visplt.rc('ytick', labelsize=10)
            visplt.rc('animation', html='jshtml')
        ##################################################################################################################
            if title is not None:
                self.ax.set_title(title)
    
    def add_episode(self,obs_history,label=None, ls="solid"):
        ''' obs_history: list of observations during episode (list of 4D vectors) '''
        cart_positions = [obs[0] for obs in obs_history]
        pole_angles = [obs[2] for obs in obs_history]
        if label is not None:
            self.ax.plot(cart_positions,pole_angles,label=label, ls=ls)
        else:
            self.ax.plot(cart_positions,pole_angles, ls=ls)


    def plot_environment(self, env, figsize=(5, 4)):
        visplt.figure(figsize=figsize)
        img = env.render()
        visplt.imshow(img)
        visplt.axis("off")
        return img

    # extra code – this cell displays an animation of one episode

    def update_scene(self, num, frames, patch):
        patch.set_data(frames[num])
        return patch,

    def plot_animation(self, frames, repeat=False, interval=40):
        fig = visplt.figure()
        patch = visplt.imshow(frames[0])
        visplt.axis('off')
        visplt.tight_layout(pad=0)

        # Use interactive-mode frame stepping instead of FuncAnimation so that
        # every single frame is guaranteed to be drawn on all backends (TkAgg
        # on Windows drops frames when timer-driven redraws can't keep up).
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

        self._last_anim = fig          # keep figure alive
        print(f"Number of frames: {len(frames)}")
        return fig



    @staticmethod
    def _resolve_action(policy, obs):
        # Support passing a torch.nn.Module directly as policy.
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



# End Class TSPAgentPlot ##############################################################

# Example test policy: move left if pole angle is negative, right if pole angle is positive (this is a very simple heuristic that can solve the TSP environment to some extent, but is not optimal).
@staticmethod
def test_policy(obs):
    angle = obs[2]
    return 0 if angle < 0 else 1
# End test policy definition ##############################################################

################[ Value_NN (Critic) ]################
class Value_NN(nn.Module):      # This is neural network for the critic (Values NN), which can be used as either a state-value critic V_phi(s) or an action-value critic Q_phi(s) depending on the output size and how it's trained.
    """State-value critic V_phi(s), or Q-value critic Q_phi(s) when used per-action."""
    def __init__(self, nn_hidden_layer_widths=np.array([64, 64]), output_size=1):
        super().__init__()
        hidden_widths = np.asarray(nn_hidden_layer_widths, dtype=np.int32).tolist()
        if len(hidden_widths) == 0:
            raise ValueError("nn_hidden_layer_widths must contain at least one hidden-layer width")

        layers = []
        input_size = 4  # TSP state dimension
        for width in hidden_widths:
            layers.append(nn.Linear(input_size, int(width)))
            layers.append(nn.ReLU())
            input_size = int(width)
        layers.append(nn.Linear(input_size, output_size))   # Output layer: 1 for V_phi(s), 2 for Q_phi(s) with two actions
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)
#########################################################

################[ Policy_NN Class              ]################
class Policy_NN(nn.Module):
    def __init__(self, nn_hidden_layer_widths=np.array([5]), output_size=1):     # output_size: 1 for binary (Bernoulli) actions, n_actions for categorical TSP next-city selection.
        super().__init__()
        hidden_widths = np.asarray(nn_hidden_layer_widths, dtype=np.int32).tolist()
        if len(hidden_widths) == 0:
            raise ValueError("nn_hidden_layer_widths must contain at least one hidden-layer width")

        layers = []
        input_layer_size = 4  # input layer size (state dimension). Is always 4 for TSP, but we keep it here for generality and readability.
        for width in hidden_widths:
            layers.append(nn.Linear(input_layer_size, int(width)))
            layers.append(nn.ReLU())
            input_layer_size = int(width)
        layers.append(nn.Linear(input_layer_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)
####################################################################




# ── 1-D proximity clustering for k_order_aggregation_methods ─────────────────

def data_cluster(input_data, number_of_clusters, cluster_choice):
    """Cluster a 1-D set of n_repetitions values by proximity and return the
    rep_numbers (indices into ``input_data``) of the chosen cluster.

    The clustering algorithm is the natural-breaks split: sort the values, then
    cut the sorted sequence at the (number_of_clusters - 1) largest consecutive
    gaps. The resulting clusters are contiguous in value and already sorted by
    value (smallest cluster first, largest last).

    Parameters
    ----------
    input_data : sequence of float, length n_repetitions
        Ordered (by rep_number) per-repetition values to cluster.
    number_of_clusters : int
        Number of clusters. Must satisfy 1 <= number_of_clusters <= n_repetitions.
    cluster_choice : {"min", "max", "median"}
        "min" returns the smallest-values cluster, "max" the largest, "median"
        the middle (index ``len(clusters)//2``) cluster.

    Returns
    -------
    np.ndarray
        Sorted array of rep_numbers belonging to the chosen cluster.
    """
    arr = np.asarray(input_data, dtype=np.float64)
    n = int(arr.size)
    if not (1 <= int(number_of_clusters) <= n):
        raise ValueError(
            f"number_of_clusters must satisfy 1 <= k <= n_repetitions={n}, got {number_of_clusters}"
        )
    if cluster_choice not in ("min", "max", "median"):
        raise ValueError(
            f"cluster_choice must be one of 'min', 'max', 'median'; got {cluster_choice!r}"
        )
    k = int(number_of_clusters)

    sort_idx = np.argsort(arr, kind="stable")
    sorted_vals = arr[sort_idx]

    if k == 1:
        groups_sorted = [sort_idx]
    elif k == n:
        groups_sorted = [np.array([i], dtype=np.int64) for i in sort_idx]
    else:
        gaps = np.diff(sorted_vals)
        # (k-1) largest gaps mark the split positions; sort ascending so np.split slices left→right.
        split_positions = np.sort(np.argpartition(gaps, -(k - 1))[-(k - 1):]) + 1
        groups_sorted = np.split(sort_idx, split_positions)

    if cluster_choice == "min":
        chosen = groups_sorted[0]
    elif cluster_choice == "max":
        chosen = groups_sorted[-1]
    else:  # "median"
        chosen = groups_sorted[len(groups_sorted) // 2]
    return np.sort(np.asarray(chosen, dtype=np.int64))


def _expand_k_order_configs(k_order_cfg, raw_returns, timesteps, n_repetitions):
    """Expand ``k_order_aggregation_methods`` into a list of plot-curve configs.

    Returns
    -------
    list of (label_suffix: str, rep_indices: np.ndarray)
        Each entry produces one curve: mean over ``raw_returns[rep_indices, :]``.
        ``label_suffix`` is "" when this is the default plain-mean fallback so
        callers can preserve the original (no-suffix) curve label.

    Falls back to a single (",", arange(n)) entry when:
      - k_order_cfg is not a dict, OR
      - raw_returns is None/empty (no per-rep data available), OR
      - the cartesian expansion produces no valid curves.
    """
    default = [("", np.arange(int(n_repetitions), dtype=np.int64))]

    if not isinstance(k_order_cfg, dict):
        return default
    if raw_returns is None:
        return default
    raw = np.asarray(raw_returns, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != n_repetitions or raw.shape[1] == 0:
        return default

    def _as_list(v):
        if isinstance(v, (list, tuple, np.ndarray)):
            return list(v)
        return [v]

    # legend_parameters mirrors the algo-config legend pattern:
    # {key: [label_prefix, show_flag]}. Missing keys fall back to hardcoded
    # defaults so older configs without a legend block still produce labels.
    raw_legend = k_order_cfg.get("legend_parameters")
    legend = raw_legend if isinstance(raw_legend, dict) else {}
    _DEFAULT_LEGEND = {
        "inclusion_or_exclusion_mode": ("", True),
        "ordering_timesteps": ("@", True),
        "mean": ("mean", True),
        "k_order_max": ("k_order_max=", True),
        "k_order_min": ("k_order_min=", True),
        "k_order_median": ("k_order_median=", True),
        "k_order_cluster": ("cluster k=", True),
    }

    def _legend_for(key):
        entry = legend.get(key)
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            return str(entry[0]), bool(entry[1])
        return _DEFAULT_LEGEND.get(key, ("", False))

    def _fmt_val(v):
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, float):
            return f"{v:g}"
        return str(v)

    def _build_suffix(method_key, *, k=None, cluster_choice=None, ot=None, mode=None):
        parts: list[str] = []
        m_label, m_show = _legend_for(method_key)
        if m_show:
            if method_key == "mean":
                parts.append(m_label)
            elif method_key == "k_order_cluster":
                val = f"{_fmt_val(k)}-{cluster_choice}" if cluster_choice is not None else _fmt_val(k)
                parts.append(f"{m_label}{val}")
            else:
                parts.append(f"{m_label}{_fmt_val(k)}")
        if ot is not None:
            ot_label, ot_show = _legend_for("ordering_timesteps")
            if ot_show:
                parts.append(f"{ot_label}{_fmt_val(float(ot))}")
        if mode is not None:
            mode_label, mode_show = _legend_for("inclusion_or_exclusion_mode")
            if mode_show:
                parts.append(f"{mode_label}{mode[:3]}")
        return ", ".join(parts) if parts else method_key

    enabled_vals = _as_list(k_order_cfg.get("enabled", [True]))
    # Cartesian over enabled: False entries skip; we just need at least one True to do any work.
    if not any(bool(v) for v in enabled_vals):
        return default
    # Number of True entries in `enabled` (cartesian dimension multiplier).
    n_enabled_true = sum(1 for v in enabled_vals if bool(v))

    inc_exc_modes = [m for m in _as_list(k_order_cfg.get("inclusion_or_exclusion_mode", ["inclusion"]))
                     if m in ("inclusion", "exclusion")]
    if not inc_exc_modes:
        inc_exc_modes = ["inclusion"]

    ts_arr = np.asarray(timesteps, dtype=np.float64)

    # ``ordering_timesteps`` accepts the sentinel string "n_timesteps" (or an
    # empty list, which defaults to ["n_timesteps"]) to mean the final eval
    # point - i.e. rank reps by their value at the end of training.
    ordering_ts_raw = _as_list(k_order_cfg.get("ordering_timesteps", []))
    if not ordering_ts_raw:
        ordering_ts_raw = ["n_timesteps"]

    def _resolve_ordering_ts(v):
        if isinstance(v, str) and v.strip().lower() == "n_timesteps":
            return float(ts_arr[-1]) if ts_arr.size > 0 else 0.0
        return float(v)

    ordering_ts = [_resolve_ordering_ts(t) for t in ordering_ts_raw]

    def _find_ts_idx(ot):
        if ts_arr.size == 0:
            return 0
        return int(np.argmin(np.abs(ts_arr - float(ot))))

    def _apply_inc_exc(rep_idx, mode):
        if mode == "exclusion":
            keep = np.setdiff1d(np.arange(n_repetitions, dtype=np.int64), np.asarray(rep_idx, dtype=np.int64))
            return keep
        return np.asarray(rep_idx, dtype=np.int64)

    results = []

    # `mean` sub-method: plain mean over all reps; ignores ordering_timesteps and inclusion/exclusion.
    mean_enabled = any(bool(v) for v in _as_list(k_order_cfg.get("mean", [False])))
    if mean_enabled:
        mean_suffix = _build_suffix("mean") or "mean"
        for _ in range(n_enabled_true):
            results.append((mean_suffix, np.arange(n_repetitions, dtype=np.int64)))

    # k_order_max / k_order_min / k_order_median
    rank_methods = [
        ("k_order_max", "max"),
        ("k_order_min", "min"),
        ("k_order_median", "median"),
    ]
    for cfg_key, op in rank_methods:
        method_cfg = k_order_cfg.get(cfg_key)
        if not (isinstance(method_cfg, (list, tuple)) and len(method_cfg) == 2):
            continue
        m_enabled_list, k_list = method_cfg
        m_enabled_list = _as_list(m_enabled_list)
        k_list = _as_list(k_list)
        n_m_true = sum(1 for v in m_enabled_list if bool(v))
        if n_m_true == 0:
            continue
        for ot in ordering_ts:
            t_idx = _find_ts_idx(ot)
            values_at_t = raw[:, t_idx]
            order_asc = np.argsort(values_at_t, kind="stable")
            for k in k_list:
                k_int = int(k)
                if k_int < 1 or k_int > n_repetitions:
                    continue
                if op == "max":
                    selected = order_asc[-k_int:]
                elif op == "min":
                    selected = order_asc[:k_int]
                else:  # median: k middle reps centered on the median rank
                    mid = n_repetitions // 2
                    half = k_int // 2
                    lo = max(0, mid - half)
                    hi = lo + k_int
                    if hi > n_repetitions:
                        hi = n_repetitions
                        lo = hi - k_int
                    selected = order_asc[lo:hi]
                selected = np.sort(np.asarray(selected, dtype=np.int64))
                for mode in inc_exc_modes:
                    final_idx = _apply_inc_exc(selected, mode)
                    if final_idx.size == 0:
                        continue
                    label = _build_suffix(cfg_key, k=k_int, ot=ot, mode=mode)
                    for _ in range(n_enabled_true * n_m_true):
                        results.append((label, final_idx))

    # k_order_cluster: (enabled_list, [(num_clusters_list, cluster_choice_or_list), ...])
    cluster_cfg = k_order_cfg.get("k_order_cluster")
    if isinstance(cluster_cfg, (list, tuple)) and len(cluster_cfg) == 2:
        c_enabled_list, pairs_list = cluster_cfg
        c_enabled_list = _as_list(c_enabled_list)
        n_c_true = sum(1 for v in c_enabled_list if bool(v))
        if n_c_true > 0 and isinstance(pairs_list, (list, tuple)):
            for ot in ordering_ts:
                t_idx = _find_ts_idx(ot)
                values_at_t = raw[:, t_idx]
                for pair in pairs_list:
                    if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                        continue
                    k_list, choice_list = pair
                    k_list = _as_list(k_list)
                    choice_list = _as_list(choice_list)
                    for k in k_list:
                        try:
                            k_int = int(k)
                        except (TypeError, ValueError):
                            continue
                        for choice in choice_list:
                            try:
                                selected = data_cluster(values_at_t, k_int, str(choice))
                            except Exception as exc:
                                print(f"[k_order_cluster] skipping (k={k_int}, choice={choice!r}) @{ot:g}: {exc}")
                                continue
                            for mode in inc_exc_modes:
                                final_idx = _apply_inc_exc(selected, mode)
                                if final_idx.size == 0:
                                    continue
                                label = _build_suffix(
                                    "k_order_cluster",
                                    k=k_int,
                                    cluster_choice=str(choice),
                                    ot=ot,
                                    mode=mode,
                                )
                                for _ in range(n_enabled_true * n_c_true):
                                    results.append((label, final_idx))

    return results if results else default


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run_selected_experiments(
    experiments,    # list of algorithm names to run, e.g. ["REINFORCE", "AC", "A2C", "SAC", "PPO", "DQN"]. Case-insensitive. Must be one of these six.
    *,
    global_config=None,
    reinforce_config=None,
    ac_config=None,
    a2c_config=None,
    sac_config=None,
    ppo_config=None,
    dqn_config=None,
):
    """Orchestrate training, data loading, and plotting for all selected experiments.

    Parameters
    ----------
    experiments : list[str]
        Algorithm names to run. Supported: "REINFORCE", "AC", "A2C", "SAC", "DQN".
    global_config : dict
        Global/shared parameters (benchmark, plotting, environment, seed).
    reinforce_config : dict or None
        REINFORCE-specific hyperparameters. Required when "REINFORCE" in experiments.
    ac_config : dict or None
        AC-specific hyperparameters. Required when "AC" in experiments.
    a2c_config : dict or None
        A2C-specific hyperparameters. Required when "A2C" in experiments.
    sac_config : dict or None
        SAC-specific hyperparameters. Required when "SAC" in experiments.
    ppo_config : dict or None
        PPO-specific hyperparameters. Required when "PPO" in experiments.
    dqn_config : dict or None
        DQN-specific hyperparameters. Required when "DQN" in experiments.
    """
    # ── Unpack global config ──
    gc = global_config or {}
    env = gc.get("Environment", None)
    benchmark_curve = gc.get("benchmark_curve", 1)
    benchmark_name = gc.get("benchmark_name", "Baseline")
    n_repetitions = int(gc.get("n_repetitions", 5))
    plot_smoothing_window = gc.get("plot_smoothing_window", np.array([1]))
    curve_confidence_interval = gc.get("curve_confidence_interval", 0.6)
    curve_shaded_area_opacity = gc.get("curve_shaded_area_opacity", 0.05)
    plot_trim_margin = float(gc.get("plot_trim_margin", 5.0))
    use_existing_disk_data = gc.get("use_existing_disk_data", True)
    format_sheets = bool(gc.get("format_sheets", False))
    formatted_sheets = bool(gc.get("formatted_sheets", False))
    n_timesteps = int(gc.get("n_timesteps", 100000))
    eval_interval = int(gc.get("eval_interval", 250))
    max_episode_length = int(gc.get("max_episode_length", 500))
    base_seed = int(gc.get("base_seed", 42))
    curve_plot = gc.get("curve_plot", False)
    animation_plot = gc.get("animation_plot", False)
    # Controls whether the plot window is shown *and* whether plt.show blocks execution.
    # Requirement: the block value must be the value of "show_curve_plots".
    show_curve_plots = bool(gc.get("show_curve_plots", curve_plot))
    raw_optimal_plot_value = gc.get("TSP_Optimal_Cost", 0.0)
    optimal_plot_value = None if raw_optimal_plot_value is None else float(raw_optimal_plot_value)
    k_order_aggregation_methods = gc.get("k_order_aggregation_methods", None)

    if env is None:
        print("Env is None")
        raise ValueError("Environment must be provided either as a parameter or via global_config['env'] and cannot be None.")
    
    
    assert env is not None, "Environment must be provided either as a parameter or via global_config['env']"

    # Local import to avoid circular dependency (Helper -> Library -> Helper).
    from .Helper1 import _apply_optional_smoothing

    # All learning curves are plotted in *return space* (the natural RL sign):
    # rewards are negative for TSP cost-minimization (reward = -d_ij), so
    # returns and the TSP "optimum" line are negative as well. Positive returns
    # would only show up for genuinely-maximization environments (e.g. CartPole).
    # `optimal_plot_value` is the positive DP optimum cost; the optimum return is
    # its negation, i.e. -optimal_plot_value.
    optimum_return = None if optimal_plot_value is None else -float(optimal_plot_value)

    # Optional: use one of the trained algorithms' output curve as the benchmark
    # instead of reading from the BaselineDataTSP_runN.csv files. When set, the
    # named algorithm is force-included in `experiments` (so its results are
    # available to use as benchmark), and CSV benchmark loading is skipped.
    baseline_model = gc.get("baseline_model", None)
    baseline_algo_upper = str(baseline_model).upper() if baseline_model else None
    if baseline_algo_upper is not None:
        already_listed = {str(e).upper() for e in experiments}
        if baseline_algo_upper not in already_listed:
            experiments = list(experiments) + [baseline_algo_upper]

    start_time = time.perf_counter()
    start_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"Policy-based experiment started at: {start_human}\n")
    with open("output.log", "w", encoding="utf-8") as f:
        f.write(f"Start the process at: {start_human}\n")
    print(f"Included experiments: {', '.join(experiments)}\n")

    # Mean stochastic duration matrix across repetitions and policy-based algos.
    # Note: stochastic_duration_matrix depends only on (duration_matrix, uncertainty, run_seed),
    # not on the specific policy method. So averaging over algos adds no extra variation
    # beyond averaging over the n_repetitions different reseed_noise seeds.
    stochastic_duration_matrix_mean = None
    policy_algos = {str(e).upper() for e in experiments if str(e).upper() in {"REINFORCE", "AC", "A2C", "SAC", "PPO"}}
    if policy_algos and hasattr(env, "reseed_noise") and hasattr(env, "stochastic_duration_matrix"):
        acc = None
        for rep in range(n_repetitions):
            run_seed = base_seed + rep
            env.reseed_noise(run_seed)
            mat = np.asarray(env.stochastic_duration_matrix, dtype=np.float32)
            if acc is None:
                acc = np.zeros_like(mat, dtype=np.float64)
            acc += mat.astype(np.float64)
        stochastic_duration_matrix_mean = (acc / float(n_repetitions)).astype(np.float32)

    from .Helper1 import (
        _build_a2c_jobs,
        _build_ac_jobs,
        _build_algo_filename,
        _build_dqn_jobs,
        _build_ppo_jobs,
        _build_reinforce_jobs,
        _build_sac_jobs,
        _load_all_excel_curves,
        _load_results_from_excel,
        _run_pending_parallel,
        save_algorithm_workbook,
    )

    # ── Validate parameters ──
    curve_confidence_interval = float(curve_confidence_interval)
    if curve_confidence_interval < 0.0 or curve_confidence_interval >= 1.0:
        raise ValueError("curve_confidence_interval must be in [0, 1).")
    shade_ci = curve_confidence_interval > 0.0
    curve_ci_alpha = 1.0 - curve_confidence_interval if shade_ci else None
    curve_shaded_area_opacity = float(curve_shaded_area_opacity)

    plot_smoothing_windows = np.atleast_1d(np.asarray(plot_smoothing_window, dtype=np.int32))
    if plot_smoothing_windows.size < 1:
        raise ValueError("plot_smoothing_window must contain at least one value.")

    # ── Build setting jobs for each selected algorithm (grouped by algo) ──
    algo_jobs = {}  # algo_upper -> list of setting_jobs
    algo_configs_map = {
        "REINFORCE": reinforce_config,
        "AC": ac_config,
        "A2C": a2c_config,
        "SAC": sac_config,
        "PPO": ppo_config,
        "DQN": dqn_config,
    }
    all_setting_jobs = []
    for algo in experiments:
        algo_upper = algo.upper()
        jobs = []
        if algo_upper == "REINFORCE":
            if reinforce_config is None:
                raise ValueError("reinforce_config dict is required when REINFORCE is included.")
            jobs = _build_reinforce_jobs(
                algo_config=reinforce_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "AC":
            if ac_config is None:
                raise ValueError("ac_config dict is required when AC is included.")
            jobs = _build_ac_jobs(
                algo_config=ac_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "A2C":
            if a2c_config is None:
                raise ValueError("a2c_config dict is required when A2C is included.")
            jobs = _build_a2c_jobs(
                algo_config=a2c_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "SAC":
            if sac_config is None:
                raise ValueError("sac_config dict is required when SAC is included.")
            jobs = _build_sac_jobs(
                algo_config=sac_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "PPO":
            if ppo_config is None:
                raise ValueError("ppo_config dict is required when PPO is included.")
            jobs = _build_ppo_jobs(
                algo_config=ppo_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        elif algo_upper == "DQN":
            if dqn_config is None:
                raise ValueError("dqn_config dict is required when DQN is included.")
            jobs = _build_dqn_jobs(
                dqn_config=dqn_config,
                n_repetitions=n_repetitions,
                n_timesteps=n_timesteps,
                eval_interval=eval_interval,
                max_episode_length=max_episode_length,
                base_seed=base_seed,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo}")
        algo_jobs[algo_upper] = jobs
        all_setting_jobs.extend(jobs)

    # ── Load benchmark ──
    # When `baseline_model` is set, the baseline curve is taken from that
    # algorithm's training result later (after the experiments run); skip
    # the CSV path here and defer benchmark resolution.
    if baseline_algo_upper is None:
        benchmark_steps, benchmark_returns_raw = _load_benchmark_curve(
            benchmark_curve=benchmark_curve,
            project_eval_interval=eval_interval,
            project_n_timesteps=n_timesteps,
            episode_return_column="Episode_Return",
        )
    else:
        benchmark_steps, benchmark_returns_raw = None, None
        # Default the benchmark legend label to the source algorithm if the
        # caller didn't override `benchmark_name` themselves.
        if "benchmark_name" not in gc:
            benchmark_name = f"{baseline_algo_upper} baseline"

    # ── Prepare one plot per smoothing window ──
    title_tag = " + ".join(experiments)

    n_cities = getattr(env, "n_cities", None)
    if n_cities is None:
        n_cities = getattr(env, "n", None)
    if n_cities is None:
        raise AttributeError("Environment must expose 'n_cities' (or 'n') for plot titles.")
    n_cities = int(n_cities)

    plot_configs = []
    for window in plot_smoothing_windows:
        window = int(window)
        is_not_smoothed = window <= 1
        if benchmark_returns_raw is not None:
            benchmark_values = np.asarray(benchmark_returns_raw, dtype=np.float32)
            benchmark_returns = _apply_optional_smoothing(benchmark_values, window)
            if optimum_return is not None:
                # Benchmark cannot exceed the optimum return (best attainable).
                benchmark_returns = np.minimum(benchmark_returns, float(optimum_return))
            pc_benchmark_steps = benchmark_steps
        else:
            benchmark_returns = None
            pc_benchmark_steps = None
        if is_not_smoothed:
            plot_obj = LearningCurvePlot(title=f"{title_tag} for {n_cities} cities - not smoothed plot")
        else:
            plot_obj = LearningCurvePlot(title=f"{title_tag} for {n_cities} cities - smoothed plot")
        plot_configs.append({
            "window": window,
            "is_not_smoothed": is_not_smoothed,
            "plot": plot_obj,
            "benchmark_steps": pc_benchmark_steps,
            "benchmark_returns": benchmark_returns,
            # Tracks ONLY the curves (no optimum-line). Used for margin computation.
            "y_max": float("-inf"),
            "y_min": float("inf"),
        })

    # ── Load existing results or run experiments (per algorithm) ──
    data_sheets_dir = "data sheets"
    os.makedirs(data_sheets_dir, exist_ok=True)

    setting_results: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * len(all_setting_jobs)
    algo_filenames = {}    # algo_upper -> base_filename
    algo_job_offsets = {}  # algo_upper -> start index in all_setting_jobs
    pending_settings = []  # (global_idx, job) - need to be computed
    algos_needing_save = set()

    # ── Pass 1: load from disk, collect and logically append what still needs running ──
    offset = 0
    for algo_upper, jobs in algo_jobs.items():
        algo_job_offsets[algo_upper] = offset
        n_jobs = len(jobs)
        cfg = algo_configs_map[algo_upper]
        base_filename = _build_algo_filename(algo_upper, cfg, n_repetitions, n_timesteps, eval_interval)
        algo_filenames[algo_upper] = base_filename
        excel_path = os.path.join(data_sheets_dir, f"{base_filename}.xlsx")

        if use_existing_disk_data and os.path.isfile(excel_path):
            try:
                algo_results, _mismatches = _load_results_from_excel(
                    excel_path,
                    cfg,
                    global_config=gc,
                    formatted_sheets=formatted_sheets,
                )
            except Exception as exc:
                print(f"[{algo_upper}] Existing Excel data is incompatible. Re-running from scratch. Reason: {exc}")
                algo_results = []
                _mismatches = {}

            if algo_results:
                print(f"[{algo_upper}] Loaded {len(algo_results)} matching setting(s) from: {excel_path}")
                loaded_count = min(len(algo_results), n_jobs)
                for i, entry in enumerate(algo_results[:loaded_count]):
                    setting_results[offset + i] = (
                        entry["learning_curve"],
                        entry["learning_curve_std"],
                        entry["timesteps"],
                    )
                    jobs[i]["curve_label"] = entry["curve_label"]
                if len(algo_results) > n_jobs:
                    print(
                        f"[{algo_upper}] Ignoring {len(algo_results) - n_jobs} extra matching sheet(s) "
                        f"because only {n_jobs} job(s) are configured."
                    )
                if len(algo_results) < n_jobs:
                    print(f"[{algo_upper}] Only {len(algo_results)}/{n_jobs} sheets matched. "
                          f"Running remaining {n_jobs - len(algo_results)} from scratch.")
                    for i in range(len(algo_results), n_jobs):
                        pending_settings.append((offset + i, jobs[i]))
                    algos_needing_save.add(algo_upper)
            else:
                mismatch_str = ""
                if _mismatches:
                    parts = []
                    for param, (sheet_val, cfg_val) in _mismatches.items():
                        cfg_display = (
                            str(list(cfg_val)) if isinstance(cfg_val, (list, np.ndarray))
                            else str(cfg_val)
                        )
                        parts.append(f"{param} (Disk data: {sheet_val}, Config: {cfg_display})")
                    mismatch_str = "  Mismatch reason(s): " + "; ".join(parts)
                print(f"[{algo_upper}] No matching sheets found in Excel. Re-running from scratch.{mismatch_str}")
                for i, job in enumerate(jobs):
                    pending_settings.append((offset + i, job))
                algos_needing_save.add(algo_upper)
        else:
            print(f"[{algo_upper}] Running experiments from scratch.\n")
            for i, job in enumerate(jobs):
                pending_settings.append((offset + i, job))
            algos_needing_save.add(algo_upper)

        offset += n_jobs

    # ── Pass 2: run all pending settings (not found in disk data) in one parallel pool ──
    if pending_settings:
        cpu_count = os.cpu_count() or 1
        available_workers = max(
            1,
            cpu_count - max(0, int(os.environ.get("MIN_UNUSED_CPU_CORES", 2))),
        )
        total_tasks = len(pending_settings) * n_repetitions
        max_workers = min(total_tasks, available_workers)
        print(f"CPU cores available: {cpu_count}. "
              f"Total tasks: {total_tasks} "
              f"({len(pending_settings)} setting(s) × {n_repetitions} rep(s)). "
              f"Parallel workers: {max_workers}.\n")
        for global_idx, job in pending_settings:
            print(f"Setting {global_idx + 1}/{len(all_setting_jobs)}: {job['curve_label']}")
        print()
        _run_pending_parallel(
            env=env,
            pending_settings=pending_settings,
            n_repetitions=n_repetitions,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            max_episode_length=max_episode_length,
            base_seed=base_seed,
            setting_results=setting_results,
        )

    # ── Pass 3: save newly computed results per algo to excel files, algo_upper: algorithm name uppercased ──
    # Append any newly completed settings to the existing workbook using the
    # shared workbook formatting rules. Existing sheets are preserved and
    # matching signatures are skipped.
    for algo_upper in algos_needing_save:
        jobs = algo_jobs[algo_upper]
        off = algo_job_offsets[algo_upper]
        cfg = algo_configs_map[algo_upper]
        base_filename = algo_filenames[algo_upper]
        algo_results_to_save = [setting_results[off + i] for i in range(len(jobs))]
        if any(r is not None for r in algo_results_to_save):
            save_algorithm_workbook(
                data_sheets_dir,
                base_filename,
                algo_upper,
                jobs,
                algo_results_to_save,
                global_config=gc,
                algo_config=cfg,
                format_sheets=format_sheets,
            )

    # ── Resolve baseline curve from a trained algorithm if requested ──
    # When `baseline_model` is set, take the first setting's mean curve of the
    # named algorithm and use it as the benchmark in every smoothing-window plot.
    if baseline_algo_upper is not None and baseline_algo_upper in algo_jobs:
        off = algo_job_offsets.get(baseline_algo_upper, 0)
        baseline_result = setting_results[off] if off < len(setting_results) else None
        if baseline_result is not None:
            # Disk/older code may store (mean, std, timesteps), while newer runs
            # may also include raw per-repetition returns as a 4th element.
            lc_mean_baseline, _lc_std_baseline, ts_baseline = baseline_result[:3]
            benchmark_steps = np.asarray(ts_baseline, dtype=np.int32)
            benchmark_returns_raw = np.asarray(lc_mean_baseline, dtype=np.float32)
            for pc in plot_configs:
                smoothed = _apply_optional_smoothing(benchmark_returns_raw, int(pc["window"]))
                if optimum_return is not None:
                    smoothed = np.minimum(smoothed, float(optimum_return))
                pc["benchmark_steps"] = benchmark_steps
                pc["benchmark_returns"] = smoothed

    # Collect all generated filenames for this run (used to skip in extra-curve loading)
    current_basenames = set(f"{fn}.xlsx" for fn in algo_filenames.values())

    # ── Also load all OTHER Excel files from the "data sheets" directory ──
    # Only files whose algo prefix (first word of filename) matches a selected
    # algorithm are loaded - this enforces include_<algo>_in_training = False.
    extra_curves = []
    if use_existing_disk_data:
        algo_configs = {k: v for k, v in algo_configs_map.items() if v is not None}
        all_disk_curves = _load_all_excel_curves(
            data_sheets_dir,
            algo_configs,
            global_config=gc,
            formatted_sheets=formatted_sheets,
        )
        for curve_info in all_disk_curves:
            if curve_info["source_file"] in current_basenames:
                continue  # skip - already handled above
            source_algo = os.path.splitext(curve_info["source_file"])[0].upper()
            if source_algo not in algo_jobs:
                continue  # include_<algo>_in_training is False - skip
            extra_curves.append(curve_info)
        if extra_curves:
            counts = Counter(c["source_file"] for c in extra_curves)
            for fname, n in sorted(counts.items()):
                print(f"Loaded {n} additional curve(s) from '{fname}' Excel file in '{data_sheets_dir}'.")


    def _emit_curves_for_setting(
        *,
        lc_mean_fallback,
        lc_std_fallback,
        raw_returns,
        timesteps,
        base_label,
        n_for_ci_fallback,
        curve_ls="solid",
    ):
        """Expand one source curve (one setting result or one extra-curve) into
        one or more aggregated plot curves per ``k_order_aggregation_methods``
        and draw each on every smoothing-window subplot.

        ``n_for_ci_fallback`` may be ``None`` (older Excel files without per-rep
        column data), in which case CI shading is skipped for the fallback curve.
        For computed k-order curves the CI sample size is the size of the
        selected rep-set itself.
        """
        from scipy.stats import t as t_dist
        
        configs = _expand_k_order_configs(
            k_order_aggregation_methods, raw_returns, timesteps, n_repetitions
        )
        raw_arr = np.asarray(raw_returns, dtype=np.float32) if raw_returns is not None else None
        for suffix, rep_idx in configs:
            if suffix == "":
                lc_raw = np.asarray(lc_mean_fallback, dtype=np.float32)
                lc_std_raw = np.asarray(lc_std_fallback, dtype=np.float32)
                n_for_ci = n_for_ci_fallback
                label = base_label
            else:
                sel = raw_arr[np.asarray(rep_idx, dtype=np.int64), :]
                lc_raw = np.mean(sel, axis=0).astype(np.float32)
                if sel.shape[0] > 1:
                    lc_std_raw = np.std(sel, axis=0, ddof=1).astype(np.float32)
                else:
                    lc_std_raw = np.zeros_like(lc_raw, dtype=np.float32)
                n_for_ci = int(sel.shape[0])
                label = f"{base_label} | {suffix}"
            for pc in plot_configs:
                window = int(pc["window"])
                timesteps_arr = cast(np.ndarray, np.array(timesteps, dtype=np.int32, copy=False))
                lc_w = cast(np.ndarray, np.array(_apply_optional_smoothing(lc_raw, window), dtype=np.float32, copy=False))
                lc_std_w = cast(np.ndarray, np.array(_apply_optional_smoothing(lc_std_raw, window), dtype=np.float32, copy=False))
                # Plot raw returns (negative for TSP). Cap above by the optimum
                # return so the curve never claims to exceed the best attainable.
                if optimum_return is None:
                    plot_values = lc_w
                else:
                    plot_values = np.minimum(lc_w, float(optimum_return))
                plot_obj = pc["plot"]
                plot_obj.add_curve(timesteps_arr.tolist(), plot_values.tolist(), label=label, ls=curve_ls)
                if plot_values.size:
                    pc["y_max"] = max(pc["y_max"], float(np.max(plot_values)))
                    pc["y_min"] = min(pc["y_min"], float(np.min(plot_values)))
                if shade_ci and n_for_ci is not None:
                    plot_obj.add_shaded_ci(
                        timesteps_arr.tolist(), plot_values.tolist(), lc_std_w.tolist(), n=int(n_for_ci),
                        alpha=curve_ci_alpha, fill_opacity=curve_shaded_area_opacity,
                        y_lower_cap=None,
                        y_upper_cap=(
                            None
                            if optimum_return is None
                            else float(optimum_return)
                        ),
                    )

    # ── 1. Plot current experiment settings across all smoothing windows ──
    for idx, job in enumerate(all_setting_jobs):
        res = setting_results[idx]
        lc_raw, lc_std_raw, timesteps = res[:3]
        raw_returns_for_idx = res[3] if isinstance(res, tuple) and len(res) >= 4 else None
        _emit_curves_for_setting(
            lc_mean_fallback=lc_raw,
            lc_std_fallback=lc_std_raw,
            raw_returns=raw_returns_for_idx,
            timesteps=timesteps,
            base_label=job["curve_label"],
            n_for_ci_fallback=n_repetitions,
            curve_ls="solid",
        )

    # ── 2. Plot extra curves from other Excel files ──
    for curve_info in extra_curves:
        _emit_curves_for_setting(
            lc_mean_fallback=curve_info["learning_curve"],
            lc_std_fallback=curve_info["learning_curve_std"],
            raw_returns=curve_info.get("raw_returns"),
            timesteps=curve_info["timesteps"],
            base_label=curve_info["curve_label"],
            n_for_ci_fallback=int(curve_info["n_repetitions"]) if "n_repetitions" in curve_info else None,
            curve_ls="solid",
        )

    # ── Add benchmark + optimum to each plot ──
    for pc in plot_configs:
        plot_obj = pc["plot"]
        if pc.get("benchmark_steps") is not None and pc.get("benchmark_returns") is not None:
            benchmark_steps_arr = cast(np.ndarray, np.array(pc["benchmark_steps"], dtype=np.int32, copy=False))
            benchmark_returns_arr = cast(np.ndarray, np.array(pc["benchmark_returns"], dtype=np.float32, copy=False))
            plot_obj.ax.plot(
                benchmark_steps_arr.tolist(), benchmark_returns_arr.tolist(),
                label=benchmark_name, ls=":", c="gray",
            )
            # Benchmark curve is drawn for reference, but must not affect the
            # trimming range (y_min/y_max) used for the y-axis limits.
        if optimum_return is not None:
            plot_obj.add_hline(optimum_return, label="TSP optimum")
            x_left = float(plot_obj.ax.get_xlim()[0])
            plot_obj.ax.text(
                x_left,
                optimum_return,
                f"TSP optimum: {optimum_return:g}",
                va="top",
                ha="left",
                fontsize=8,
                color="k",
            )
        else:
            # No horizontal line, but keep legend entry.
            plot_obj.ax.plot([], [], label="Memory Insufficient", ls="--", c="k")

    ##############
    # Legend headroom calculation was moved from here to lower lines
    ##############
    opt = optimum_return

    for pc in plot_configs:
        y_min_curves = float(pc.get("y_min", float("inf")))
        y_max_curves = float(pc.get("y_max", float("-inf")))

        # Spec-aligned trimming:
        # - Below baseline uses the least of (TSP optimum, curves' min)
        # - Above baseline uses the most of (TSP optimum, curves' max)
        # - Margin size is computed from curves-only range: (max(curves)-min(curves))/plot_trim_margin
        if np.isfinite(y_min_curves) and np.isfinite(y_max_curves) and y_max_curves >= y_min_curves:
            if opt is not None:
                # "least value" baseline for the lower trim
                least_value = min(opt, y_min_curves)
                # "maximum" baseline for the upper trim
                most_value = max(opt, y_max_curves)
            else:
                least_value = y_min_curves
                most_value = y_max_curves

            # margin = ((max(data)-min(data)) / plot_trim_margin)
            # where data range spans curves and (optionally) the optimum line.
            y_range_data = max(most_value - least_value, 0.0)
            margin = y_range_data / max(plot_trim_margin, 1e-12)

            expected_legend_entries = len(all_setting_jobs) + len(extra_curves) + 2
            legend_headroom = expected_legend_entries * (most_value-least_value)/6 #max(33, 30 + 7.5 * expected_legend_entries)
            # Preserve the project's existing larger headroom behavior when extra
            # curves are loaded from disk.
            if extra_curves:
                total_entries = len(all_setting_jobs) + len(extra_curves) + 2
                legend_headroom = total_entries * (most_value-least_value)/6 #max(90, 80 + 20 * total_entries)


            y_lower = least_value - margin
            y_upper_trimmed = most_value + margin
            y_upper_final = y_upper_trimmed + legend_headroom
        else:
            # Fallback: ensure plot still renders.
            if opt is not None:
                y_lower = opt - 1.0
                y_upper_final = opt + legend_headroom
            else:
                y_lower = 0.0
                y_upper_final = legend_headroom

        pc["plot"].set_ylim(y_lower, y_upper_final)

    plot_filename_tag = "-".join(e.upper() for e in experiments)
    
    #### Save all plots with a filename that includes the experiment names and smoothing window info
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    existing_plot_files = {
        f for f in os.listdir(plots_dir)
        if os.path.isfile(os.path.join(plots_dir, f))
    }
    
    plot_entries: list[tuple[dict, str]] = []
    for pc in plot_configs:
        window = int(pc["window"])
        suffix = f"w{window}-not-smoothed" if window <= 1 else f"w{window}-smoothed"
        filename = f"{plot_filename_tag}_{suffix}.png"
        plot_entries.append((pc, filename))
    
    # Save all plots for this run and report how many plots we saved.
    new_plot_count = len(plot_entries)
    

    saved_window_to_filename: dict[int, str] = {}
    for pc, filename in plot_entries:
        actual_path = pc["plot"].save(filename)
        saved_window_to_filename[int(pc["window"])] = os.path.basename(actual_path)
        # Prevent individual smoothing-window figures from popping up;
        # keep only the combined figure (if created) for plt.show().
        try:
            plt.close(pc["plot"].fig)
        except Exception:
            pass

    combined_created = False
    # Additionally: show/save one combined figure (side-by-side subplots)
    # for smoothing windows 101 and 201, using the already-saved PNGs.
    window_to_filename: dict[int, str] = saved_window_to_filename
    combined_windows = [101, 201]
    if all(w in window_to_filename for w in combined_windows):
        combined_images = []
        combined_missing = False
        for w in combined_windows:
            fpath = os.path.join(plots_dir, window_to_filename[w])
            if not os.path.isfile(fpath):
                combined_missing = True
                break
            combined_images.append(plt.imread(fpath))

        if not combined_missing:
            fig_combined, axes_combined = plt.subplots(1, 2, figsize=(14, 5))
            for ax, w, img in zip(axes_combined, combined_windows, combined_images):
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(f"Smoothing window: {w}", fontsize=10)

            fig_combined.tight_layout()
            combined_filename = f"Twin_{plot_filename_tag}_w101-w201-combined.png"
            combined_path = os.path.join(plots_dir, combined_filename)
            from .Helper1 import get_unique_filepath
            combined_path = get_unique_filepath(combined_path)
            fig_combined.savefig(combined_path, dpi=300)
            combined_created = True
            print(f"Saved combined 101/201 plot to {combined_path}")

    print(f"Saved {new_plot_count} new plot(s) to {plots_dir}/")

    # ── Optional animation (uses last REINFORCE episode if available) ──
    if animation_plot and "REINFORCE" in [e.upper() for e in experiments]:
        from REINFORCE import REINFORCE_Agent, run_reinforce

        rc = reinforce_config or {}
        actor_hidden_nn = np.asarray(rc.get("actor_hidden_nn", np.array([32, 32])), dtype=np.int32)
        actor_lr = np.atleast_1d(np.asarray(rc.get("actor_lr", np.array([0.005])), dtype=np.float32))
        gamma = float(rc.get("gamma", 0.99))

        torch.manual_seed(base_seed)
        agent = REINFORCE_Agent(
            actor_hidden_nn=actor_hidden_nn,
            actor_lr=float(actor_lr[0]),
            gamma=gamma,
        )
        import Environment as environ
        test_env = environ.TSPEnvironment.random_instance(4, seed=base_seed)
        run_reinforce(agent, test_env, n_timesteps=n_timesteps,
                      eval_interval=eval_interval, truncation_step=max_episode_length)
        anim = TSPAgentPlot(
            test_env, title="TSP Agent Plot",
            curve_plot=curve_plot, animation_plot=animation_plot,
        )
        anim.test_one_episode(
            test_env,
            policy=lambda obs: trained_nn_policy(agent.actor, obs),
        )

    if curve_plot or animation_plot or combined_created:
        plt.show(block=show_curve_plots)

    total_time = (time.perf_counter() - start_time) / 60.0
    with open("output.log", "w", encoding="utf-8") as f:
        f.write(f"Total execution time: {total_time:.3f} minutes\n")
    print(f"\nExperiment finished in {total_time:.3f} minutes.")
    return stochastic_duration_matrix_mean




################[ Main Execution Block             ]################
if __name__ == "__main__":
    pass
####################################################################



def trained_nn_policy(model, obs):
    """Select the greedy TSP action from a trained policy network."""
    with torch.no_grad():
        state = torch.as_tensor(obs, dtype=torch.float32)
        logits = model(state)
    return int(torch.argmax(logits).item())



def _run_single_repetition(
    env,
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
    rep_index=0,    # used for progress bar labeling and positioning when running in parallel
    n_repetitions=1,
    enable_progress_bar=True,
    shared_step_counter=None,   # used for progress bar updates when running in parallel
    n_agent_state_elements=4,   # not currently used - all TSP agents use the same state representation, but this is here for future flexibility if we want to experiment with different state representations that may require more/less input features to the policy network
    n_actions=2,
    TN_step=10,
    alpha=0.2,
    alpha_lr=0.001,
    auto_tune_alpha=True,
    target_entropy_ratio=0.98,
    tau=0.005,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    n_epochs=4,
    entropy_coef=0.01,
    value_coef=0.5,
    full_episode_updates=True,
):
    """Run one TSP training repetition (pickle-safe for ProcessPoolExecutor).

    Dispatches to the new TSP-specific agents + step-based loops in
    ``TSP_train_<algo>.py``. When env is provided, the env is
    cloned from that fixed environment; otherwise an error will be raised. The env is not modified in-place by the training functions, but is instead cloned internally for each repetition to ensure a consistent starting point across repetitions and algorithms.
    """

    torch.manual_seed(run_seed)

    

    
    if policy_based_method == "REINFORCE":
        from TSP_REINFORCE_Agent import TSP_REINFORCE_Agent
        from TSP_train_REINFORCE import run_TSP_reinforce
        env_rep_REINFORCE = copy.deepcopy(env)
        agent = TSP_REINFORCE_Agent(
            env_rep_REINFORCE,
            actor_hidden_nn=actor_hidden_nn,
            actor_lr=actor_lr,
            gamma=gamma,
        )
        rep_returns, rep_timesteps = run_TSP_reinforce(
            agent,
            env_rep_REINFORCE,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"REINFORCE Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
        )
    elif policy_based_method == "ac":
        from TSP_AC_Agent import TSP_AC_Agent
        from TSP_train_AC import run_TSP_ac

        env_rep_AC = copy.deepcopy(env)
        agent = TSP_AC_Agent(
            env_rep_AC,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            full_episode_updates=full_episode_updates,
        )
        rep_returns, rep_timesteps = run_TSP_ac(
            agent,
            env_rep_AC,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"AC Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "a2c":
        from TSP_A2C_Agent import TSP_A2C_Agent
        from TSP_train_A2C import run_TSP_a2c

        env_rep_A2C = copy.deepcopy(env)
        agent = TSP_A2C_Agent(
            env_rep_A2C,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            TN_step=TN_step,
        )
        rep_returns, rep_timesteps = run_TSP_a2c(
            agent,
            env_rep_A2C,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"A2C Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "ppo":
        from TSP_PPO_Agent import TSP_PPO_Agent
        from TSP_train_PPO import run_TSP_ppo

        env_rep_PPO = copy.deepcopy(env)
        agent = TSP_PPO_Agent(
            env_rep_PPO,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_epsilon=clip_epsilon,
            n_epochs=n_epochs,
            entropy_coef=entropy_coef,
            value_coef=value_coef,
        )
        rep_returns, rep_timesteps = run_TSP_ppo(
            agent,
            env_rep_PPO,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"PPO Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    elif policy_based_method == "sac":
        from TSP_SAC_Agent import TSP_SAC_Agent
        from TSP_train_SAC import run_TSP_sac

        env_rep_SAC = copy.deepcopy(env)
        agent = TSP_SAC_Agent(
            env_rep_SAC,
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            TN_step=TN_step,
            alpha=alpha,
            alpha_lr=alpha_lr,
            auto_tune_alpha=auto_tune_alpha,
            target_entropy_ratio=target_entropy_ratio,
            tau=tau,
        )
        rep_returns, rep_timesteps = run_TSP_sac(
            agent,
            env_rep_SAC,
            n_timesteps=n_timesteps,
            eval_interval=eval_interval,
            truncation_step=max_episode_length,
            enable_progress_bar=enable_progress_bar,
            progress_bar_desc=f"SAC Rep {rep_index + 1}/{n_repetitions}",
            progress_bar_position=rep_index if enable_progress_bar else None,
            shared_step_counter=shared_step_counter,
            reseed_noise_seed=run_seed,
            full_episode_updates=full_episode_updates,
        )
    else:
        raise ValueError(f"Unknown policy_based_method: {policy_based_method}")

    # Persist the trained actor so the DP-side evaluation script can replay it
    # against the deterministic / expected / stochastic duration matrices.
    _algo_ckpt_dir = {
        "REINFORCE": "REINFORCE",
        "ac": "AC",
        "a2c": "A2C",
        "sac": "SAC",
        "ppo": "PPO",
    }.get(policy_based_method)
    if _algo_ckpt_dir is not None:
        ckpt_dir = os.path.join("Checkpoints", "TSP", _algo_ckpt_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            {
                "state_dict": agent.actor.state_dict(),
                "actor_hidden_nn": np.asarray(actor_hidden_nn, dtype=np.int32).tolist(),
                "n_actions": int(getattr(agent, "n_actions", env.n_actions)),
                "run_seed": int(run_seed),
                "rep_index": int(rep_index),
            },
            os.path.join(ckpt_dir, f"actor_rep{rep_index}.pt"),
        )

    return rep_returns, rep_timesteps



# Begin Class LearningCurvePlot ##############################################################
class LearningCurvePlot:

    def __init__(self,title=None):
        self.fig,self.ax = plt.subplots()
        self.ax.set_xlabel('Timestep')
        self.ax.set_ylabel('Episode Return')      
        if title is not None:
            self.ax.set_title(title)
        
    def add_curve(self, x, y, label=None, ls="solid", color=None):
        ''' y: vector of average reward results
        label: string to appear as label in plot legend '''
        if label is not None and color is not None:
            self.ax.plot(x, y, label=label, linestyle=ls, color=color)
        elif label is not None:
            self.ax.plot(x, y, label=label, linestyle=ls)
        elif color is not None:
            self.ax.plot(x, y, linestyle=ls, color=color)
        else:
            self.ax.plot(x, y, linestyle=ls)

    def add_shaded_ci(self, x, y_mean, y_std, n, alpha=0.2, fill_opacity=0.15, y_lower_cap=None, y_upper_cap=None, color=None):
        '''Add a shaded confidence band around the mean curve.
        alpha controls CI significance (e.g., 0.05 for 95% CI),
        fill_opacity controls the visual transparency of the shaded area.'''
        from scipy.stats import t as t_dist
        
        x_arr = np.asarray(x, dtype=np.float32)
        y_mean_arr = np.asarray(y_mean, dtype=np.float32)
        y_std_arr = np.asarray(y_std, dtype=np.float32)
        t_crit = t_dist.ppf(1 - alpha / 2, df=max(n - 1, 1))
        margin = t_crit * y_std_arr / np.sqrt(max(n, 1))
        y_lower = y_mean_arr - margin
        y_upper = y_mean_arr + margin
        if y_lower_cap is not None:
            y_lower = np.maximum(y_lower, y_lower_cap)
        if y_upper_cap is not None:
            y_upper = np.minimum(y_upper, y_upper_cap)
        if color is None:
            color = self.ax.get_lines()[-1].get_color()  # match the last plotted line
        self.ax.fill_between(x_arr, y_lower, y_upper,
                             alpha=fill_opacity, color=color)
    
    def set_ylim(self,lower,upper):
        self.ax.set_ylim(lower, upper)

    def add_hline(self,height,label):
        self.ax.axhline(height,ls='--',c='k',label=label)

    def save(self,name='test.png'):
        ''' name: string for filename of saved figure '''
        self.ax.legend(
            fontsize=8,
            handlelength=1.2,
            handletextpad=0.4,
            borderpad=0.25,
            labelspacing=0.25,
            borderaxespad=0.3,
        )
        self.fig.tight_layout()
        output_path = name
        if not os.path.isabs(name):
            os.makedirs("plots", exist_ok=True)
            output_path = os.path.join("plots", os.path.basename(name))

        from .Helper1 import get_unique_filepath
        output_path = get_unique_filepath(output_path)
        self.fig.savefig(output_path, dpi=300)
        return output_path
# End Class LearningCurvePlot ##############################################################

def egreedy(Qa_s, eps):
    """
    Sample one action using epsilon-greedy policy
    Qa_s: 1D array of Q-values for current state's actions
    eps: epsilon in the closed boundary [0,1]
    """
    n_A = len(Qa_s)     # number of actions
    greedy_a = argmax(Qa_s)  # tie breaking argmax()
    # Base probability for all actions, fill probs matrix with the same values (will not sum up to 1 yet)
    probs = np.full(n_A, eps / n_A, dtype=float)
    # Greedy action gets the remaining probability mass (1 - eps) plus its share of the exploration probability (eps/n_A)
    probs[greedy_a] = 1.0 - eps * (n_A - 1) / n_A
    selected_action = np.random.choice(n_A, p=probs)
    # Sample action from this distribution
    return selected_action

def softmax(x, temp):   # aka Boltzmann policy (Mentioned as Boltzmann in the assignment)
    ''' Computes the softmax of vector x with temperature parameter 'temp' '''
    x = x / temp # scale by temperature
    z = x - max(x) # substract max to prevent overflow of softmax
    selected_action = np.exp(z)/np.sum(np.exp(z)) # compute softmax
    return selected_action

def argmax(x):
    ''' Own variant of np.argmax with random tie breaking '''
    try:
        return np.random.choice(np.where(x == np.max(x))[0])
    except:
        return np.argmax(x)
