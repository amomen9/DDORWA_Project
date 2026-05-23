"""
Helper_legend.py - Legend label/value formatting.

Contents
--------
LegendEntry             - Type alias: (display_label, show_flag).
_fmt                    - Format numbers safely for filenames.
_fmt_legend             - Format numbers for legend display (sci-notation threshold).
_format_legend_value    - Format legend values, unwrapping single-item containers.
_format_legend_label    - Pass-through label formatter (kept as an extension point).
_normalize_legend_entry - Normalize a legend entry to a (label, show_flag) pair.
_resolve_legend_flags   - Resolve which parameters appear in the legend.
_build_legend_parts     - Build "label=value" strings for legend-enabled parameters.
"""
from typing import Any, Tuple

import numpy as np


LegendEntry = Tuple[str, bool]


def _fmt(v):
    """Format numbers safely for filenames."""
    if isinstance(v, float):
        return f"{v:.3g}".replace(".", "p")
    return str(v)


def _fmt_legend(v: Any) -> str:
    """Format numbers for legend display with a controlled scientific-notation rule.

    Use scientific notation when abs(v) < 1e-3 or abs(v) >= 1e3.
    Otherwise use a compact fixed-decimal format (no scientific notation).
    """
    if isinstance(v, (float, np.floating)):
        x = float(v)
        ax = abs(x)
        # Threshold rule
        if ax < 1e-3 or ax >= 1e3:
            sig = 3
            # 'e' precision is digits after decimal; (sig-1) => sig significant digits
            return f"{x:.{sig - 1}e}"

        # Fixed (non-scientific) formatting with ~3 significant digits.
        # decimals = sig - 1 - floor(log10(|x|))
        if x == 0.0:
            return "0"
        import math

        exponent = int(math.floor(math.log10(ax)))
        decimals = max(0, 3 - 1 - exponent)
        text = f"{x:.{decimals}f}"
        # Trim trailing zeros and possibly the decimal point.
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text

    return str(v)


def _format_legend_value(val: Any) -> str:
    """Format legend values, unwrapping single-item containers."""
    if isinstance(val, np.ndarray):
        values = np.atleast_1d(val).tolist()
    elif isinstance(val, (list, tuple, set)):
        values = list(val)
    elif hasattr(val, "__iter__") and not isinstance(val, (str, bytes, dict)):
        values = list(val)
    else:
        return _fmt_legend(val)

    if len(values) == 0:
        return "[]"
    if len(values) == 1:
        return _fmt_legend(values[0])
    return "[" + ",".join(_fmt_legend(item) for item in values) + "]"


def _format_legend_label(label: str) -> str:
    """Return legend labels exactly as configured in Experiment.py."""
    return str(label)


def _normalize_legend_entry(param_name: str, entry: Any) -> LegendEntry:
    """Normalize a legend entry to a (label, show_flag) pair."""
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        label, show = entry
    else:
        label, show = param_name, entry
    return str(label), bool(show)


def _resolve_legend_flags(cfg: dict[str, Any], *, warn_on_suppression: bool = True) -> dict[str, LegendEntry]:
    """Resolve which parameters should appear in the legend.

    Uses ``legend_parameters`` dict if present. Falls back to (and is
    overridden by) the legacy ``nn_include_hp_in_legend`` /
    ``nn_include_lr_in_legend`` flags for backward compatibility.

    When DQN epsilon decay is disabled (``epsilon_decay_interval == 0``),
    suppress the dependent epsilon-decay fields from the legend so the
    DQN labels match the shared REINFORCE/AC/A2C path. If
    ``warn_on_suppression`` is True, print one warning per suppressed field.

    Returns a dict {param_name: (display_label, bool)}.
    """
    legend: dict[str, LegendEntry] = {}
    raw_legend_parameters = cfg.get("legend_parameters", {})
    if isinstance(raw_legend_parameters, dict):
        for param_name, entry in raw_legend_parameters.items():
            legend[param_name] = _normalize_legend_entry(param_name, entry)

    # Legacy overrides
    if "nn_include_lr_in_legend" in cfg:
        lr_key = "learning_rate" if "learning_rate" in cfg else "actor_lr"
        current_lr_entry = legend.get(lr_key)
        if current_lr_entry is not None:
            current_lr_label = current_lr_entry[0]
        else:
            current_lr_label = lr_key
        legend[lr_key] = (current_lr_label, bool(cfg["nn_include_lr_in_legend"]))
    if "nn_include_hp_in_legend" in cfg:
        hp_flag = bool(cfg["nn_include_hp_in_legend"])
        nn_key = "nn_hidden_layer_widths" if "nn_hidden_layer_widths" in cfg else "actor_hidden_nn"
        current_nn_entry = legend.get(nn_key)
        if current_nn_entry is not None:
            current_nn_label = current_nn_entry[0]
        else:
            current_nn_label = nn_key
        legend[nn_key] = (current_nn_label, hp_flag)
        current_gamma_entry = legend.get("gamma")
        if current_gamma_entry is not None:
            current_gamma_label = current_gamma_entry[0]
        else:
            current_gamma_label = "gamma"
        legend["gamma"] = (current_gamma_label, hp_flag)

    if cfg.get("exploration_method", "egreedy") == "egreedy":
        try:
            epsilon_decay_interval = int(cfg.get("epsilon_decay_interval", 1))
        except (TypeError, ValueError):
            epsilon_decay_interval = 1
        if epsilon_decay_interval == 0:
            for key in ("epsilon_start", "epsilon_end", "epsilon_decay"):
                entry = legend.get(key)
                if entry is None or not entry[1]:
                    continue
                if warn_on_suppression:
                    display_label = entry[0] if str(entry[0]).strip() else key
                    print(
                        f"[DQN] Warning (plot): '{display_label}' legend entry suppressed because "
                        "epsilon_decay_interval=0 disables epsilon decay trials."
                    )
                legend[key] = (entry[0], False)

    return legend


def _build_legend_parts(legend: dict[str, LegendEntry], cfg: dict[str, Any]) -> list[str]:
    """Build a list of 'label=value' strings for every legend-enabled parameter."""
    parts: list[str] = []
    for key, (label, show) in legend.items():
        if not show:
            continue
        val = cfg.get(key)
        if val is None:
            continue
        label = _format_legend_label(label)
        if isinstance(val, bool):
            parts.append(f"{label}{val}")
        else:
            parts.append(f"{label}{_format_legend_value(val)}")
    return parts
