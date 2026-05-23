"""
Helper_progress.py - Terminal control, tqdm progress bars, and file-path helpers.

Contents
--------
should_clear_terminal      - Env-var gated decision: should tqdm bars clear screen?
clear_terminal_if_needed   - Cross-platform terminal clear.
_create_step_progress_bar  - tqdm bar with the project's shared formatting.
get_unique_filepath        - Return a non-overwriting filepath, enumerating if needed.
"""
import os

from tqdm import tqdm


def should_clear_terminal() -> bool:
    """
    Control whether we clear the terminal when tqdm bars are done.

    By default we do NOT clear the terminal, because it disrupts tqdm’s
    per-line rendering. Use:
    - CLEAR_TQDM_ON_DONE=1 to force clearing
    - DISABLE_CLEAR_TQDM_ON_DONE=1 to explicitly disable clearing (backward compat)
    """
    if os.environ.get("DISABLE_CLEAR_TQDM_ON_DONE", "").strip() == "1":
        return False
    if os.environ.get("CLEAR_TQDM_ON_DONE", "").strip() == "1":
        return True
    return False


def clear_terminal_if_needed() -> None:
    """Clear terminal output in a cross-platform way (Windows + ANSI)."""
    if not should_clear_terminal():
        return
    try:
        if os.name == "nt":
            # Windows cmd/powershell compatible
            os.system("cls")
        else:
            # ANSI: clear screen + move cursor to home
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
    except Exception:
        # Never crash training due to terminal control.
        pass


def _create_step_progress_bar(total, desc, position=None, leave=False):
    """Create a tqdm progress bar with the shared project formatting."""

    tqdm_kwargs = {
        "total": total,
        "desc": desc,
        "unit": "step",
        "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        "dynamic_ncols": True,
        "leave": leave,
    }
    if position is not None:
        tqdm_kwargs["position"] = int(position)
    return tqdm(**tqdm_kwargs)


def get_unique_filepath(path: str) -> str:
    """
    Return a non-overwriting filepath by enumerating if `path` already exists.

    Example:
      plots/foo.png  -> plots/foo.png
      plots/foo.png  (exists) -> plots/foo_1.png
      plots/foo.png  (exists) -> plots/foo_2.png
    """
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")

    if not os.path.exists(path):
        return path

    directory = os.path.dirname(path)
    filename = os.path.basename(path)
    stem, ext = os.path.splitext(filename)

    for i in range(1, 100000):
        candidate = os.path.join(directory, f"{stem}_{i}{ext}")
        if not os.path.exists(candidate):
            return candidate

    raise RuntimeError(f"Could not find a non-overwriting filename for: {path}")
