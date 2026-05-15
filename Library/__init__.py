"""
Library package (split from the original Helper.py / Library.py).

This __init__ re-exports the original module-level API so existing imports like
  from Library import run_selected_experiments
(and also underscore-prefixed helpers) keep working.
"""

from . import Helper1 as _Helper1
from . import Library1 as _Library1

# Re-export everything except dunder names, including underscore-prefixed helpers.
for _mod in (_Helper1, _Library1):
    for _name, _value in _mod.__dict__.items():
        if _name.startswith("__"):
            continue
        globals()[_name] = _value

# Keep module clean: don't leak temporary module refs.
del _Helper1, _Library1
