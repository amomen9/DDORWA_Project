# NOTE: This file shall be rotated if it grows beyond 1809 lines (threshold = size of the first chunk).
"""
Wrapper module: re-exports everything from Library1.

This keeps the split structure without duplicating the original Library.py logic.
"""
from .Library1 import *  # noqa: F401,F403
