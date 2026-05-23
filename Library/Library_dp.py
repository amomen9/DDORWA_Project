"""
Library_dp.py - Held-Karp DP memory estimation and OS-level memory checks.

Contents
--------
dp_memory_estimation
get_free_os_memory_bytes
should_skip_dp_due_to_memory
"""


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
