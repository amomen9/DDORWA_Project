import ast, json
from pathlib import Path
from typing import List, Tuple

def statement_ranges_in_order(path: str, n_groups: int = 5) -> List[Tuple[int, int]]:
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text, filename=path)

    stmts = list(tree.body)
    info: List[Tuple[int, int, int]] = []  # (lo, hi, size)
    for s in stmts:
        lo = getattr(s, "lineno", None)
        if lo is None:
            continue
        hi = getattr(s, "end_lineno", None)
        if hi is None:
            hi = lo
        lo_i, hi_i = int(lo), int(hi)
        size = hi_i - lo_i + 1
        info.append((lo_i, hi_i, size))

    if not info:
        return [(1, 0)] * n_groups

    total = sum(size for _, _, size in info)
    target = total / n_groups

    # Decide statement-index boundaries so groups stay in-order.
    # For each cut k=1..n_groups-1, pick the last statement whose cumulative size <= k*target.
    cut_indices: List[int] = []
    cumulative = 0
    stmt_end_idx_for_cut = []
    for idx, (_, _, size) in enumerate(info):
        cumulative += size
        stmt_end_idx_for_cut.append((idx, cumulative))

    def last_stmt_end_leq(th: float) -> int:
        best = None
        for idx, cum in stmt_end_idx_for_cut:
            if cum <= th:
                best = idx
            else:
                break
        return best if best is not None else 0

    prev_end = -1
    starts_ends: List[Tuple[int,int]] = []

    for k in range(1, n_groups):
        th = k * target
        end_idx = last_stmt_end_leq(th)
        end_idx = max(end_idx, prev_end)  # monotonic
        cut_indices.append(end_idx)
        prev_end = end_idx

    # Build groups by statement slices [start..end]
    # Group0: 0..cut0, Group1: cut0+1..cut1, ..., last: lastcut+1..end
    start_stmt = 0
    group_stmt_ranges = []
    for end_stmt in cut_indices:
        if end_stmt < start_stmt:
            end_stmt = start_stmt
        group_stmt_ranges.append((start_stmt, end_stmt))
        start_stmt = end_stmt + 1
    group_stmt_ranges.append((start_stmt, len(info) - 1))

    # Normalize group count to exactly n_groups (pad with empty if needed)
    if len(group_stmt_ranges) < n_groups:
        group_stmt_ranges += [(len(info), len(info)-1)] * (n_groups - len(group_stmt_ranges))
    group_stmt_ranges = group_stmt_ranges[:n_groups]

    # Convert statement-index groups to line ranges (1-based inclusive)
    ranges: List[Tuple[int,int]] = []
    for start_i, end_i in group_stmt_ranges:
        if start_i > end_i or start_i >= len(info):
            ranges.append((1, 0))
            continue
        lo = min(info[start_i][0], info[end_i][0])
        hi = max(info[start_i][1], info[end_i][1])
        # hi should be from end statement end_lineno
        hi = info[end_i][1]
        lo = info[start_i][0]
        ranges.append((lo, hi))

    # Ensure sorted by lo
    ranges = sorted(ranges, key=lambda t: t[0])

    # If sorting disturbed count/order due to empty groups, just re-split by statement order.
    # (In practice, the ranges should already be in-order.)
    if len(ranges) != n_groups:
        raise RuntimeError("Unexpected ranges count.")

    return ranges

def main():
    print(json.dumps({
        "Helper.py": statement_ranges_in_order("Helper.py", 5),
        "Library.py": statement_ranges_in_order("Library.py", 5),
    }, indent=2))

if __name__ == "__main__":
    main()
