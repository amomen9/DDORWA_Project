import ast
import json
from pathlib import Path

def ranges_for(path: str, n_groups: int = 5):
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text, filename=path)

    stmts = [s for s in tree.body]
    info = []
    for s in stmts:
        lo = getattr(s, "lineno", None)
        hi = getattr(s, "end_lineno", None)
        if lo is None:
            continue
        if hi is None:
            hi = lo
        info.append((int(lo), int(hi)))

    if not info:
        return [(1, 0)] * n_groups

    sizes = [hi - lo + 1 for lo, hi in info]
    total = sum(sizes)
    target = total / n_groups

    groups = []
    cur = []
    cur_len = 0

    for (lo, hi), sz in zip(info, sizes):
        # Heuristic: start a new group when current would overshoot target substantially,
        # but only while we still need more groups.
        if cur and len(groups) < (n_groups - 1) and (cur_len + sz) > target * (len(groups) + 1):
            groups.append(cur)
            cur = [(lo, hi)]
            cur_len = sz
        else:
            cur.append((lo, hi))
            cur_len += sz

    groups.append(cur)

    # Normalize to exactly n_groups by further splitting the largest group if needed.
    while len(groups) < n_groups:
        largest = max(range(len(groups)), key=lambda i: (groups[i][-1][1] - groups[i][0][0] + 1))
        g = groups[largest]
        mid_idx = len(g) // 2
        new1 = g[:mid_idx]
        new2 = g[mid_idx:]
        if new1 and new2:
            groups[largest] = new1
            groups.append(new2)
        else:
            groups.append([])

    groups = groups[:n_groups]

    out = []
    for g in groups:
        if not g:
            out.append((1, 0))
            continue
        lo0 = g[0][0]
        hi0 = max(h for _, h in g)
        # Return 0-based inclusive slicing indices for line array usage:
        out.append((lo0 - 1, hi0 - 1))
    return out

def main():
    helper_ranges = ranges_for("Helper.py", 5)
    lib_ranges = ranges_for("Library.py", 5)
    print(json.dumps({"Helper.py": helper_ranges, "Library.py": lib_ranges}, indent=2))

if __name__ == "__main__":
    main()
