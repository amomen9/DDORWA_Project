import pathlib
path = pathlib.Path("facilitation_functions.py")
lines = path.read_text(encoding="utf-8").splitlines()
# line numbers are 1-based in printed output, slice uses 0-based.
ranges = [
    (1160, 1500),
    (1180, 1480),
    (1200, 1435),
    (1420, 1490),
    (1490, 1560),
]
printed = set()
for (a,b) in ranges:
    for i in range(a-1, min(b, len(lines))):
        if i in printed:
            continue
        printed.add(i)
for a,b in ranges:
    for i in range(a-1, min(b, len(lines))):
        print(f"{i+1}:{lines[i]}")
