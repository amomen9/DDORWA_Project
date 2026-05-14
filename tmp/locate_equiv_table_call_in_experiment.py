import pathlib

path = pathlib.Path("Experiment.py")
lines = path.read_text(encoding="utf-8").splitlines()

needle = "for line in _format_route_equivalency_table"
hits = [i for i,l in enumerate(lines, start=1) if needle in l]

print("hits:", hits)
if hits:
    start = max(1, hits[0]-25)
    end = min(len(lines), hits[0]+35)
    for i in range(start, end+1):
        print(f"{i}:{lines[i-1]}")
