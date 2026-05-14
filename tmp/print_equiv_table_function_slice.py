import pathlib
path = pathlib.Path("TSP_solve_classic_DP.py")
lines = path.read_text(encoding="utf-8").splitlines()

start = 330
end = 520
for i in range(start, min(end, len(lines))):
    print(f"{i+1}:{lines[i]}")
