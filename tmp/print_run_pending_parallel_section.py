import pathlib
path = pathlib.Path("facilitation_functions.py")
lines = path.read_text(encoding="utf-8").splitlines()
start = 1190
end = 1375
end = min(end, len(lines))
for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
