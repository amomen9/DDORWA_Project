import pathlib

lines = pathlib.Path("facilitation_functions.py").read_text(encoding="utf-8").splitlines()
start = 1500
end = min(1700, len(lines))

for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
