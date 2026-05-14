import pathlib
lines = pathlib.Path("facilitation_functions.py").read_text(encoding="utf-8").splitlines()
start = 1800
end = 1960
end = min(end, len(lines))
for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
