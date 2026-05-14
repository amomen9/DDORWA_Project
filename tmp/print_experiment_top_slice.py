import pathlib
lines = pathlib.Path("Experiment.py").read_text(encoding="utf-8").splitlines()
start = 1
end = 120
for i in range(start, end + 1):
    if i - 1 < len(lines):
        print(f"{i}:{lines[i-1]}")
