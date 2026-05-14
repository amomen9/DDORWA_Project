import pathlib

path = pathlib.Path("Experiment.py")
lines = path.read_text(encoding="utf-8").splitlines()

start = 380
end = 520
end = min(end, len(lines))

for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
