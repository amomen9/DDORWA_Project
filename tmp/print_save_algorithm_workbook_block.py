import pathlib

path = pathlib.Path("facilitation_functions.py")
lines = path.read_text(encoding="utf-8").splitlines()

start = 1440
end = 1700  # plenty of room to capture full save_algorithm_workbook body
for i in range(start, min(end, len(lines))):
    print(f"{i+1}:{lines[i]}")
