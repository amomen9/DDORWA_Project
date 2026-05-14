import pathlib
path = pathlib.Path("facilitation_functions.py")
lines = path.read_text(encoding="utf-8").splitlines()
# Heuristically cover the header/row builder + call site in save_algorithm_workbook
start = 1580
end = 1905
end = min(end, len(lines))
for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
