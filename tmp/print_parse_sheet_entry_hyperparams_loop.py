import pathlib
lines = pathlib.Path("facilitation_functions.py").read_text(encoding="utf-8").splitlines()

# Approximate region for _parse_sheet_entry hyperparams extraction
start = 1660
end = 1715
end = min(end, len(lines))

for i in range(start, end):
    print(f"{i+1}:{lines[i]}")
