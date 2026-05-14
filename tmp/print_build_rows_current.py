import pathlib
path = pathlib.Path("facilitation_functions.py")
lines = path.read_text(encoding="utf-8").splitlines()

# Print _build_rows definition area (line numbers are 1-based in print)
start = 1620
end = 1690
for i in range(start, min(end, len(lines))):
    print(f"{i+1}:{lines[i]}")

print("\n--- save_algorithm_workbook _build_rows call ---\n")

start2 = 1885
end2 = 1940
for i in range(start2, min(end2, len(lines))):
    print(f"{i+1}:{lines[i]}")
