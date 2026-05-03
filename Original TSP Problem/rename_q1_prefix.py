from pathlib import Path
import sys

PREFIX = "Q1_Group10_"

paths = sorted(
    (p for p in Path(".").rglob("*") if p.is_file() and p.name.startswith(PREFIX)),
    key=lambda p: len(p.parts),
    reverse=True,
)

if not paths:
    print("No matching files found.")
    sys.exit(0)

blockers = []
actions = []

for p in paths:
    target = p.with_name(p.name[len(PREFIX):])

    if target.exists():
        if p.parent.name == "__pycache__" and p.suffix == ".pyc":
            actions.append(("delete", p, target))
        else:
            blockers.append((p, target))
    else:
        actions.append(("rename", p, target))

if blockers:
    print("Blocking collision detected; aborting rename:")
    for src, dst in blockers:
        print(f"{src} -> {dst} already exists")
    sys.exit(1)

for action, src, dst in actions:
    if action == "rename":
        print(f"{src} -> {dst}")
        src.rename(dst)
    else:
        print(f"{src} -> delete (redundant __pycache__ collision with {dst})")
        src.unlink()

print(f"Processed {len(actions)} file(s).")
