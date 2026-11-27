"""Install tracked task files into robot_lab without cloning, building or changing permissions.

Uses the same relative symlinks as setup.sh. Existing unrelated files are never overwritten.
Run again after adding overlay files; --check verifies installation without writing.
"""

import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "training/robot_lab_overlay"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-lab", type=Path, default=ROOT / "repos/robot_lab")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    checkout = args.robot_lab.resolve()
    if not (checkout / "source/robot_lab/robot_lab/tasks").is_dir():
        parser.error(f"robot_lab checkout missing: {checkout}")
    missing, conflicts, installed = [], [], 0
    for source in sorted(OVERLAY.rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
            continue
        target = checkout / source.relative_to(OVERLAY)
        if target.is_symlink() and target.resolve() == source.resolve():
            installed += 1
        elif target.exists() or target.is_symlink():
            conflicts.append(target)
        else:
            missing.append((source, target))
    if conflicts:
        parser.error("refusing to overwrite existing overlay destinations:\n" + "\n".join(map(str, conflicts)))
    if args.check:
        print(f"Overlay: {installed} installed, {len(missing)} missing")
        for _, target in missing:
            print(target)
        return int(bool(missing))
    for source, target in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(os.path.relpath(source, target.parent))
    print(f"Overlay: {installed} already installed, {len(missing)} linked into {checkout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
