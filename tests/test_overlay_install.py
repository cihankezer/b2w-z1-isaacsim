"""Every .py file of training/robot_lab_overlay/ must be installed in robot_lab as a symlink to it (setup.sh step 4).

A missing link makes the installed package import fail (WP1 DR stage-1 GPU check 1, 2026-11-30). Skipped when the
robot_lab checkout is absent.
"""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "training/robot_lab_overlay"
ROBOT_LAB = Path(os.environ.get("ROBOT_LAB_DIR", str(ROOT / "repos/robot_lab")))


@pytest.mark.skipif(not (ROBOT_LAB / "source/robot_lab").is_dir(), reason="robot_lab install not available")
def test_every_overlay_python_file_is_linked():
    problems = []
    for src in sorted(OVERLAY.rglob("*.py")):
        if "__pycache__" in src.parts:
            continue
        dst = ROBOT_LAB / src.relative_to(OVERLAY)
        if not dst.is_symlink():
            problems.append(f"not linked: {dst.relative_to(ROBOT_LAB)}")
        elif dst.resolve() != src.resolve():
            problems.append(f"wrong target: {dst.relative_to(ROBOT_LAB)} -> {os.readlink(dst)}")
    assert not problems, "\n".join(problems)
