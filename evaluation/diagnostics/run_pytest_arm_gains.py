"""Run the arm-gain / gravity-feedforward CPU tests inside the Isaac image (torch, USD SDK; no SimulationApp)."""
import sys

import usd_loader  # noqa: F401  (must be first)
import pytest

raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(usd_loader.ROOT / "tests/test_arm_gains.py"),
                              *sys.argv[1:]]))
