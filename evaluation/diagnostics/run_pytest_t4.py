"""Run the T4 payload CPU tests inside the Isaac image (torch; no SimulationApp)."""
import sys

import usd_loader  # noqa: F401  (must be first)
import pytest

raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(usd_loader.ROOT / "tests/test_t4_payload.py"),
                              *sys.argv[1:]]))
