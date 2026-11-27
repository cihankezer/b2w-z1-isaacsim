"""Stack-trace probe for stalled ordinary training; does not qualify as the B-4 entry-point check."""

import faulthandler
import importlib.util
from pathlib import Path
import runpy
import sys


script = Path(__file__).resolve().parents[2] / "repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py"
# train.py normally finds this sibling from its script directory. Load that one module explicitly
# without changing sys.path or the installed suite imports.
spec = importlib.util.spec_from_file_location("cli_args", script.with_name("cli_args.py"))
module = importlib.util.module_from_spec(spec)
sys.modules["cli_args"] = module
spec.loader.exec_module(module)
faulthandler.dump_traceback_later(30, repeat=True)
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
