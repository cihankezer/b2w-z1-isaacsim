"""Diagnostic only: which rsl_rl does the image import, from where, and do its files match the wheel's RECORD?

Run from the train.py directory's perspective (sys.path[0] = robot_lab/scripts/reinforcement_learning/rsl_rl)
so a shadowing module there would be detected. Hashes every file listed in the dist-info RECORD (sha256,
urlsafe base64 as in the wheel spec) and lists files present in the package directory but not in RECORD.
"""

import base64
import hashlib
import importlib.metadata as md
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/repos/robot_lab/scripts/reinforcement_learning/rsl_rl")
import rsl_rl  # noqa: E402

dist = md.distribution("rsl-rl-lib")
root = Path(dist.locate_file(""))
package_dir = Path(rsl_rl.__file__).parent
direct_url = dist.read_text("direct_url.json")
mismatched, missing, checked, recorded = [], [], 0, set()
for entry in dist.files:
    path = Path(dist.locate_file(entry)).resolve()
    recorded.add(path)
    if entry.hash is None:
        continue
    if not path.exists():
        missing.append(str(entry))
        continue
    digest = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, path.read_bytes()).digest()).rstrip(b"=").decode()
    checked += 1
    if digest != entry.hash.value:
        mismatched.append(str(entry))
extra = sorted(str(p.relative_to(package_dir)) for p in package_dir.rglob("*")
               if p.is_file() and p.resolve() not in recorded and "__pycache__" not in p.parts)
print(json.dumps(dict(
    rsl_rl_file=rsl_rl.__file__, package_dir=str(package_dir), version=dist.version,
    rsl_rl___version__=getattr(rsl_rl, "__version__", None), dist_location=str(root),
    installer=(dist.read_text("INSTALLER") or "").strip(), direct_url=json.loads(direct_url) if direct_url else None,
    record_files_hashed=checked, hash_mismatches=mismatched, missing=missing, unrecorded_files=extra,
    other_rsl_rl_on_path=[p for p in sys.path if p and (Path(p) / "rsl_rl" / "__init__.py").exists()
                          and str(Path(p) / "rsl_rl") != str(package_dir)],
    requires=dist.requires), indent=1))
