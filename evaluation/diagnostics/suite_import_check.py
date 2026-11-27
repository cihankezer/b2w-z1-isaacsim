"""Phase 0: ordinary installed-package discovery in a fresh Isaac process, without path insertion.

Run in a named session through diagnostics/launch.sh gpu; no environment or physics steps are created.
"""

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts/import_check.json"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    result = {"status": "started"}
    try:
        import gymnasium as gym
        import robot_lab.tasks  # noqa: F401; ordinary recursive Gym registration

        package = "robot_lab.tasks.manager_based.manipulation.walk_reach"
        module = importlib.import_module(package + ".env_cfg")
        checks = {}
        for preset, cfg_name in (("T1", "TrainT1EnvCfg"), ("T1T2", "TrainT1T2EnvCfg"),
                                 ("T3", "TrainT3EnvCfg")):
            task = f"RobotLab-Isaac-Suite-Train-{preset}-Unitree-B2W-Z1-v0"
            spec = gym.spec(task)
            expected = f"{package}.env_cfg:{cfg_name}"
            assert spec.kwargs["env_cfg_entry_point"] == expected, (task, spec.kwargs)
            cfg = getattr(module, cfg_name)()
            assert cfg.scene.num_envs == 4096
            checks[task] = {"entry_point": expected, "num_envs": cfg.scene.num_envs}
        result.update(status="passed", tasks=checks, installed_module=module.__file__,
                      resolved_module=str(Path(module.__file__).resolve()),
                      versions={name: importlib.metadata.version(name)
                                for name in ("isaaclab", "robot_lab", "rsl-rl-lib")})
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        app.close()


if __name__ == "__main__":
    main()
