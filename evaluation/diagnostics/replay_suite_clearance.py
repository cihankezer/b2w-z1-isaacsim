"""Compare current S3 decisions and geometric reason lists to the unchanged-checker recordings."""

import argparse
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = None
    result = dict(status="started", cases=[])
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import TrainT1EnvCfg
        cfg = TrainT1EnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        env = gym.make("RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        template = env.termination_manager.get_term_cfg("ground_clearance").func

        class Scene(dict):
            pass

        for path in sorted(args.recordings.glob("diag-clearance-profile-*/artifacts/profile.json")):
            info = json.loads(path.read_text())
            n = info["num_envs"]
            term = copy.copy(template)
            scene = Scene()
            robot = SimpleNamespace(body_names=info["body_names"], data=SimpleNamespace())
            scene["robot"] = robot
            replay_env = SimpleNamespace(scene=scene, device=args.device, num_envs=n)
            term._env = replay_env
            term.reasons = [[] for _ in range(n)]
            term._with_reasons = set()
            term.profile = False
            expected_rows = [json.loads(line) for line in path.with_name("steps.jsonl").read_text().splitlines()]
            seconds = 0.0
            count = 0
            low_base = 0
            for state_path, expected in zip(sorted(path.parent.glob("state_*.npz")), expected_rows, strict=True):
                with np.load(state_path) as state:
                    robot.data.body_pos_w = torch.as_tensor(state["body_position"], device=args.device)
                    robot.data.body_quat_w = torch.as_tensor(state["body_quaternion"], device=args.device)
                    scene.env_origins = torch.as_tensor(state["env_origins"], device=args.device)
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    with torch.inference_mode():
                        actual = term(replay_env)
                    torch.cuda.synchronize()
                    seconds += time.perf_counter() - begin
                    mismatches = np.flatnonzero(actual.cpu().numpy() != state["s3"])
                    reason_mismatches = [i for i in range(n)
                                         if term.reasons[i] != expected["reasons"].get(str(i), [])]
                    low_base += int(((robot.data.body_pos_w[:, 0, 2] - scene.env_origins[:, 2]) < 0.274).sum())
                    count += 1
                    if len(mismatches) or reason_mismatches:
                        result.update(status="failed", recording=str(state_path),
                                      decision_mismatch_envs=mismatches.tolist(),
                                      reason_mismatch_envs=reason_mismatches)
                        raise RuntimeError("S3 equivalence mismatch; stop without accepting the checker")
            case = dict(recording=str(path), num_envs=n, actions=info["actions"], steps=count,
                        env_steps=n * count, decision_mismatches=0, reason_mismatches=0,
                        low_base_env_steps=low_base, checker_ms_per_step=1000 * seconds / count)
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
        result["status"] = "passed"
    finally:
        (args.out / "equivalence.json").write_text(json.dumps(result, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
