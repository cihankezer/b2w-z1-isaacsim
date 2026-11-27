"""Profile the unchanged S3 checker and record its inputs/outputs for later equivalence checks.

Each invocation is one fresh process. Random actions are independent N(0, 1) in the raw 22-d action
space. The wall budget is checked between complete steps; no clearance call is interrupted.
"""

import argparse
import json
from pathlib import Path
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--actions", choices=("zero", "random"), required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--wall-budget", type=float, default=120)
    parser.add_argument("--record-every", type=int, default=1, help="0 disables state recording")
    parser.add_argument("--disable-checker", action="store_true", help="diagnostic only; never a training preset")
    parser.add_argument("--start-fallen", action="store_true", help="inject a low, rolled base at reset")
    parser.add_argument("--legacy-runtime", type=Path, help="frozen original runtime.py from a run source snapshot")
    parser.add_argument("--preset", choices=("train-t1", "train-t1t2", "train-t3"), default="train-t1")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS
        from robot_lab.tasks.manager_based.manipulation.reach_height.runtime import GroundClearance
        if args.legacy_runtime:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "robot_lab.tasks.manager_based.manipulation.reach_height._profile_original", args.legacy_runtime)
            legacy = importlib.util.module_from_spec(spec)
            import sys
            sys.modules[spec.name] = legacy
            spec.loader.exec_module(legacy)
            GroundClearance = legacy.GroundClearance

        rows = []

        class ProfileClearance(GroundClearance):
            def __call__(self, env, margin_m=0.005):
                torch.cuda.synchronize()
                before = time.perf_counter()
                decision = (torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                            if args.disable_checker else super().__call__(env, margin_m=margin_m))
                torch.cuda.synchronize()
                checker_s = time.perf_counter() - before
                # Separate diagnostics from checker timing. These bounds count potential
                # body/ground and collider/ground pairs, not self-collision pairs.
                d = env.scene["robot"].data
                from isaaclab.utils.math import quat_apply
                pos, quat = d.body_pos_w[:, self.body], d.body_quat_w[:, self.body]
                z = (pos + quat_apply(quat.reshape(-1, 4), self.points.repeat(env.num_envs, 1))
                     .reshape(pos.shape))[..., 2] - env.scene.env_origins[:, 2:3]
                colliders = z.reshape(env.num_envs, -1, 8).amin(dim=2) < margin_m
                body_hits = torch.zeros(env.num_envs, len(env.scene["robot"].body_names),
                                        dtype=torch.int32, device=env.device)
                body_hits.scatter_add_(1, self.body[::8][None].expand(env.num_envs, -1), colliders.int())
                index = len(rows)
                if args.record_every and index % args.record_every == 0:
                    state = dict(body_position=d.body_pos_w.detach().cpu().numpy().copy(),
                                 body_quaternion=d.body_quat_w.detach().cpu().numpy().copy(),
                                 env_origins=env.scene.env_origins.cpu().numpy(),
                                 s3=decision.cpu().numpy(), candidate_colliders=colliders.cpu().numpy())
                    np.savez(args.out / f"state_{index:04d}.npz", **state)
                row = dict(step=index + 1, checker_s=checker_s,
                           candidate_envs=int(colliders.any(dim=1).sum()),
                           candidate_body_ground_pairs=int((body_hits > 0).sum()),
                           candidate_collider_ground_pairs=int(colliders.sum()),
                           s3_envs=int(decision.sum()),
                           reasons={str(i): r for i, r in enumerate(self.reasons) if r},
                           diagnostic_s=time.perf_counter() - before - checker_s)
                rows.append(row)
                with (args.out / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k: v for k, v in row.items() if k != "reasons"}), flush=True)
                return decision

        cfg = PRESETS[args.preset]()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.terminations.ground_clearance.func = ProfileClearance
        label = {"train-t1": "T1", "train-t1t2": "T1T2", "train-t3": "T3"}[args.preset]
        env = gym.make(f"RobotLab-Isaac-Suite-Train-{label}-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset(seed=17)
        if args.start_fallen:
            robot = env.scene["robot"]
            root = robot.data.root_pose_w.clone()
            root[:, 2] = env.scene.env_origins[:, 2] + 0.25
            root[:, 3:] = torch.tensor([2**-0.5, 2**-0.5, 0., 0.], device=env.device)
            robot.write_root_pose_to_sim(root)
            robot.write_root_velocity_to_sim(torch.zeros(args.num_envs, 6, device=env.device))
            env.sim.forward()
            env.scene.update(env.physics_dt)
        generator = torch.Generator(device=env.device).manual_seed(1781)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        step_times = []
        with torch.inference_mode():
            for _ in range(args.steps):
                action = (torch.randn(args.num_envs, 22, device=env.device, generator=generator)
                          if args.actions == "random" else torch.zeros(args.num_envs, 22, device=env.device))
                torch.cuda.synchronize()
                step_begin = time.perf_counter()
                env.step(action)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - step_begin)
                if time.perf_counter() - begin >= args.wall_budget:
                    break
        torch.cuda.synchronize()
        wall = time.perf_counter() - begin
        checker = sum(r["checker_s"] for r in rows)
        overhead = sum(r["diagnostic_s"] for r in rows)
        result = dict(status="completed", preset=args.preset, num_envs=args.num_envs,
                      checker_disabled_diagnostic=args.disable_checker, legacy_runtime=str(args.legacy_runtime),
                      start_fallen=args.start_fallen, record_every=args.record_every,
                      actions=args.actions, action_std=1.0 if args.actions == "random" else 0.0,
                      seed=17, action_seed=1781, steps=len(rows), requested_steps=args.steps,
                      wall_budget_s=args.wall_budget, wall_s=wall, checker_s=checker,
                      checker_ms_per_step=1000 * checker / len(rows),
                      checker_us_per_env_step=1e6 * checker / (len(rows) * args.num_envs),
                      checker_share=checker / (wall - overhead), diagnostic_overhead_s=overhead,
                      raw_env_steps_per_s=args.num_envs * len(rows) / wall,
                      adjusted_env_steps_per_s=args.num_envs * len(rows) / (wall - overhead),
                      candidate_body_ground_pairs=sum(r["candidate_body_ground_pairs"] for r in rows),
                      candidate_collider_ground_pairs=sum(r["candidate_collider_ground_pairs"] for r in rows),
                      candidate_env_steps=sum(r["candidate_envs"] for r in rows),
                      s3_env_steps=sum(r["s3_envs"] for r in rows),
                      body_names=env.scene["robot"].body_names,
                      physx=cfg.sim.physx.to_dict())
        if len(rows) > 20:
            steady_wall = sum(step_times[20:])
            steady_overhead = sum(r["diagnostic_s"] for r in rows[20:])
            result["steady"] = dict(warmup_steps=20, steps=len(rows) - 20, wall_s=steady_wall,
                raw_env_steps_per_s=args.num_envs * (len(rows) - 20) / steady_wall,
                adjusted_env_steps_per_s=args.num_envs * (len(rows) - 20) / (steady_wall - steady_overhead),
                checker_ms_per_step=1000 * sum(r["checker_s"] for r in rows[20:]) / (len(rows) - 20))
        (args.out / "profile.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(json.dumps(result, indent=2, default=str), flush=True)
    except Exception:
        traceback.print_exc()
        (args.out / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
