"""A-T4-6 throughput (TASK_T4.md §11): reset-inclusive env-steps/s of one preset, no learning.

Random N(0, 1) actions (the init policy's exploration scale) make resets frequent, so the payload reset event,
goal filter and diagnostics recorder are all exercised. Compare train-t4 vs train-t3 and train-t4s vs train-t1t2,
each in its own process with the same seeds. Env-only; PPO update time is not included.
"""

import argparse
import json
from pathlib import Path
import time

IDS = {"train-t1t2": "T1T2", "train-t3": "T3", "train-t4s": "T4S", "train-t4": "T4"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(IDS), required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env = None
    result = dict(status="started", preset=args.preset, num_envs=args.num_envs, steps=args.steps)
    try:
        import gymnasium as gym
        import torch
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS

        cfg = PRESETS[args.preset]()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        env = gym.make(f"RobotLab-Isaac-Suite-Train-{IDS[args.preset]}-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset(seed=17)
        gen = torch.Generator(device=env.device).manual_seed(1781)
        resets = [0]

        def run(k):
            for _ in range(k):
                env.step(torch.randn(env.num_envs, 22, device=env.device, generator=gen))
                resets[0] += int(env.reset_buf.sum())

        with torch.inference_mode():
            run(args.warmup)
            resets[0] = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(args.steps)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        result.update(status="passed", wall_s=wall, env_steps_per_s=args.num_envs * args.steps / wall,
                      ms_per_step=1e3 * wall / args.steps, resets_per_step=resets[0] / args.steps)
        if "payload" in env.event_manager.active_terms.get("reset", []):
            term = env.event_manager.get_term_cfg("payload").func
            result["payload_setter"] = dict(calls=term.setter_calls, mean_ms=1e3 * term.setter_s / max(term.setter_calls, 1))
        sampler = env.command_manager.get_term("tcp_target").sampler
        result["sampler"] = sampler.rates()
        print(json.dumps(result, indent=1), flush=True)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"throughput_{args.preset}.json").write_text(json.dumps(result, indent=1) + "\n")
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
