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
    parser.add_argument("--no-goal-filter", action="store_true",
                        help="T4 presets: disable the §6 payload goal filter (no pinned feasibility artifact yet)")
    parser.add_argument("--arm-strength", type=float, default=None,
                        help="T4 presets: pinned feasibility artifact to use (payload.feasibility_arm_strength)")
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
        payload = getattr(cfg, "payload", None)
        if args.no_goal_filter and payload is not None:
            payload.filter_goals = False
        if args.arm_strength is not None and payload is not None:
            payload.feasibility_arm_strength = args.arm_strength
        result["payload_enabled"] = bool(payload is not None and payload.enabled)
        result["goal_filter"] = bool(result["payload_enabled"] and payload.filter_goals)
        result["feasibility_arm_strength"] = payload.feasibility_arm_strength if result["goal_filter"] else None
        env = gym.make(f"RobotLab-Isaac-Suite-Train-{IDS[args.preset]}-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        env.reset(seed=17)
        gen = torch.Generator(device=env.device).manual_seed(1781)
        resets = [0]

        def run(k):
            for _ in range(k):
                env.step(torch.randn(env.num_envs, 22, device=env.device, generator=gen))
                resets[0] += int(env.reset_buf.sum())

        term = env.event_manager.get_term_cfg("payload").func \
            if "payload" in env.event_manager.active_terms.get("reset", []) else None
        with torch.inference_mode():
            run(args.warmup)
            resets[0] = 0
            setter0 = (term.setter_s, term.setter_calls) if term is not None else None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(args.steps)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        result.update(status="passed", wall_s=wall, env_steps_per_s=args.num_envs * args.steps / wall,
                      ms_per_step=1e3 * wall / args.steps, resets_per_step=resets[0] / args.steps)
        if term is not None:
            calls, secs = term.setter_calls - setter0[1], term.setter_s - setter0[0]
            # Timed window only (warmup and the initial reset excluded): host-side composite + PhysX setter time.
            result["payload_setter"] = dict(calls=calls, total_s=secs, mean_ms=1e3 * secs / max(calls, 1),
                                            ms_per_env_step=1e3 * secs / args.steps, fraction_of_wall=secs / wall)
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
