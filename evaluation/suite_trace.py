"""Fresh-process suite regression trace. No import-path overrides or learned controller.

Persist raw array bytes (through .npz) and compare every array against --reference, allowing new rewards.
Use a separate diagnostic launch for each preset; references are retained outside git.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("t1", "t2", "train-t1", "train-t1t2", "train-t3", "train-t4s", "train-t4",
                                                 "train-t1-dr-teacher", "train-t1-dr-student"),
                        required=True)
    parser.add_argument("--payload-fixed", type=float, nargs="*", help="T4 presets: fixed payload masses (kg)")
    parser.add_argument("--no-goal-filter", action="store_true",
                        help="T4 presets: disable the §6 payload goal filter (no pinned feasibility artifact yet)")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--actions", choices=("zero", "random"), default="zero")
    parser.add_argument("--contact-reasons", action="store_true")
    parser.add_argument("--strict", action="store_true", help="also compare rewards")
    parser.add_argument("--tensorboard", action="store_true", help="B-2: record/check actual component episode means")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env = None
    writer = None
    result = {"status": "started", "preset": args.preset}
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import robot_lab.tasks  # noqa: F401

        package = "robot_lab.tasks.manager_based.manipulation"
        if args.preset == "t1":
            cfg = importlib.import_module(package + ".standing_ee.env_cfg").StandingEnvCfg()
            task = "RobotLab-Isaac-T1-Standing-Unitree-B2W-Z1-v0"
        elif args.preset == "t2":
            cfg = importlib.import_module(package + ".reach_height.env_cfg").T2ReachEvalEnvCfg()
            cfg.commands.tcp_target.reachability_path = str(Path(__file__).resolve().parents[1] /
                "repos/robot_lab/logs/t2/diag-reach-A1-v04r3-20261113T084127Z-1d029cc2/artifacts/reachability_T2_protocol.npz")
            task = "RobotLab-Isaac-T2-Reach-Eval-Unitree-B2W-Z1-v0"
        else:
            cfg = importlib.import_module(package + ".walk_reach.env_cfg").PRESETS[args.preset]()
            label = {"train-t1": "T1", "train-t1t2": "T1T2", "train-t3": "T3", "train-t4s": "T4S", "train-t4": "T4",
                     "train-t1-dr-teacher": "T1-DR-Teacher", "train-t1-dr-student": "T1-DR-Student"}[args.preset]
            task = f"RobotLab-Isaac-Suite-Train-{label}-Unitree-B2W-Z1-v0"
            if args.payload_fixed is not None:
                cfg.payload.fixed = tuple(args.payload_fixed)
            if args.no_goal_filter:
                cfg.payload.filter_goals = False
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        env = gym.make(task, cfg=cfg).unwrapped
        robot = env.scene["robot"]
        cmd_name = "ee_pose" if args.preset == "t1" else "tcp_target"
        command = env.command_manager.get_term(cmd_name)
        env.reset(seed=17)
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(args.out / "tensorboard"))
        action = torch.zeros(args.num_envs, 22, device=env.device)
        generator = torch.Generator(device=env.device).manual_seed(1781)
        rows = {}

        def record(name, tensor):
            rows.setdefault(name, []).append(tensor.detach().cpu().numpy().copy())

        for step in range(args.steps):
            if args.actions == "random":
                action = torch.randn(args.num_envs, 22, device=env.device, generator=generator)
            obs, reward, terminated, truncated, _ = env.step(action)
            for name, tensor in (("observation", obs["policy"]), ("action", env.action_manager.action),
                                 ("processed_action", env.action_manager.get_term("joints").processed_actions),
                                 ("root", robot.data.root_state_w), ("q", robot.data.joint_pos),
                                 ("qd", robot.data.joint_vel), ("body", robot.data.body_state_w),
                                 ("command", command.command), ("terminated", terminated), ("truncated", truncated),
                                 ("reward", reward)):
                record(name, tensor)
            for group in obs:                       # WP1 DR presets: privileged / proprio_history groups
                if group != "policy":
                    record("observation_" + group, obs[group])
            if args.preset.startswith("train-"):
                record("velocity_command", env.command_manager.get_command("base_velocity"))
                record("goal_node", command.sampler.goal_node)
            for name in env.termination_manager.active_terms:
                record("termination_" + name, env.termination_manager.get_term(name))
                if args.contact_reasons and name in ("body_contact", "arm_contact", "ground_clearance"):
                    reasons = env.termination_manager.get_term_cfg(name).func.reasons
                    rows.setdefault("reasons_" + name, []).append(np.asarray(["|".join(r) for r in reasons]))
            if writer is not None and bool((terminated | truncated).any()):
                for name, value in env.extras.get("log", {}).items():
                    if name.startswith("SuiteReward/"):
                        if not bool(torch.isfinite(value).all()):
                            raise RuntimeError(f"Nonfinite reward component: {name}")
                        writer.add_scalar(name, float(value), step)
        arrays = {name: np.stack(values) for name, values in rows.items()}
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / "trace.npz", **arrays)
        hashes = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()}
        result.update(status="passed", steps=args.steps, num_envs=args.num_envs, array_sha256=hashes,
                      terms=env.observation_manager.active_terms,
                      dimensions=env.observation_manager.group_obs_term_dim,
                      joint_names=[robot.joint_names[i] for i in env.action_manager.get_term("joints").joint_ids],
                      resolved_effort_limits=robot.data.joint_effort_limits[0, env.action_manager.get_term("joints").joint_ids].tolist(),
                      link06_body_index=robot.find_bodies(["link06"])[0][0],
                      event_terms=env.event_manager.active_terms,
                      recorder_terms=env.recorder_manager.active_terms,
                      actuator_types={name: type(actuator).__name__ for name, actuator in robot.actuators.items()})
        if writer is not None:
            writer.close()
            writer = None
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(args.out / "tensorboard")).Reload()
            required = {"SuiteReward/" + name for name in
                        ("r_ep", "r_eo", "r_ep_star", "r_eo_star", "r_reg", "r_bv", "r_ac", "r_pb",
                         "action_rate", "action_smoothness", "alive", "power", "torque", "torque_rate")}
            tags = set(events.Tags()["scalars"])
            if not required <= tags:
                raise RuntimeError(f"Missing TensorBoard components: {sorted(required - tags)}")
            result["component_tags"] = sorted(tags)
        if args.reference:
            with np.load(args.reference, allow_pickle=False) as reference:
                ignored = set() if args.strict else {"reward"}
                expected = set(reference.files) - ignored
                actual = set(arrays) - ignored
                different = [name for name in sorted(expected & actual)
                             if reference[name].shape != arrays[name].shape
                             or reference[name].dtype != arrays[name].dtype
                             or reference[name].tobytes() != arrays[name].tobytes()]
                result.update(reference=str(args.reference), different_arrays=different,
                              missing_arrays=sorted(expected - actual), new_arrays=sorted(actual - expected))
                if different or expected != actual:
                    result["status"] = "failed"
        if args.preset.startswith("train-"):
            result["sampler"] = command.sampler.rates()
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if writer is not None:
            writer.close()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "trace.json").write_text(json.dumps(result, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close()
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
