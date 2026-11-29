"""Build the T4 payload feasibility artifact (TASK_T4.md v0.9.1 §6): conservative static arm-torque screen.

Needs the Isaac image with a SimulationApp (2 envs, no stepping): the resolved effective effort limits of the
composed articulation and the authored USD mass properties are read from the live stage. The torque model is
walk_reach.payload.ArmStatics (independent gravity calculation; cross-checked against PhysX in A-T4-2).

Goal sets (all hash-checked inputs): T3 train pool, T3 eval pool, T1 targets (joint_space_sample_rad at the
nominal base offset b_nom) and T2 evaluation targets (the frozen T2 map's witness posture of each target voxel:
arm_q, dh, pitch, roll 0). Writes payload_feasibility.npz (+ .json coverage report) to --out.

Run: LAUNCH_TASK=t3 evaluation/diagnostics/launch.sh gpu payload-feasibility 1800 evaluation/build_payload_feasibility.py
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "repos/robot_lab/logs"
T2_MAP = LOGS / "t2/diag-reach-A1-v04r3-20261113T084127Z-1d029cc2/artifacts/reachability_T2_protocol.npz"
T1_TARGETS = LOGS / "t3/diag-t1v2-validate-20261123T204134Z-26af8a39/artifacts/validation/targets.json"
LEVELS = (0.5, 1.0, 1.5, 2.0, 2.5)
BANDS = ("low", "mid", "high", "outside")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    parser.add_argument("--arm-strength", type=float, default=1.0,
                        help="k: arm motor strength; the screen uses k * resolved effort limits (stored as tau_max)")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env = None
    report = dict(status="started")
    try:
        import gymnasium as gym
        import numpy as np
        import omni.usd
        import torch
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.reach_height import protocol as T2P
        from robot_lab.tasks.manager_based.manipulation.reach_height import sampler as T2S
        from robot_lab.tasks.manager_based.manipulation.walk_reach import payload as PL
        from robot_lab.tasks.manager_based.manipulation.walk_reach import pool as POOL
        from robot_lab.tasks.manager_based.manipulation.walk_reach import protocol as P
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS
        from robot_lab.tasks.manager_based.manipulation.walk_reach.payload_runtime import ARM_JOINTS

        cfg = PRESETS["train-t4"]()
        cfg.scene.num_envs = 2
        cfg.sim.device = args.device
        cfg.payload.filter_goals = False        # the artifact does not exist yet
        env = gym.make("RobotLab-Isaac-Suite-Train-T4-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        robot = env.scene["robot"]
        arm = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
        tau_max_resolved = robot.data.joint_effort_limits[0, arm].double().cpu()
        if not 0 < args.arm_strength <= 1:
            raise ValueError(f"--arm-strength must be in (0, 1], got {args.arm_strength}")
        tau_max = args.arm_strength * tau_max_resolved
        link06 = robot.find_bodies([cfg.payload.body_name])[0]
        model = PL.usd_arm_inertia(omni.usd.get_context().get_stage(), "/World/envs/env_0/Robot")
        gripper = robot.find_joints(["jointGripper"])[0][0]
        model.update(gripper_q=float(robot.data.default_joint_pos[0, gripper]),
                     payload_point=[float(v) for v in cfg.payload.tcp_offset_m])
        physx_mass = robot.root_physx_view.get_masses()[0]
        body_ids = [robot.body_names.index(b) for b in PL.ARM_BODIES]
        mass_check = [abs(float(physx_mass[i]) - m) for i, m in zip(body_ids, model["mass"])]
        if max(mass_check) > 1e-6:
            raise ValueError(f"USD arm masses differ from PhysX: {mass_check}")
        statics = PL.ArmStatics(model, device="cpu")

        # ---- goal sets (postures g = (q_arm, b))
        train, train_meta = POOL.load(str(LOGS / "t3" / P.POOL_FILES["train"]), P.TRAIN_POOL_SHA256)
        evalp, eval_meta = POOL.load(str(LOGS / "t3" / P.POOL_FILES["eval"]), P.EVAL_POOL_SHA256)
        raw = T1_TARGETS.read_bytes()
        if hashlib.sha256(raw).hexdigest() != P.T1_EVAL_TARGETS_SHA256:
            raise ValueError("T1 target file hash differs")
        t1 = json.loads(raw)
        if sha(T2_MAP) != P.T2_MAP_SHA256:
            raise ValueError("T2 map hash differs")
        rs = T2S.ReachableSet.load(str(T2_MAP))
        t2, t2_meta = T2S.eval_target_set(rs, P.T2_EVAL_SEED, P.T2_MAP_SHA256)
        if t2_meta["targets_sha256"] != P.T2_EVAL_SET_SHA256:
            raise ValueError("Regenerated T2 evaluation set differs")
        with np.load(T2_MAP, allow_pickle=False) as d:
            arm_q, dh, pitch = d["arm_q"], d["dh"], d["pitch"]
        v = np.asarray(t2["voxel"])
        sets = dict(
            train=np.c_[train["q_arm"], train["b"]],
            eval=np.c_[evalp["q_arm"], evalp["b"]],
            t1=np.array([t["joint_space_sample_rad"] + list(P.B_NOM) for t in t1["targets"]]),
            t2=np.c_[arm_q[v], dh[v], pitch[v], np.zeros(len(v))])
        modes = dict(train=np.asarray(train["mode"]), eval=np.asarray(evalp["mode"]),
                     t1=np.zeros(len(sets["t1"]), dtype=int), t2=np.zeros(len(sets["t2"]), dtype=int))
        m_max, band, height = {}, {}, {}
        for name, g in sets.items():
            gt = torch.as_tensor(g, dtype=torch.float64)
            m_max[name] = torch.cat([statics.m_max(chunk, tau_max) for chunk in gt.split(4096)]).numpy()
            p, _ = statics.fk.tcp_pose(gt[:, :6], gt[:, 6:])
            height[name] = p[:, 2].numpy() + P.H_T_M
            b = T2P.band_index(height[name])
            band[name] = np.where(b < 0, 3, b)
        home = torch.as_tensor(sets["train"][[0]], dtype=torch.float64)
        if int(train["mode"][0]) != 0:
            raise ValueError("Pool node 0 is not home")
        home_m_max = statics.m_max(home, tau_max).numpy()
        a_home, u_home = statics.torques(home)

        # ---- coverage report (fraction of goals with m_max >= level), by set, mode and height band
        def coverage(mask, values):
            n = int(mask.sum())
            return dict(n=n, **{f"{lv:g}": (float((values[mask] >= lv).mean()) if n else None) for lv in LEVELS},
                        invalid_at_0=(float((values[mask] < 0).mean()) if n else None))

        table = {}
        for name in sets:
            entry = dict(all=coverage(np.ones(len(m_max[name]), bool), m_max[name]))
            for k, bn in enumerate(BANDS):
                entry[f"band_{bn}"] = coverage(band[name] == k, m_max[name])
            for mode in sorted(set(modes[name].tolist())):
                label = "home" if mode == 0 and name in ("train", "eval") else (f"M{mode}" if mode else "all_targets")
                entry[f"mode_{label}"] = coverage(modes[name] == mode, m_max[name])
                for k, bn in enumerate(BANDS):
                    entry[f"mode_{label}_band_{bn}"] = coverage((modes[name] == mode) & (band[name] == k), m_max[name])
            table[name] = entry
        stops = []
        if float(home_m_max[0]) < 2.0:
            stops.append(f"home m_max {float(home_m_max[0]):.3f} kg < 2.0 kg")
        for name in sets:
            for bn in BANDS[:3]:
                c = table[name][f"band_{bn}"]
                if c["n"] and c["2"] < 0.5:
                    stops.append(f"{name} band {bn}: coverage at 2.0 kg {c['2']:.3f} < 0.5")

        arrays = dict(train_m_max=m_max["train"].astype(np.float32), eval_m_max=m_max["eval"].astype(np.float32),
                      t1_target_ids=np.array([t["target_id"] for t in t1["targets"]]),
                      t1_m_max=m_max["t1"].astype(np.float32),
                      t2_target_ids=np.asarray(t2["target_id"]), t2_m_max=m_max["t2"].astype(np.float32),
                      home_m_max=home_m_max.astype(np.float32), tau_max=tau_max.numpy(),
                      tau_max_resolved=tau_max_resolved.numpy(),
                      train_height_band=band["train"].astype(np.int8), eval_height_band=band["eval"].astype(np.int8),
                      t1_height_band=band["t1"].astype(np.int8), t2_height_band=band["t2"].astype(np.int8))
        usd = cfg.scene.robot.spawn.usd_path
        usd_host = ROOT / Path(usd).relative_to("/workspace") if usd.startswith("/workspace") else Path(usd)
        meta = dict(
            artifact="t4-payload-feasibility", task_protocol="TASK_T4 v0.9.1 §6", version=1,
            config=dict(fraction=PL.FEASIBLE_FRACTION, arm_strength=args.arm_strength,
                        m_cap_kg=PL.M_CAP_KG, segment_points=PL.SEGMENT_POINTS, levels=list(LEVELS),
                        payload_point=model["payload_point"], com_offset=[0.0, 0.0, 0.0],
                        gravity_m_s2=PL.GRAVITY_M_S2, tau_max_source="robot.data.joint_effort_limits (resolved, composed)",
                        height_bands=[list(b) for b in T2P.BANDS] + [["outside", None, None]]),
            model=model, link06_body_index=int(link06[0]), joint_names=ARM_JOINTS,
            inputs=dict(train_pool_sha256=P.TRAIN_POOL_SHA256, eval_pool_sha256=P.EVAL_POOL_SHA256,
                        t1_targets_sha256=P.T1_EVAL_TARGETS_SHA256, t2_map_sha256=P.T2_MAP_SHA256,
                        t2_eval_set_sha256=P.T2_EVAL_SET_SHA256, kinematics_sha256=P.KINEMATICS_SHA256,
                        robot_usd=usd, robot_usd_sha256=sha(usd_host) if usd_host.exists() else None),
            physx_mass_check_max_abs=max(mass_check),
            home=dict(m_max=float(home_m_max[0]), a=a_home[0].tolist(), u=u_home[0].tolist()),
            notes=["Static screen only: acceleration torques ignored; not a task boundary (the policy may choose "
                   "another base posture).", "m_max = -1: infeasible at m = 0.",
                   "T2 targets use the frozen map's witness posture of the target voxel."])
        meta["arrays_sha256"] = PL.arrays_digest(arrays)
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / "payload_feasibility.npz"
        np.savez_compressed(out, metadata=np.array(json.dumps(meta, sort_keys=True)), **arrays)
        report.update(status="stop" if stops else "passed", stops=stops, file=str(out), file_sha256=sha(out),
                      arrays_sha256=meta["arrays_sha256"], home=meta["home"], tau_max=tau_max.tolist(),
                      arm_strength=args.arm_strength, tau_max_resolved=tau_max_resolved.tolist(),
                      link06_body_index=int(link06[0]), coverage=table, model_mass=model["mass"],
                      physx_mass_check_max_abs=max(mass_check))
        print(json.dumps({k: v for k, v in report.items() if k != "coverage"}, indent=1), flush=True)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "payload_feasibility.json").write_text(json.dumps(report, indent=1) + "\n")
        if env is not None:
            env.close()
        app.close()
    if report["status"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
