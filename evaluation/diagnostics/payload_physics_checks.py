"""T4 Phase 4/5 runtime checks (TASK_T4.md v0.9.1 §11): one test per process (--test).

a2  static physics: 5 held arm configurations x m in {0, 1, 2} kg (15 envs). Steady-state arm torque change
    vs. the analytic m u(q) at the measured configuration: |error| <= max(3 %, 0.2 N m) per joint.
a3  per-env independence: 8 envs, 8 different m; each env's response matches its own m; env 0 untouched.
a4  runtime switch on the GPU pipeline at step k: response within 5 steps, setter latency, others unchanged.
a5  nominal restore: 1000 resets with random m, then m = 0 (amended criterion, TASK_T4.md §11 A-T4-5): nominal
    path bit-exact; mass and CoM position bit-exact; CoM orientation (angle) and inertia rel. error <= 1e-6; for
    bodies with isotropic principal moments (spread < 1e-6) or trace < 1e-12 kg m^2 the orientation is undefined
    and the full actor-axes tensor is compared instead (|dI| <= 1e-6 max(trace, 1e-12)); no drift over the
    per-reset series (one point per reset of all envs).
a4diag  A-T4-4 diagnosis (no pass/fail): 0->2 and 2->0 switches with a long post-switch window, per-step arm
    torque, joint deviation and link06 PhysX mass properties, against fresh constant-mass envs (0 and 2 kg).
a7  zero-action stance: 4096 envs, zero action, fixed m (2.0 kg; 0 kg as the reference), 10 s.

Primary torque signal: PhysX projected joint forces (solver output; at a held steady state they equal PhysX's
gravity compensation forces). Secondary: robot.data.applied_torque, the implicit-actuator PD estimate, which was
measured to be biased by 5-17 % in static arm holds (it is reported, not used for pass/fail). "At the measured
configuration" (PD-sag confound): the expected change is a(q_m) + m u(q_m) - a(q_0), i.e. m u(q_m) plus the
change of the arm's own gravity torque caused by the sag, both from the independent arm model.
Payload goal filtering is off in these checks (goals are irrelevant to held configurations).
"""

import argparse
import json
from pathlib import Path
import time

PRESET_ID = {"train-t4s": "RobotLab-Isaac-Suite-Train-T4S-Unitree-B2W-Z1-v0",
             "train-t4": "RobotLab-Isaac-Suite-Train-T4-Unitree-B2W-Z1-v0"}
ARM = [f"joint{i}" for i in range(1, 7)]
HOLD_STEPS, WINDOW = 400, 25
TOL_REL, TOL_ABS = 0.03, 0.2
A5_TOL, ISOTROPIC_SPREAD, TRACE_FLOOR = 1e-6, 1e-6, 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=("a2", "a3", "a4", "a4diag", "a5", "a7"), required=True)
    parser.add_argument("--preset", choices=tuple(PRESET_ID), default="train-t4s")
    parser.add_argument("--mass", type=float, default=2.0, help="a7 fixed payload mass")
    parser.add_argument("--hold-steps", type=int, default=HOLD_STEPS)
    parser.add_argument("--pre-steps", type=int, default=300, help="a4diag: hold before the switch")
    parser.add_argument("--post-steps", type=int, default=600, help="a4diag: hold after the switch")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env = None
    result = dict(status="started", test=args.test, preset=args.preset)
    try:
        import gymnasium as gym
        import omni.usd
        import torch
        import robot_lab.tasks  # noqa: F401
        from isaaclab.utils.math import matrix_from_quat
        from robot_lab.tasks.manager_based.manipulation.walk_reach import payload as PL
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS
        from robot_lab.tasks.manager_based.manipulation.walk_reach.payload_runtime import payload_term
        from robot_lab.tasks.manager_based.manipulation.walk_reach.runtime import termination_ids

        n = dict(a2=15, a3=8, a4=8, a4diag=8, a5=8, a7=4096)[args.test]
        cfg = PRESETS[args.preset]()
        cfg.scene.num_envs = n
        cfg.sim.device = args.device
        cfg.payload.filter_goals = False
        cfg.payload.switch_enabled = args.test in ("a4", "a4diag")
        cfg.payload.fixed = (args.mass,) if args.test == "a7" else ((0.0,) if args.test != "a5" else ())
        if args.test != "a7":
            # Deterministic nominal reset and no terminations: held configurations are measured, not scored.
            cfg.events.root.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
            cfg.events.joints.params["position_range"] = (0.0, 0.0)
            # ground_clearance stays: the reward's wheel-contact model uses its collider model. Any reset during a
            # hold fails the check (hold_resets below).
            for name in ("fall_tilt", "fall_height", "body_contact", "arm_contact", "invalid_state", "walk_away"):
                setattr(cfg.terminations, name, None)
        env = gym.make(PRESET_ID[args.preset], cfg=cfg).unwrapped
        robot = env.scene["robot"]
        dev = env.device
        term = payload_term(env)
        arm = robot.find_joints(ARM, preserve_order=True)[0]
        default_arm = robot.data.default_joint_pos[:, arm]
        result.update(link06_body_index=term.body, num_envs=n,
                      tau_max_arm=robot.data.joint_effort_limits[0, arm].tolist(),
                      arm_stiffness=robot.data.joint_stiffness[0, arm].tolist(),
                      arm_damping=robot.data.joint_damping[0, arm].tolist(),
                      arm_friction_coeff=getattr(robot.data, "joint_friction_coeff", robot.data.default_joint_friction_coeff)[0, arm].tolist(),
                      arm_armature=robot.data.joint_armature[0, arm].tolist())
        model = PL.usd_arm_inertia(omni.usd.get_context().get_stage(), "/World/envs/env_0/Robot")
        model.update(gripper_q=float(robot.data.default_joint_pos[0, robot.find_joints(["jointGripper"])[0][0]]),
                     payload_point=list(cfg.payload.tcp_offset_m))
        statics = PL.ArmStatics(model, device=dev)
        view = robot.root_physx_view
        try:
            view.get_dof_projected_joint_forces()
            projected = True
        except Exception as exc:   # tensor API without this getter
            projected = False
            result["projected_forces_error"] = f"{type(exc).__name__}: {exc}"

        def b_measured():
            R = matrix_from_quat(robot.data.root_quat_w).double()
            pitch = torch.asin((-R[:, 2, 0]).clamp(-1, 1))
            roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
            return torch.stack([torch.zeros_like(pitch), pitch, roll], dim=1)

        def hold_action(q_arm):
            a = torch.zeros(n, 22, device=dev)
            a[:, 16:22] = q_arm - default_arm
            return a

        hold_resets = [0]

        def run(action, steps, record=True):
            rows = dict(tau=[], q=[], proj=[], b=[], grav=[], qd=[], base_v=[])
            for _ in range(steps):
                env.step(action)
                hold_resets[0] += int(env.reset_buf.sum())
                if record:
                    rows["tau"].append(robot.data.applied_torque[:, arm].double().clone())
                    rows["q"].append(robot.data.joint_pos[:, arm].double().clone())
                    rows["b"].append(b_measured())
                    rows["grav"].append(view.get_gravity_compensation_forces()[:, [6 + j for j in arm]].double().to(dev))
                    rows["qd"].append(robot.data.joint_vel[:, arm].double().clone())
                    rows["base_v"].append(torch.cat([robot.data.root_lin_vel_w, robot.data.root_ang_vel_w], 1).double())
                    if projected:
                        rows["proj"].append(view.get_dof_projected_joint_forces()[:, arm].double().to(dev).clone())
            return {k: torch.stack(v) for k, v in rows.items() if v}

        signal = "proj" if projected else "tau"

        def steady(rows, key):
            return rows[key][-WINDOW:].mean(dim=0)

        def compare(delta, expected):
            err = (delta - expected).abs()
            tol = torch.maximum(TOL_REL * expected.abs(), torch.full_like(expected, TOL_ABS))
            return err, bool((err <= tol).all())

        def analytic(rows):
            g = torch.cat([steady(rows, "q"), steady(rows, "b")], dim=1)
            return statics.torques(g)

        def configs():
            cmd = env.command_manager.get_term("tcp_target")
            m2 = (cmd.pool.mode == 2).nonzero(as_tuple=True)[0]
            picks = [cmd.pool.home] + [int(m2[int(f * (len(m2) - 1))]) for f in (0.0, 0.33, 0.66, 1.0)]
            return picks, cmd.pool.g[picks, :6].to(dev)

        env.reset()
        if args.test == "a2":
            nodes, q_cfg = configs()
            masses = torch.tensor([0.0, 1.0, 2.0], device=dev).repeat(5)
            q_target = q_cfg.repeat_interleave(3, dim=0)
            term.apply(torch.arange(n, device=dev), masses)
            rows = run(hold_action(q_target), args.hold_steps)
            a, u = analytic(rows)
            grav = steady(rows, "grav")
            result["physx_gravity_compensation"] = [dict(env=i, mass=float(masses[i]), physx=grav[i].tolist(),
                                                         model=(a[i] + masses[i] * u[i]).tolist(),
                                                         measured_tau=steady(rows, "tau")[i].tolist(),
                                                         projected=steady(rows, "proj")[i].tolist() if projected else None)
                                                    for i in range(n)]
            result["window_motion"] = dict(qd_abs_max=rows["qd"][-WINDOW:].abs().max().item(),
                                           base_lin_vel_abs_max=rows["base_v"][-WINDOW:, :, :3].abs().max().item(),
                                           base_ang_vel_abs_max=rows["base_v"][-WINDOW:, :, 3:].abs().max().item(),
                                           q_std_per_env=rows["q"][-WINDOW:].std(dim=0).max(dim=1).values.tolist())
            cases, ok_all = [], True
            for c in range(5):
                ref = 3 * c
                for k, m in ((1, 1.0), (2, 2.0)):
                    i = ref + k
                    expected = a[i] + m * u[i] - a[ref]           # m u(q_m) + sag change of the arm's own weight
                    d = steady(rows, signal)[i] - steady(rows, signal)[ref]
                    err, ok = compare(d, expected)
                    d_est = steady(rows, "tau")[i] - steady(rows, "tau")[ref]
                    cases.append(dict(config=c, pool_node=nodes[c], mass=m, signal=signal, delta=d.tolist(),
                                      expected=expected.tolist(), m_u=(m * u[i]).tolist(), abs_error=err.tolist(),
                                      passed=ok, delta_applied_torque_estimate=d_est.tolist(),
                                      abs_error_applied_torque_estimate=(d_est - expected).abs().tolist(),
                                      sag_rad=(steady(rows, "q")[i] - steady(rows, "q")[ref]).tolist()))
                    ok_all &= ok
            arm_model = [dict(config=c, measured=steady(rows, signal)[3 * c].tolist(), a_model=a[3 * c].tolist(),
                              applied_torque_estimate=steady(rows, "tau")[3 * c].tolist()) for c in range(5)]
            settle = rows["q"][-WINDOW:].std(dim=0).max().item()
            result.update(status="passed" if ok_all else "failed", cases=cases, arm_model_m0=arm_model,
                          steady_q_std_max_rad=settle)
        elif args.test == "a3":
            masses = torch.tensor([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0], device=dev)
            q_home = configs()[1][:1].repeat(n, 1)
            action = hold_action(q_home)
            passes = []
            for k in range(3):                                  # zero, zero (reproducibility), payload
                env.reset()
                if k == 2:
                    term.apply(torch.arange(1, n, device=dev), masses[1:])
                passes.append(run(action, args.hold_steps))
            noise = (passes[1][signal] - passes[0][signal]).abs().max().item()
            untouched = (passes[2][signal][:, 0] - passes[1][signal][:, 0]).abs().max().item()
            a, u = analytic(passes[2])
            a0, _ = analytic(passes[1])
            cases, ok_all = [], True
            for i in range(1, n):
                d = steady(passes[2], signal)[i] - steady(passes[1], signal)[i]
                expected = a[i] + masses[i] * u[i] - a0[i]
                err, ok = compare(d, expected)
                cases.append(dict(env=i, mass=float(masses[i]), signal=signal, delta=d.tolist(),
                                  expected=expected.tolist(), abs_error=err.tolist(), passed=ok))
                ok_all &= ok
            readback = view.get_masses()[:, term.body]
            env0_nominal = bool(torch.equal(readback[0], term.nominal_mass[0]))
            ok_all &= env0_nominal and untouched <= noise
            result.update(status="passed" if ok_all else "failed", cases=cases, reset_reproducibility_max_nm=noise,
                          untouched_env0_max_change_nm=untouched, env0_mass_nominal_exact=env0_nominal,
                          readback_mass_link06=readback.tolist())
        elif args.test == "a4":
            q_home = configs()[1][:1].repeat(n, 1)
            action = hold_action(q_home)
            start = torch.tensor([0, 0, 0, 0, 2, 2, 0, 0], dtype=torch.float32, device=dev)
            after = torch.tensor([2, 2, 2, 2, 0, 0, 0, 0], dtype=torch.float32, device=dev)
            term.apply(torch.arange(n, device=dev), start)
            pre = run(action, args.hold_steps)
            switched = torch.arange(6, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            term.switch(switched, after[:6])
            torch.cuda.synchronize()
            latency = time.perf_counter() - t0
            post = run(action, args.hold_steps)
            a, u = analytic(post)
            a0, u0 = analytic(pre)                             # pre-switch state: own a and u
            base = steady(pre, signal)
            cases, ok_all = [], True
            for i in range(6):
                dm = float(after[i] - start[i])
                expected = a[i] + after[i] * u[i] - (a0[i] + start[i] * u0[i])
                j = int((dm * u[i]).abs().argmax())
                change = (post[signal][:, i, j] - base[i, j]) / expected[j]
                first = lambda frac: next((k + 1 for k, v in enumerate(change.tolist()) if v >= frac), None)  # noqa: E731
                err, ok_ss = compare(steady(post, signal)[i] - base[i], expected)
                ok = ok_ss and first(0.1) is not None and first(0.1) <= 5
                cases.append(dict(env=i, mass_from=float(start[i]), mass_to=float(after[i]), joint=ARM[j],
                                  steps_to_10pct=first(0.1), steps_to_50pct=first(0.5), steps_to_90pct=first(0.9),
                                  first_10_steps_fraction=change[:10].tolist(), steady_abs_error=err.tolist(),
                                  steady_passed=ok_ss, passed=ok))
                ok_all &= ok
            others = (post[signal][:, 6:] - base[6:]).abs().max().item()
            pre_drift = (pre[signal][-WINDOW:, 6:] - base[6:]).abs().max().item()
            ok_all &= others <= max(10 * pre_drift, 1e-3)
            result.update(status="passed" if ok_all else "failed", cases=cases, setter_latency_s=latency,
                          untouched_envs_max_change_nm=others, untouched_pre_window_drift_nm=pre_drift)
        elif args.test == "a4diag":
            if 1 + args.pre_steps + args.post_steps >= int(env.max_episode_length):
                raise ValueError("pre + post steps must end before the episode time-out (would re-run the payload event)")
            q_home = configs()[1][:1].repeat(n, 1)
            action = hold_action(q_home)
            # envs 0,1: 0 -> 2 kg; 2,3: 2 -> 0 kg; 4,5: constant 0 kg (never written); 6,7: constant 2 kg.
            start = torch.tensor([0, 0, 2, 2, 0, 0, 2, 2], dtype=torch.float32, device=dev)
            after = torch.tensor([2, 2, 0, 0, 0, 0, 2, 2], dtype=torch.float32, device=dev)
            ref = {0: 6, 1: 7, 2: 4, 3: 5}
            body = term.body

            def props():
                return (view.get_masses()[:, body].double().clone(), view.get_coms()[:, body].double().clone(),
                        view.get_inertias()[:, body].double().clone())

            def run_diag(steps):
                rows = dict(proj=[], tau=[], q=[], q_all=[], b=[], z=[], mass=[], com=[], inertia=[])
                for _ in range(steps):
                    env.step(action)
                    hold_resets[0] += int(env.reset_buf.sum())
                    rows["proj"].append(view.get_dof_projected_joint_forces()[:, arm].double().to(dev).clone())
                    rows["tau"].append(robot.data.applied_torque[:, arm].double().clone())
                    rows["q"].append(robot.data.joint_pos[:, arm].double().clone())
                    rows["q_all"].append(robot.data.joint_pos.double().clone())
                    rows["b"].append(b_measured())
                    rows["z"].append(robot.data.root_pos_w[:, 2].double().clone())
                    mass, com, inertia = props()
                    rows["mass"].append(mass.to(dev))
                    rows["com"].append(com.to(dev))
                    rows["inertia"].append(inertia.to(dev))
                return {k: torch.stack(v) for k, v in rows.items()}

            term.apply(torch.arange(n, device=dev), start)
            pre = run_diag(args.pre_steps)
            loaded = props()                                   # 2 kg envs before the switch (written composite)
            switched = torch.arange(4, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            term.switch(switched, after[:4])
            torch.cuda.synchronize()
            latency = time.perf_counter() - t0
            at_switch = props()                                # read back before any physics step
            post = run_diag(args.post_steps)
            nominal = (term.nominal_mass.double(), term.nominal_com.double(), term.nominal_inertia.double())
            masses_all, coms_all, inertias_all = view.get_masses(), view.get_coms(), view.get_inertias()

            def prop_check(read, target, envs):
                return dict(mass_exact=bool(torch.equal(read[0][envs], target[0][envs])),
                            com_exact=bool(torch.equal(read[1][envs], target[1][envs])),
                            inertia_exact=bool(torch.equal(read[2][envs], target[2][envs])),
                            mass_max_abs=(read[0][envs] - target[0][envs]).abs().max().item(),
                            com_pos_max_abs=(read[1][envs, :3] - target[1][envs, :3]).abs().max().item(),
                            com_quat_max_abs=(read[1][envs, 3:] - target[1][envs, 3:]).abs().max().item(),
                            inertia_max_abs=(read[2][envs] - target[2][envs]).abs().max().item())

            unload, load = [2, 3], [0, 1]
            loaded_ref = tuple(x[[6, 7]] for x in loaded)      # 2 kg composite as read on the constant-2 kg envs
            props_report = dict(
                unload_at_switch_vs_nominal=prop_check(at_switch, nominal, unload),
                unload_post_step1_vs_nominal=prop_check(tuple(post[k][0].cpu() for k in ("mass", "com", "inertia")),
                                                        nominal, unload),
                unload_final_vs_nominal=prop_check(tuple(post[k][-1].cpu() for k in ("mass", "com", "inertia")),
                                                   nominal, unload),
                load_at_switch_vs_const2=prop_check(tuple(x[[0, 1]] for x in at_switch), loaded_ref, [0, 1]),
                all_bodies_unload_vs_startup=dict(
                    mass_exact=bool(torch.equal(masses_all[unload], term.startup_masses[unload])),
                    com_pos_exact=bool(torch.equal(coms_all[unload, :, :3], term.startup_coms[unload, :, :3])),
                    inertia_max_abs=(inertias_all[unload] - term.startup_inertias[unload]).abs().max().item()),
                link06_mass_series_unload_unique=sorted(set(post["mass"][:, unload].flatten().tolist())))
            a, u = analytic(post)
            a0, u0 = analytic(pre)                             # pre-switch state: own a and u
            base = steady(pre, "proj")
            cases = []
            for i, r in ref.items():
                d_ref = (post["proj"][:, i] - post["proj"][:, r]).abs().max(dim=1).values     # vs constant-mass env
                dq_ref = (post["q"][:, i] - post["q"][:, r]).abs().max(dim=1).values
                dq_all_ref = (post["q_all"][:, i] - post["q_all"][:, r]).abs().max(dim=1).values

                def settled(series, tol):
                    bad = (series > tol).nonzero(as_tuple=True)[0]
                    return 0 if len(bad) == 0 else (int(bad[-1]) + 1 if int(bad[-1]) + 1 < len(series) else None)

                expected = a[i] + after[i] * u[i] - (a0[i] + start[i] * u0[i])
                err_end, ok_end = compare(steady(post, "proj")[i] - base[i], expected)
                windows = {}
                for end in (25, 50, 100, 200, 400, args.post_steps):
                    if end <= args.post_steps:
                        w = post["proj"][end - WINDOW:end, i].mean(dim=0)
                        e_k = (w - base[i] - expected).abs()
                        windows[str(end)] = dict(max_abs_error_vs_a4_expected=e_k.max().item(),
                                                 max_abs_vs_const_env=(w - post["proj"][end - WINDOW:end, r].mean(dim=0)).abs().max().item())
                cases.append(dict(
                    env=i, ref_env=r, mass_from=float(start[i]), mass_to=float(after[i]),
                    steps_to_within_const_env={str(t): settled(d_ref, t) for t in (0.2, 0.05, 0.01, 0.001)},
                    final25_vs_const_env_abs=(post["proj"][-WINDOW:, i].mean(0) - post["proj"][-WINDOW:, r].mean(0)).abs().tolist(),
                    final_q_arm_vs_const_env_rad=dq_ref[-1].item(), final_q_all_vs_const_env_rad=dq_all_ref[-1].item(),
                    q_all_vs_const_env_argmax_joint=robot.joint_names[int((post["q_all"][-1, i] - post["q_all"][-1, r]).abs().argmax())],
                    pitch_vs_const_env_rad=(post["b"][-1, i, 1] - post["b"][-1, r, 1]).item(),
                    z_vs_const_env_m=(post["z"][-1, i] - post["z"][-1, r]).item(),
                    a4_criterion_at_end=dict(abs_error=err_end.tolist(), passed=ok_end),
                    window_errors=windows,
                    peak_abs_dtau_post=(post["proj"][:, i] - base[i]).abs().max(dim=0).values.tolist(),
                    q_arm_dev_from_target_final_rad=(post["q"][-1, i] - q_home[i]).abs().max().item()))
            pre_match = (pre["proj"][-WINDOW:, 2:4].mean(0) - pre["proj"][-WINDOW:, 6:8].mean(0)).abs().max().item()
            result.update(status="diagnostic", pre_steps=args.pre_steps, post_steps=args.post_steps,
                          setter_latency_s=latency, cases=cases, mass_properties=props_report,
                          pre_switch_2kg_envs_vs_const2_max_abs_nm=pre_match)
            args.out.mkdir(parents=True, exist_ok=True)
            import numpy as np
            np.savez_compressed(args.out / "payload_a4diag_series.npz",
                                **{f"pre_{k}": v.cpu().numpy() for k, v in pre.items()},
                                **{f"post_{k}": v.cpu().numpy() for k, v in post.items()},
                                q_home=q_home.cpu().numpy(), start=start.cpu().numpy(), after=after.cpu().numpy())
        elif args.test == "a5":
            # Round-trip characterization: write the startup buffers back k times and read after each write.
            ids_cpu = torch.arange(n)
            trips = []
            for _ in range(3):
                before = (view.get_coms().clone(), view.get_inertias().clone())
                view.set_coms(before[0].clone(), ids_cpu)
                view.set_inertias(before[1].clone(), ids_cpu)
                after = (view.get_coms().clone(), view.get_inertias().clone())
                trips.append(dict(com_fixed_point=bool(torch.equal(after[0], before[0])),
                                  inertia_fixed_point=bool(torch.equal(after[1], before[1])),
                                  com_max_change=(after[0] - before[0]).abs().max().item(),
                                  inertia_max_change=(after[1] - before[1]).abs().max().item()))
            result["round_trips_of_readback"] = trips
            env.reset()
            first = (term.startup_masses, term.startup_coms, term.startup_inertias)
            I0 = first[2].double().reshape(n, -1, 3, 3)
            eig0 = torch.linalg.eigvalsh(0.5 * (I0 + I0.transpose(-1, -2)))
            trace0 = eig0.sum(dim=-1)
            spread0 = (eig0.max(dim=-1).values - eig0.min(dim=-1).values) / eig0.abs().max(dim=-1).values.clamp_min(1e-300)
            degenerate = (spread0 < ISOTROPIC_SPREAD) | (trace0 < TRACE_FLOOR)          # (env, body)
            # A-T4-5 (amended 2026-11-29): body-frame inertia tensor I = R diag(d) R^T, all bodies, one scale.
            inertia_scale = trace0.clamp_min(TRACE_FLOOR)

            def quat_angle(qa, qb):
                """Rotation angle between unit quaternions (xyzw), sign-invariant, in float64."""
                qa, qb = qa.double(), qb.double()
                va, wa, vb, wb = qa[..., :3], qa[..., 3:], qb[..., :3], qb[..., 3:]
                v = wa * vb - wb * va - torch.cross(va, vb, dim=-1)
                w = (qa * qb).sum(dim=-1).abs()
                return 2 * torch.atan2(v.norm(dim=-1), w)

            def errors(m, c, I, rm, rc, rI):
                """Per (env, body) errors of a readback (m, c, I) against a reference (rm, rc, rI)."""
                mass_rel = (m.double() - rm.double()).abs() / rm.double().abs().clamp_min(1e-300)
                com_abs = (c[..., :3].double() - rc[..., :3].double()).abs().max(dim=-1).values
                angle = torch.where(degenerate, torch.zeros_like(com_abs), quat_angle(c[..., 3:], rc[..., 3:]))
                dI = (I.double() - rI.double()).reshape(n, -1, 9).abs().max(dim=-1).values
                return mass_rel, com_abs, angle, dI / inertia_scale

            series = []
            written_ok, max_inertia_diff, max_com_diff = True, 0.0, 0.0
            resets = 0
            for _ in range(125):
                env.reset()
                resets += n
                m, c, I = view.get_masses(), view.get_coms(), view.get_inertias()
                ev = errors(m, c, I, term.masses, term.coms, term.inertias)       # readback vs written values
                zero = (term.mass == 0).cpu()
                point = dict(resets=resets, written_mass_rel=ev[0].max().item(), written_com_pos_abs_m=ev[1].max().item(),
                             written_com_angle_rad=ev[2].max().item(), written_inertia_rel=ev[3].max().item(),
                             zero_mass_envs=int(zero.sum()))
                if zero.any():                                                  # m = 0 envs vs the nominal state
                    en = errors(m, c, I, first[0], first[1], first[2])
                    point.update(nominal_mass_rel=en[0][zero].max().item(), nominal_com_pos_abs_m=en[1][zero].max().item(),
                                 nominal_com_angle_rad=en[2][zero].max().item(), nominal_inertia_rel=en[3][zero].max().item())
                series.append(point)
                if not torch.equal(m, term.masses) and "first_mass_mismatch" not in result:
                    bad = (m != term.masses).nonzero().tolist()[:6]
                    result["first_mass_mismatch"] = dict(reset=resets, entries=[
                        dict(env=e, body=robot.body_names[k], read=float(m[e, k]), buffer=float(term.masses[e, k]))
                        for e, k in bad])
                written_ok &= bool(torch.equal(m, term.masses))
                max_com_diff = max(max_com_diff, (c - term.coms).abs().max().item())
                max_inertia_diff = max(max_inertia_diff, (I - term.inertias).abs().max().item())
            sampled = term.mass.tolist()
            term.apply(torch.arange(n, device=dev), torch.zeros(n, device=dev))
            m, c, I = view.get_masses(), view.get_coms(), view.get_inertias()
            identity = dict(mass=bool(torch.equal(term.masses, first[0])), com=bool(torch.equal(term.coms, first[1])),
                            inertia=bool(torch.equal(term.inertias, first[2])))
            result["identity_path_written_values_exact"] = identity
            result["readback_vs_nominal_max_abs"] = dict(
                link06_com_position=(c[:, term.body, :3] - term.nominal_com[:, :3]).abs().max().item(),
                link06_com_quat=(c[:, term.body, 3:] - term.nominal_com[:, 3:]).abs().max().item(),
                link06_inertia=(I[:, term.body] - term.nominal_inertia).abs().max().item(),
                all_bodies_inertia=(I - first[2]).abs().max().item())
            exact = dict(mass=bool(torch.equal(m[:, term.body], term.nominal_mass)),
                         com_position=bool(torch.equal(c[:, term.body, :3], term.nominal_com[:, :3])),
                         com_quat=bool(torch.equal(c[:, term.body, 3:], term.nominal_com[:, 3:])),
                         inertia=bool(torch.equal(I[:, term.body], term.nominal_inertia)),
                         all_bodies_mass=bool(torch.equal(m, first[0])), all_bodies_com=bool(torch.equal(c, first[1])),
                         all_bodies_inertia=bool(torch.equal(I, first[2])))
            def where(a, b, tol=0.0):
                bad = ((a - b).abs() > tol).reshape(a.shape[0], a.shape[1], -1).any(dim=2).nonzero().tolist()
                return [dict(env=e, body=robot.body_names[k], read=a[e, k].tolist(), expected=b[e, k].tolist())
                        for e, k in bad[:12]]
            result["mismatch_after_restore"] = dict(mass=where(m, first[0]), com=where(c, first[1]),
                                                    inertia=where(I, first[2]))
            result["mismatch_vs_buffer"] = dict(mass=where(m, term.masses), com=where(c, term.coms, 1e-6),
                                                inertia=where(I, term.inertias, 1e-6))
            result["startup_vs_first_reset"] = dict(mass=where(first[0], term.masses), com=where(first[1], term.coms),
                                                    inertia=where(first[2], term.inertias))
            # Amended criterion (TASK_T4.md §11 A-T4-5), final state vs the startup (nominal) state, all envs/bodies.
            mass_rel, com_abs, angle, inertia_rel = errors(m, c, I, first[0], first[1], first[2])
            degenerate_names = sorted({robot.body_names[k] for k in degenerate.any(dim=0).nonzero(as_tuple=True)[0].tolist()})
            tenth = max(len(series) // 10, 1)
            drift = {}
            for key in ("written_mass_rel", "written_com_pos_abs_m", "written_com_angle_rad", "written_inertia_rel",
                        "nominal_mass_rel", "nominal_com_pos_abs_m", "nominal_com_angle_rad", "nominal_inertia_rel"):
                vals = [pt[key] for pt in series if key in pt]
                early, late = max(vals[:tenth]), max(vals[-tenth:])
                # Growth: last-tenth maximum above twice the first-tenth maximum (float32 rounding noise stays below).
                drift[key] = dict(first_tenth_max=early, last_tenth_max=late, overall_max=max(vals), points=len(vals),
                                  grows=late > 2 * early)
            amended = dict(
                nominal_path_bit_exact=all(identity.values()),
                mass_bit_exact=bool(torch.equal(m, first[0])),
                com_position_bit_exact=bool(torch.equal(c[..., :3], first[1][..., :3])),
                inertia_tensor_ok=bool((inertia_rel <= A5_TOL).all()),
                no_drift=not any(d["grows"] for d in drift.values()))
            result["amended_criterion"] = dict(
                checks=amended, tolerance=A5_TOL, isotropic_spread=ISOTROPIC_SPREAD, trace_floor_kg_m2=TRACE_FLOOR,
                degenerate_bodies=degenerate_names,
                max_com_angle_rad_non_degenerate=angle.max().item(),   # informational, not a check (amended) max_inertia_rel=inertia_rel.max().item(),
                max_inertia_rel_degenerate=inertia_rel[degenerate].max().item() if degenerate.any() else None,
                max_inertia_rel_link06=inertia_rel[:, term.body].max().item(),
                max_com_angle_rad_link06=angle[:, term.body].max().item(), drift=drift,
                worst_com_angle=[dict(env=e, body=robot.body_names[k], angle_rad=angle[e, k].item(),
                                      principal_moments_startup=eig0[e, k].tolist(), spread=spread0[e, k].item(),
                                      inertia_rel=inertia_rel[e, k].item())
                                 for e, k in [divmod(int(x), angle.shape[1])
                                              for x in angle.flatten().argsort(descending=True)[:8]]])
            result["series"] = series
            result.update(status="passed" if all(amended.values()) else "failed", resets=resets,
                          readback_mass_equals_written=written_ok, readback_com_max_abs_diff=max_com_diff,
                          readback_inertia_max_abs_diff=max_inertia_diff, last_random_masses=sampled,
                          nominal_restore_exact=exact, setter_calls=term.setter_calls,
                          setter_mean_ms=1e3 * term.setter_s / max(term.setter_calls, 1))
        else:
            R0 = b_measured()
            zero = torch.zeros(n, 22, device=dev)
            counts, ids = {name: 0 for name in env.termination_manager.active_terms}, {}
            pitch_hist = []
            for step in range(500):
                env.step(zero)
                tm = env.termination_manager
                for name in counts:
                    counts[name] += int(tm.get_term(name).sum())
                for i in env.reset_terminated.nonzero(as_tuple=True)[0].tolist()[:64]:
                    for key in termination_ids(env, i):
                        ids[key] = ids.get(key, 0) + 1
                pitch_hist.append(b_measured()[:, 1])
            pitch = torch.stack(pitch_hist)
            change = pitch[-50:].mean(dim=0) - R0[:, 1]
            failures = sum(v for k, v in counts.items() if k != "time_out")
            result.update(status="passed" if failures == 0 else "failed", mass=args.mass, steps=500,
                          termination_env_steps=counts, sampled_ids=ids,
                          pitch_initial_mean_rad=R0[:, 1].mean().item(),
                          pitch_final_mean_rad=pitch[-50:].mean().item(),
                          pitch_change_rad=dict(mean=change.mean().item(), min=change.min().item(),
                                                max=change.max().item()),
                          payload_mass_unique=sorted(set(term.mass.tolist())))
        result["projected_forces_available"] = projected
        if args.test in ("a2", "a3", "a4", "a4diag"):
            result["hold_resets"] = hold_resets[0]
            if hold_resets[0]:
                result["status"] = "failed"
        result["arm_inertial_model"] = dict(bodies=model["bodies"], mass=model["mass"], prim_paths=model["prim_paths"])
        print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "readback_mass_link06", "series")}, indent=1),
              flush=True)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"payload_{args.test}.json").write_text(json.dumps(result, indent=1) + "\n")
        if env is not None:
            env.close()
        app.close()
    if result["status"] not in ("passed", "diagnostic"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
