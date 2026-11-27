"""T4 Phase 4/5 runtime checks (TASK_T4.md v0.9.1 §11): one test per process (--test).

a2  static physics: 5 held arm configurations x m in {0, 1, 2} kg (15 envs). Steady-state arm torque change
    vs. the analytic m u(q) at the measured configuration: |error| <= max(3 %, 0.2 N m) per joint.
a3  per-env independence: 8 envs, 8 different m; each env's response matches its own m; env 0 untouched.
a4  runtime switch on the GPU pipeline at step k: response within 5 steps, setter latency, others unchanged.
a5  nominal restore: 1000 resets with random m, then m = 0: link06 mass/CoM/inertia exactly nominal.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=("a2", "a3", "a4", "a5", "a7"), required=True)
    parser.add_argument("--preset", choices=tuple(PRESET_ID), default="train-t4s")
    parser.add_argument("--mass", type=float, default=2.0, help="a7 fixed payload mass")
    parser.add_argument("--hold-steps", type=int, default=HOLD_STEPS)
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

        n = dict(a2=15, a3=8, a4=8, a5=8, a7=4096)[args.test]
        cfg = PRESETS[args.preset]()
        cfg.scene.num_envs = n
        cfg.sim.device = args.device
        cfg.payload.filter_goals = False
        cfg.payload.switch_enabled = args.test == "a4"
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
            a0, _ = analytic(pre)
            base = steady(pre, signal)
            cases, ok_all = [], True
            for i in range(6):
                dm = float(after[i] - start[i])
                expected = a[i] + after[i] * u[i] - (a0[i] + start[i] * u[i])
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
            written_ok, max_inertia_diff, max_com_diff = True, 0.0, 0.0
            resets = 0
            for _ in range(125):
                env.reset()
                resets += n
                m, c, I = view.get_masses(), view.get_coms(), view.get_inertias()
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
            result.update(status="passed" if all(exact.values()) and written_ok else "failed", resets=resets,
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
        if args.test in ("a2", "a3", "a4"):
            result["hold_resets"] = hold_resets[0]
            if hold_resets[0]:
                result["status"] = "failed"
        result["arm_inertial_model"] = dict(bodies=model["bodies"], mass=model["mass"], prim_paths=model["prim_paths"])
        print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "readback_mass_link06")}, indent=1),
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
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
