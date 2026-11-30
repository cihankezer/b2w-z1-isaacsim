"""WP1 DR stage-1 GPU checks of train-t1-dr-teacher (WP1_DR_TEACHER_STUDENT.md v0.4 §9). No training.

One check per process (launch.sh gpu ...):
  build      env builds and steps; obs group shapes; ground/scene combine modes; ground collider path
  materials  ground/scene material combine modes of any preset (DR-A5 config part)
  readback   DR-A2: mass, CoM, inertia, friction, stiffness, damping, max forces vs the samples
  friction   DR-A2-mu: per-wheel |F_t|/|F_n| while sliding sideways vs the robot sample (multiply) / average
  a6         DR-A6: 1000 payload resets with live_read; error of non-link06 bodies vs reset count
  a3         DR-A3: privileged slices vs read-back, contact sensor and finite differences
  a1         DR-A1: command stream (goal_node, velocity command) vs the nominal train-t1 reference trace
  latency    measured target delay = k substeps; reset-time apply_actions does not shift the counter
  fallback   guaranteed fallback with train-t1 fallback_step: normal rates, then forced exhaustion
Result: /t1-run/artifacts/<check>.json (status passed / failed / error).
"""

import argparse
import json
import math
from pathlib import Path

TASK = "RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0"
NOMINAL_REF = "/workspace/repos/robot_lab/logs/t3/diag-v11-ref-train-t1-20261126T105023Z-5d4dcd67/artifacts/trace.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True,
                        choices=("build", "materials", "readback", "friction", "a6", "a3", "a1", "latency", "fallback"))
    parser.add_argument("--preset", default="train-t1-dr-teacher")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--ground-filter", default="/World/ground/GroundPlane/CollisionPlane")
    parser.add_argument("--resets", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--sim-dt", type=float, help="a3: physics dt override (finite-difference resolution test)")
    parser.add_argument("--tip-mu", type=float, default=0.45,
                        help="friction: envs with robot mu below this slide sideways without tipping (criterion set)")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    result = {"status": "started", "check": args.check, "preset": args.preset}
    env = None
    try:
        env = CHECKS[args.check](args, result)
    except Exception as exc:
        import traceback
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.check}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "traceback"}, indent=1, default=float)[:6000],
              flush=True)
        if result.get("traceback"):
            print(result["traceback"], flush=True)
        if env is not None:
            env.close()
        app.close()
    if result["status"] != "passed":
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------- helpers

def modules():
    import importlib
    import robot_lab.tasks  # noqa: F401
    pkg = "robot_lab.tasks.manager_based.manipulation.walk_reach"
    return (importlib.import_module(pkg + ".env_cfg"), importlib.import_module(pkg + ".dr"),
            importlib.import_module(pkg + ".dr_runtime"), importlib.import_module(pkg + ".payload"),
            importlib.import_module(pkg + ".payload_runtime"))


def make(args, decimation=None, no_terminations=False, mutate=None):
    import gymnasium as gym
    E = modules()[0]
    cfg = E.PRESETS[args.preset]()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    if decimation is not None:
        cfg.decimation = decimation
        cfg.sim.render_interval = decimation
    if no_terminations:
        for name in list(vars(cfg.terminations)):
            if name != "time_out" and not name.startswith("_"):
                setattr(cfg.terminations, name, None)
        cfg.episode_length_s = 1e4
        cfg.rewards = {}          # the suite reward reads the ground_clearance termination term; not needed here
    if mutate is not None:
        mutate(cfg)
    return gym.make(TASK, cfg=cfg).unwrapped


def ground_materials():
    import omni.usd
    from pxr import Usd, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    out = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            out[str(prim.GetPath())] = {a: prim.GetAttribute(a).Get() for a in
                                        ("physxMaterial:frictionCombineMode", "physxMaterial:restitutionCombineMode",
                                         "physics:staticFriction", "physics:dynamicFriction")
                                        if prim.GetAttribute(a).IsValid()}
    colliders = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/ground"))
                 if p.HasAPI(UsdPhysics.CollisionAPI)]
    return out, colliders


def err(a, b):
    import torch
    d = (a.double() - b.double()).abs()
    rel = d / b.double().abs().clamp(min=1e-12)
    return dict(max_abs=float(d.max()), max_rel=float(rel.max()), exact=bool(torch.equal(a, b)),
                n_not_equal=int((a != b).sum()))


def tensor_rel(a, b):
    """Max over (env, body) of ||a - b||_F / ||b||_F for flattened 3x3 inertia tensors (..., 9)."""
    return float(((a.double() - b.double()).norm(dim=-1) / b.double().norm(dim=-1).clamp(min=1e-30)).max())


def body_errors(view, ref, link06):
    """Errors of all non-link06 bodies vs ref = (masses, coms, inertias)."""
    masses, coms, inertias = view.get_masses(), view.get_coms(), view.get_inertias()
    other = [b for b in range(masses.shape[1]) if b != link06]
    return dict(mass=err(masses[:, other], ref[0][:, other]), com_pos=err(coms[:, other, :3], ref[1][:, other, :3]),
                com_quat=err(coms[:, other, 3:], ref[1][:, other, 3:]),
                inertia=err(inertias[:, other], ref[2][:, other]),
                inertia_tensor_rel=tensor_rel(inertias[:, other], ref[2][:, other]))


# ---------------------------------------------------------------------------------------------- checks

def check_build(args, result):
    import time
    import torch
    t0 = time.time()
    env = make(args)
    result["build_s"] = time.time() - t0
    obs, _ = env.reset(seed=17)
    g = torch.Generator(device=env.device).manual_seed(3)
    finite = True
    for step in range(200):
        a = torch.zeros(env.num_envs, 22, device=env.device) if step < 100 else \
            0.1 * torch.randn(env.num_envs, 22, device=env.device, generator=g)
        obs, *_ = env.step(a)
        finite &= all(bool(torch.isfinite(v).all()) for v in obs.values())
    mats, colliders = ground_materials()
    st = env.event_manager.get_term_cfg("dr_startup").func
    result.update(obs_shapes={k: list(v.shape) for k, v in obs.items()}, finite=finite,
                  event_terms=env.event_manager.active_terms, physics_materials=mats, ground_colliders=colliders,
                  shapes_per_env=int(env.scene["robot"].root_physx_view.max_shapes),
                  startup_sample_ranges={k: [float(v.min()), float(v.max())] for k, v in st.samples.items()},
                  steps=200)
    ok = obs["policy"].shape[1] == 95 and obs["privileged"].shape[1] == 73 and finite
    result["status"] = "passed" if ok else "failed"
    return env


def check_materials(args, result):
    env = make(args)
    env.reset(seed=17)
    mats, colliders = ground_materials()
    modes = {p: m.get("physxMaterial:frictionCombineMode") for p, m in mats.items()}
    result.update(physics_materials=mats, ground_colliders=colliders, friction_combine_modes=modes)
    want = "multiply" if "dr" in args.preset else "average"
    ground = [m for p, m in modes.items() if p.startswith("/World/ground")]
    result["status"] = "passed" if ground and all(m == want for m in ground) else "failed"
    return env


def check_readback(args, result):
    import torch
    _, DR, R, PL, PR = modules()
    env = make(args, no_terminations=True)
    robot = env.scene["robot"]
    view = robot.root_physx_view
    effort_init = robot.data.joint_effort_limits.clone()
    st, ms = R.dr_term(env, "dr_startup"), R.dr_term(env, "dr_strength")
    link06 = robot.body_names.index("link06")
    samples = {k: v.cpu() for k, v in st.samples.items()}
    expected = DR.apply_body_dr(*st.nominal, st.base, st.links, samples)
    out = {"after_startup": body_errors(view, expected, link06)}
    mats = view.get_material_properties()
    out["friction_static"] = err(mats[:, :, 0], samples["friction"][:, None].expand_as(mats[:, :, 0]))
    out["friction_dynamic"] = err(mats[:, :, 1], samples["friction"][:, None].expand_as(mats[:, :, 1]))
    out["restitution_max"] = float(mats[:, :, 2].abs().max())
    passes = []
    for r in range(2):
        env.reset(seed=17 + r)
        pay = PR.payload_term(env)
        m = pay.mass.cpu()
        mass, com, inertia = PL.composite(st.nominal[0][:, link06], st.nominal[1][:, link06, :3],
                                          st.nominal[2][:, link06].reshape(-1, 3, 3), m, pay.point, pay.p.sphere_radius_m)
        kf = DR.scale_to_k(ms.k.cpu(), ms.joint_ids, robot.num_joints)
        p = dict(payload_nonzero=int((m > 0).sum()), bodies=body_errors(view, expected, link06),
                 link06_mass=err(view.get_masses()[:, link06], mass),
                 link06_com=err(view.get_coms()[:, link06, :3], com),
                 link06_inertia=err(view.get_inertias()[:, link06], inertia.reshape(-1, 9)),
                 link06_inertia_tensor_rel=tensor_rel(view.get_inertias()[:, link06], inertia.reshape(-1, 9)),
                 stiffness=err(view.get_dof_stiffnesses().cpu(), ms.stiffness.cpu() * kf),
                 damping=err(view.get_dof_dampings().cpu(), ms.damping.cpu() * kf),
                 max_forces=err(view.get_dof_max_forces().cpu(), ms.max_forces.cpu() * kf),
                 data_effort_limits_nominal=bool(torch.equal(robot.data.joint_effort_limits, effort_init)),
                 k_range=[float(ms.k.min()), float(ms.k.max())])
        act = {}
        for name, a in robot.actuators.items():
            s, d, e = ms.actuators[name]
            ka = kf.to(a.stiffness.device)[:, a.joint_indices]
            act[name] = dict(stiffness=err(a.stiffness, s * ka)["max_rel"], damping=err(a.damping, d * ka)["max_rel"],
                             effort=err(a.effort_limit, e * ka)["max_rel"])
        p["actuators_max_rel"] = act
        passes.append(p)
    out["resets"] = passes
    result.update(out)
    ulp = 2.0 ** -23
    ok = (out["after_startup"]["mass"]["max_rel"] <= ulp and out["after_startup"]["com_pos"]["exact"]
          and out["after_startup"]["inertia_tensor_rel"] <= 1e-6
          and out["friction_static"]["exact"] and out["friction_dynamic"]["exact"]
          and all(p["bodies"]["mass"]["max_rel"] <= ulp and p["bodies"]["com_pos"]["exact"]
                  and p["bodies"]["inertia_tensor_rel"] <= 1e-6 and p["link06_mass"]["max_rel"] <= 1e-6
                  and p["link06_inertia_tensor_rel"] <= 1e-6
                  and p["stiffness"]["max_rel"] <= 1e-6 and p["damping"]["max_rel"] <= 1e-6
                  and p["max_forces"]["max_rel"] <= 1e-6 and p["data_effort_limits_nominal"]
                  and max(max(v.values()) for v in p["actuators_max_rel"].values()) <= 1e-6 for p in passes))
    result["status"] = "passed" if ok else "failed"
    return env


def check_friction(args, result):
    import torch
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils.math import quat_apply
    _, DR, R, *_ = modules()

    def mutate(cfg):
        cfg.scene.wheel_ground = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_foot", history_length=0,
                                                  filter_prim_paths_expr=[args.ground_filter], track_friction_forces=True)
    env = make(args, decimation=1, no_terminations=True, mutate=mutate)
    robot, sensor = env.scene["robot"], env.scene["wheel_ground"]
    env.reset(seed=17)
    zero = torch.zeros(env.num_envs, 22, device=env.device)
    for _ in range(400):
        env.step(zero)
    mu = R.dr_term(env, "dr_startup").samples["friction"].cpu()
    q = robot.data.root_quat_w
    v = quat_apply(q, torch.tensor([[0.0, 1.0, 0.0]], device=env.device).expand(env.num_envs, -1))
    robot.write_root_velocity_to_sim(torch.cat([1.5 * v, torch.zeros_like(v)], dim=1))
    feet = [robot.body_names.index(n) for n in sensor.body_names]
    ratios = [[] for _ in range(env.num_envs)]
    masses = robot.root_physx_view.get_masses().to(env.device)                    # (N, B), includes DR and payload
    side0 = quat_apply(q, torch.tensor([[0.0, 1.0, 0.0]], device=env.device).expand(env.num_envs, -1))
    contacts = env.scene["contacts"]
    wheel_ids = [contacts.body_names.index(n) for n in DR.WHEEL_BODIES]
    momentum, normal, all_sliding = [], [], []
    for _ in range(150):
        env.step(zero)
        # Newton: d(lateral momentum)/dt = sum of lateral contact forces = -mu_eff * sum of normal forces (sliding)
        momentum.append(((masses[..., None] * robot.data.body_com_lin_vel_w).sum(dim=1) * side0).sum(-1))
        normal.append(contacts.data.net_forces_w[:, wheel_ids, 2].sum(dim=1))
        fn = sensor.data.force_matrix_w.sum(dim=2).norm(dim=-1)            # (N, 4)
        ft = sensor.data.friction_forces_w.sum(dim=2).norm(dim=-1)
        side = quat_apply(robot.data.root_quat_w, torch.tensor([[0.0, 1.0, 0.0]], device=env.device).expand(env.num_envs, -1))
        v_lat = (robot.data.body_lin_vel_w[:, feet] * side[:, None]).sum(dim=-1).abs()
        sliding = (fn > 20.0) & (v_lat > 0.05)
        all_sliding.append(((v_lat > 0.05) | (fn <= 20.0)).all(dim=1) & (v_lat > 0.05).any(dim=1))
        r = (ft / fn.clamp(min=1e-6)).cpu()
        for i, j in sliding.nonzero().cpu().tolist():
            ratios[i].append(float(r[i, j]))
    P, Fn, S = torch.stack(momentum, 1).cpu(), torch.stack(normal, 1).cpu(), torch.stack(all_sliding, 1).cpu()
    dt = env.step_dt
    mu_mom = torch.full((env.num_envs,), float("nan"))
    for i in range(env.num_envs):
        idx = S[i].nonzero()[:, 0]
        idx = idx[idx >= 1][:10]                       # first 10 sliding substeps (50 ms)
        if len(idx) >= 4:
            mu_mom[i] = float(-(P[i, idx] - P[i, idx - 1]).sum() / dt / Fn[i, idx].sum())
    ok_m = ~torch.isnan(mu_mom)
    A_m = torch.stack([mu[ok_m], torch.ones(int(ok_m.sum()))], dim=1).double()
    m_slope, m_icpt = torch.linalg.lstsq(A_m, mu_mom[ok_m].double()[:, None]).solution[:, 0].tolist()
    result.update(momentum_method=dict(n_valid_envs=int(ok_m.sum()), fit_slope=m_slope, fit_intercept=m_icpt,
                                       median_abs_err_vs_multiply=float((mu_mom - mu)[ok_m].abs().median()),
                                       max_abs_err_vs_multiply=float((mu_mom - mu)[ok_m].abs().max()),
                                       median_abs_err_vs_average=float((mu_mom - (mu + 1) / 2)[ok_m].abs().median()),
                                       per_env=[[float(mu[i]), float(mu_mom[i])] for i in range(env.num_envs)]))
    meas = torch.tensor([float(torch.tensor(x).median()) if x else float("nan") for x in ratios])
    n = torch.tensor([len(x) for x in ratios])
    valid = n >= 3
    mult, avg = mu, (mu + 1.0) / 2
    e_mult, e_avg = (meas - mult)[valid].abs(), (meas - avg)[valid].abs()
    A = torch.stack([mu[valid], torch.ones(int(valid.sum()))], dim=1).double()
    slope, intercept = torch.linalg.lstsq(A, meas[valid].double()[:, None]).solution[:, 0].tolist()
    result.update(n_valid_envs=int(valid.sum()), samples_per_env_median=float(n.float().median()),
                  max_abs_err_vs_multiply=float(e_mult.max()), median_abs_err_vs_multiply=float(e_mult.median()),
                  max_abs_err_vs_average=float(e_avg.max()), median_abs_err_vs_average=float(e_avg.median()),
                  fit_slope=slope, fit_intercept=intercept,
                  per_env=[dict(mu_robot=float(mu[i]), mu_measured=float(meas[i]), sliding_samples=int(n[i]))
                           for i in range(env.num_envs)])
    # Above the tipping ratio (half track / CoM height ~ 0.5) the robot pivots instead of sliding: the slide test
    # can only check mu below it. Under "average" every env would show mu_eff >= 0.65.
    low = ok_m & (mu < args.tip_mu)
    e_low_m, e_low_a = (mu_mom - mu)[low].abs(), (mu_mom - (mu + 1) / 2)[low].abs()
    result["below_tipping"] = dict(tip_mu=args.tip_mu, n_envs=int(low.sum()), max_abs_err_vs_multiply=float(e_low_m.max()),
                                   median_abs_err_vs_multiply=float(e_low_m.median()),
                                   min_abs_err_vs_average=float(e_low_a.min()))
    b = result["below_tipping"]
    ok = b["n_envs"] >= 5 and b["max_abs_err_vs_multiply"] < 0.03 and b["min_abs_err_vs_average"] > 0.1
    result["status"] = "passed" if ok else "failed"
    return env


def check_a6(args, result):
    import torch
    _, DR, R, PL, PR = modules()
    env = make(args, no_terminations=True)
    robot = env.scene["robot"]
    view = robot.root_physx_view
    link06 = robot.body_names.index("link06")
    ref = (view.get_masses().clone(), view.get_coms().clone(), view.get_inertias().clone())   # startup DR state
    st = R.dr_term(env, "dr_startup")
    result["startup_vs_expected"] = body_errors(view, DR.apply_body_dr(*st.nominal, st.base, st.links,
                                                                      {k: v.cpu() for k, v in st.samples.items()}), link06)
    env.reset(seed=17)
    pay = PR.payload_term(env)
    g = torch.Generator().manual_seed(6)
    zero = torch.zeros(env.num_envs, 22, device=env.device)
    checkpoints = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, args.resets}
    rows = []
    for r in range(1, args.resets + 1):
        ids = torch.randperm(env.num_envs, generator=g)[:16]
        m = 0.05 + 1.95 * torch.rand(16, generator=g)
        pay.apply(ids.to(env.device), m.to(env.device))
        if r % 10 == 0:
            env.step(zero)
        if r in checkpoints:
            e = body_errors(view, ref, link06)
            mm = pay.mass.cpu()
            mass, com, inertia = PL.composite(st.nominal[0][:, link06], st.nominal[1][:, link06, :3],
                                              st.nominal[2][:, link06].reshape(-1, 3, 3), mm, pay.point,
                                              pay.p.sphere_radius_m)
            rows.append(dict(resets=r, mass_max_abs=e["mass"]["max_abs"], mass_n_not_equal=e["mass"]["n_not_equal"],
                             com_pos_max_abs=e["com_pos"]["max_abs"], com_pos_n_not_equal=e["com_pos"]["n_not_equal"],
                             com_quat_max_abs=e["com_quat"]["max_abs"], inertia_tensor_rel=e["inertia_tensor_rel"],
                             inertia_elementwise_max_abs=e["inertia"]["max_abs"],
                             link06_mass_max_rel=err(view.get_masses()[:, link06], mass)["max_rel"],
                             link06_inertia_tensor_rel=tensor_rel(view.get_inertias()[:, link06], inertia.reshape(-1, 9))))
    result.update(drift=rows, writes=int(pay.setter_calls))
    last = rows[-1]
    ok = all(x["mass_n_not_equal"] == 0 and x["com_pos_n_not_equal"] == 0 and x["inertia_tensor_rel"] <= 1e-6 for x in rows)
    result["status"] = "passed" if ok else "failed"
    result["final"] = last
    return env


def check_a3(args, result):
    import torch
    from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_apply_inverse, quat_conjugate, quat_mul
    _, DR, R, PL, PR = modules()
    def mutate(cfg):
        if args.sim_dt:
            cfg.sim.dt = args.sim_dt
    env = make(args, decimation=1, no_terminations=True, mutate=mutate)
    robot, sensor = env.scene["robot"], env.scene["contacts"]
    view = robot.root_physx_view
    env.reset(seed=17)
    g = torch.Generator(device=env.device).manual_seed(4)
    st, ms = R.dr_term(env, "dr_startup"), R.dr_term(env, "dr_strength")
    term = env.action_manager.get_term("joints")
    link06 = robot.body_names.index("link06")
    off = torch.tensor([[0.171, 0.0, 0.0]], device=env.device).expand(env.num_envs, -1)
    wheels = [sensor.body_names.index(n) for n in DR.WHEEL_BODIES]
    s, i = {}, 0
    for name, d in DR.PRIVILEGED_LAYOUT:
        s[name] = slice(i, i + d)
        i += d
    hist, errs, jac = [], {k: 0.0 for k in s}, {}
    dt = env.step_dt
    amp = 0.2 * torch.rand(env.num_envs, 22, device=env.device, generator=g)
    phase = 6.283 * torch.rand(env.num_envs, 22, device=env.device, generator=g)
    for step in range(int(round(2.0 / dt))):
        a = amp * torch.sin(6.283 * 0.5 * step * dt + phase)            # 0.5 Hz, smooth
        obs, *_ = env.step(a)
        p = obs["privileged"]
        d = robot.data
        tcp = d.body_pos_w[:, link06] + quat_apply(d.body_quat_w[:, link06], off)
        hist.append((tcp.clone(), d.body_quat_w[:, link06].clone(), d.root_quat_w.clone(), p[:, s["tcp_twist"]].clone()))
        # Independent reference: generalized velocities through the PhysX Jacobian (floating base: 6 base columns
        # [root COM linear, angular] then the dofs). Two readings of the Jacobian's linear rows are evaluated.
        u = torch.cat([view.get_root_velocities(), view.get_dof_velocities()], dim=1).to(env.device)
        tw_j = (view.get_jacobians()[:, link06].to(env.device) @ u[..., None])[..., 0]             # (N, 6) world
        r_tcp = quat_apply(d.body_quat_w[:, link06], off)
        r_com = quat_apply(d.body_quat_w[:, link06], view.get_coms()[:, link06, :3].to(env.device))
        w_j = tw_j[:, 3:]
        for key, v_j in (("jacobian_link_origin", tw_j[:, :3] + torch.cross(w_j, r_tcp, dim=1)),
                         ("jacobian_link_com", tw_j[:, :3] + torch.cross(w_j, r_tcp - r_com, dim=1))):
            ref_b = torch.cat([quat_apply_inverse(d.root_quat_w, v_j) / DR.TCP_LIN_M_S,
                               quat_apply_inverse(d.root_quat_w, w_j) / DR.TCP_ANG_RAD_S], dim=1)
            jac.setdefault(key, []).append((p[:, s["tcp_twist"]] - ref_b, ref_b))
        if step % int(round(0.2 / dt)):
            continue
        masses, coms = view.get_masses().to(env.device), view.get_coms().to(env.device)
        nom_m, nom_c = st.nominal[0].to(env.device), st.nominal[1].to(env.device)
        mats = view.get_material_properties().to(env.device)
        stiff, damp = view.get_dof_stiffnesses().to(env.device), view.get_dof_dampings().to(env.device)
        k_read = (stiff / ms.stiffness.to(env.device).clamp(min=1e-12))[:, ms.joint_ids]
        k_read[:, 12:16] = (damp / ms.damping.to(env.device))[:, ms.joint_ids][:, 12:16]
        f_b = quat_apply_inverse(d.root_quat_w[:, None].expand(-1, 4, -1), sensor.data.net_forces_w[:, wheels])
        expect = DR.privileged(PR.payload_term(env).mass, mats[:, 0, 0], masses[:, st.base] / nom_m[:, st.base],
                               coms[:, st.base, :3] - nom_c[:, st.base, :3], masses[:, st.links] / nom_m[:, st.links],
                               k_read, term.latency, f_b, torch.zeros(env.num_envs, 3, device=env.device),
                               torch.zeros(env.num_envs, 3, device=env.device))
        for name in s:
            if name != "tcp_twist":
                errs[name] = max(errs[name], float((p[:, s[name]] - expect[:, s[name]]).abs().max()))
    # TCP twist vs central finite differences of the TCP pose (base frame at t)
    rms = lambda x: float(torch.cat(x).square().mean().sqrt())  # noqa: E731

    def fd(before, after, span):
        lin_e, lin_s, ang_e, ang_s = [], [], [], []
        for t in range(1, len(hist) - 1):
            (p0, q0, _, _), (p2, q2, _, _) = hist[t + before], hist[t + after]
            _, _, qb, tw = hist[t]
            v = quat_apply_inverse(qb, (p2 - p0) / (span * dt))
            w = quat_apply_inverse(qb, axis_angle_from_quat(quat_mul(q2, quat_conjugate(q0))) / (span * dt))
            lin_e.append(tw[:, :3] * DR.TCP_LIN_M_S - v)
            lin_s.append(v)
            ang_e.append(tw[:, 3:] * DR.TCP_ANG_RAD_S - w)
            ang_s.append(w)
        return dict(lin_rel_rms=rms(lin_e) / rms(lin_s), ang_rel_rms=rms(ang_e) / rms(ang_s),
                    lin_rms_m_s=rms(lin_s), ang_rms_rad_s=rms(ang_s))
    # PhysX integrates semi-implicitly (pose(t) = pose(t-1) + velocity(t) dt), so the backward difference is the
    # consistent one; the central difference is reported for comparison.
    twist = dict(backward=fd(-1, 0, 1), central=fd(-1, 1, 2), dt=dt)
    for key, rows in jac.items():
        e, r = torch.cat([x[0] for x in rows]), torch.cat([x[1] for x in rows])
        twist[key] = dict(lin_rel_rms=float(e[:, :3].square().mean().sqrt() / r[:, :3].square().mean().sqrt()),
                          ang_rel_rms=float(e[:, 3:].square().mean().sqrt() / r[:, 3:].square().mean().sqrt()))
    result.update(slice_max_abs_err=errs, twist_fd=twist)
    # DR-A3 reference (protocol v0.4, amended 2026-11-30): central difference, else J(q) qdot + base twist at the TCP.
    passing = [k for k in ("central", "jacobian_link_origin", "jacobian_link_com")
               if twist[k]["lin_rel_rms"] <= 0.01 and twist[k]["ang_rel_rms"] <= 0.01]
    result["twist_references_passing"] = passing
    ok = max(errs.values()) <= 1e-5 and bool(passing)
    result["status"] = "passed" if ok else "failed"
    return env


def check_a1(args, result):
    import numpy as np
    import torch
    args.num_envs = 8
    env = make(args)
    command = env.command_manager.get_term("tcp_target")
    env.reset(seed=17)
    zero = torch.zeros(args.num_envs, 22, device=env.device)
    rows = {k: [] for k in ("goal_node", "velocity_command", "terminated", "truncated")}
    for _ in range(args.steps):
        _, _, terminated, truncated, _ = env.step(zero)
        rows["goal_node"].append(command.sampler.goal_node.cpu().numpy().copy())
        rows["velocity_command"].append(env.command_manager.get_command("base_velocity").cpu().numpy().copy())
        rows["terminated"].append(terminated.cpu().numpy().copy())
        rows["truncated"].append(truncated.cpu().numpy().copy())
    arrays = {k: np.stack(v) for k, v in rows.items()}
    np.savez_compressed(args.out / "a1_trace.npz", **arrays)
    with np.load(NOMINAL_REF) as ref:
        same = {k: bool(ref[k].shape == arrays[k].shape and ref[k].dtype == arrays[k].dtype
                        and ref[k].tobytes() == arrays[k].tobytes()) for k in arrays}
        first = {}
        for k in arrays:
            if not same[k] and ref[k].shape == arrays[k].shape:
                diff = np.nonzero((ref[k] != arrays[k]).reshape(len(ref[k]), -1).any(axis=1))[0]
                first[k] = int(diff[0]) if len(diff) else None
    result.update(reference=NOMINAL_REF, identical=same, first_differing_step=first,
                  terminations_dr=int(arrays["terminated"].sum()), sampler=command.sampler.rates())
    result["status"] = "passed" if same["goal_node"] and same["velocity_command"] else "failed"
    return env


def check_latency(args, result):
    import torch
    _, DR, R, *_ = modules()
    env = make(args, no_terminations=True)
    robot = env.scene["robot"]
    view = robot.root_physx_view
    term = env.action_manager.get_term("joints")
    j1 = robot.find_joints(["joint1"])[0][0]
    wheel = robot.find_joints(["FR_foot_joint"])[0][0]
    log = []
    step_sim = env.sim.step

    def logged(*a, **k):
        log.append((view.get_dof_position_targets()[:, j1].clone(), view.get_dof_velocity_targets()[:, wheel].clone()))
        return step_sim(*a, **k)
    env.reset(seed=17)
    env.sim.step = logged

    def measure(delta):
        a = torch.zeros(env.num_envs, 22, device=env.device)
        for _ in range(3):
            env.step(a)
        log.clear()
        env.step(a)
        old_pos, old_vel = log[-1][0][:, None], log[-1][1][:, None]
        log.clear()
        b = a.clone()
        b[:, 16] = delta            # joint1 (action index 16)
        b[:, 12] = delta            # FR wheel (action index 12)
        env.step(b)
        pos = torch.stack([x[0] for x in log], dim=1)     # (N, 4)
        vel = torch.stack([x[1] for x in log], dim=1)
        d_pos = (pos == old_pos).sum(dim=1)          # substeps still applying the previous step's target
        d_vel = (vel == old_vel).sum(dim=1)
        k = term.latency
        changed = (pos[:, -1:] != old_pos)[:, 0] | (k == 4)   # the new target differs from the old (k < 4)
        return dict(substeps=len(log), pos_ok=bool(torch.equal(d_pos, k)), vel_ok=bool(torch.equal(d_vel, k)),
                    k_hist=torch.bincount(k, minlength=5).tolist(), mismatch=int((d_pos != k).sum()),
                    new_target_seen=bool(changed.all()))
    first = measure(0.1)
    ids = torch.arange(0, env.num_envs, 2, device=env.device)
    old_k = term.latency.clone()
    log.clear()
    env._reset_idx(ids)                                   # same path as a termination reset (calls apply_actions)
    counter_after_reset = term.substep
    second = measure(-0.1)
    result.update(first=first, after_partial_reset=second, counter_after_reset=counter_after_reset,
                  reset_envs_new_k_fraction=float((term.latency[ids] != old_k[ids]).float().mean()))
    ok = first["substeps"] == 4 and second["substeps"] == 4 and all(
        x["pos_ok"] and x["vel_ok"] for x in (first, second))
    result["status"] = "passed" if ok else "failed"
    return env


def check_fallback(args, result):
    import torch
    _, DR, R, PL, PR = modules()

    def mutate(cfg):
        cfg.payload.fixed = (1.0,)
    env = make(args, mutate=mutate)
    command = env.command_manager.get_term("tcp_target")
    sampler = command.sampler
    result["config"] = dict(fallback_step=sampler.fallback, guaranteed=sampler.exhaustion_fallback is not None,
                            payload_filter=sampler.payload_filter is not None)
    env.reset(seed=17)
    zero = torch.zeros(env.num_envs, 22, device=env.device)
    for _ in range(300):
        env.step(zero)
    normal = dict(sampler.counts)
    # Forced exhaustion: only every 7th goal (and home) stays feasible at 1.0 kg.
    f = sampler.payload_filter
    keep = torch.arange(len(f.goal_m_max), device=f.goal_m_max.device) % 7 == 0
    keep[sampler.pool.home] = True
    f.goal_m_max[~keep] = 0.0
    before = dict(sampler.counts)
    bad, modes, assigned = 0, set(), 0
    previous = sampler.goal_node.clone()
    for _ in range(args.steps):
        env.step(zero)
        nodes = sampler.goal_node
        new = nodes != previous                      # goals assigned after the patch (earlier ones still hold)
        assigned += int(new.sum())
        bad += int((new & (f.goal_m_max[nodes] < 1.0)).sum())
        if bool(new.any()):
            modes |= set(sampler.pool.mode[nodes[new]].unique().tolist())
        previous = nodes.clone()
    result["goals_assigned_after_patch"] = assigned
    forced = {k: sampler.counts[k] - before.get(k, 0) for k in sampler.counts}
    result.update(normal_counts=normal, forced_counts=forced, infeasible_goal_env_steps=bad,
                  goal_modes_seen=sorted(modes))
    ok = (result["config"]["fallback_step"] and result["config"]["guaranteed"] and normal["fallback_exhaustion"] == 0
          and forced["fallback_exhaustion"] > 0 and bad == 0 and modes <= {0, 2})
    result["status"] = "passed" if ok else "failed"
    return env


CHECKS = dict(build=check_build, materials=check_materials, readback=check_readback, friction=check_friction,
              a6=check_a6, a3=check_a3, a1=check_a1, latency=check_latency, fallback=check_fallback)


if __name__ == "__main__":
    main()
