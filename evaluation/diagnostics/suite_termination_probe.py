"""Diagnostic only (no learning, no task changes on disk): why do suite episodes end after ~5 steps?

Runs one preset for --steps control steps through the same RSL-RL wrapper as train.py and reports
termination IDs per ended episode (F1-F3, S1-S4, D, invalid, time_out), the episode-length histogram,
and base height / tilt at reset (k=0) and at episode steps k=1..5 (post-physics, before any reset).
Per-term ending counts are exact (all ended envs); the geometric F1/S4/S1/S2 split of contact endings is
computed for a random sample of --classify-per-step ended envs per step (CPU geometry is slow). Also logs
mean per-step reward components (raw, after weights, after weights x dt) and |tau| per joint group.

--actions zero    zero action (nominal pose, wheels 0 rad/s)
--actions randn   raw N(0, 1) per channel
--actions policy  the SuiteBaselinePPORunnerCfg actor-critic at initialization (seed as train.py), sampled
                  with its init std; observation normalizers are never updated (policy frozen at init)
"""

import argparse
import collections
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("train-t1", "train-t1t2", "train-t3"), default="train-t1")
    parser.add_argument("--actions", choices=("zero", "randn", "policy"), required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--classify-per-step", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
    env = None
    result = dict(status="started", preset=args.preset, actions=args.actions, num_envs=args.num_envs, steps=args.steps)
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import robot_lab.tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from robot_lab.tasks.manager_based.manipulation.standing_ee.terminations import FALL_HEIGHT_M, FALL_TILT_RAD
        from robot_lab.tasks.manager_based.manipulation.walk_reach.agents.rsl_rl_ppo_cfg import SuiteBaselinePPORunnerCfg
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS
        from robot_lab.tasks.manager_based.manipulation.walk_reach.baseline_math import BASIC_WEIGHTS
        from robot_lab.tasks.manager_based.manipulation.walk_reach.runtime import TERM_ID, termination_ids

        agent = SuiteBaselinePPORunnerCfg()
        cfg = PRESETS[args.preset]()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.seed = agent.seed                       # train.py: env seed = agent seed
        label = {"train-t1": "T1", "train-t1t2": "T1T2", "train-t3": "T3"}[args.preset]
        env = gym.make(f"RobotLab-Isaac-Suite-Train-{label}-Unitree-B2W-Z1-v0", cfg=cfg).unwrapped
        wrapped = RslRlVecEnvWrapper(env)
        n, dev = env.num_envs, env.device
        robot, tm = env.scene["robot"], env.termination_manager
        policy = None
        if args.actions == "policy":
            torch.manual_seed(agent.seed)
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=dev)
            policy = runner.alg.policy
            result["policy_init_std"] = policy.action_std.mean().item() if hasattr(policy, "action_std") else None
        generator = torch.Generator(device=dev).manual_seed(1781)

        def height_tilt():
            h = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
            return h.clone(), tilt.clone()

        # Post-physics, pre-reset state of every env at each step: wrap this instance's compute only.
        captured = {}
        original = tm.compute

        joints = env.action_manager.get_term("joints").joint_ids
        groups = dict(legs=list(range(12)), wheels=list(range(12, 16)), arm=list(range(16, 22)))
        limits = robot.data.joint_effort_limits[0, joints]
        velocity_limits = robot.data.joint_vel_limits[0, joints]
        tau = dict(applied=[], computed=[], saturated95=[], omega_torque=[], omega_power=[])

        def compute(*a, **kw):
            captured["h"], captured["tilt"] = height_tilt()
            applied, computed = robot.data.applied_torque[:, joints], robot.data.computed_torque[:, joints]
            tau["applied"].append(applied.abs().mean(dim=0).cpu().numpy())
            tau["computed"].append(computed.abs().mean(dim=0).cpu().numpy())
            tau["saturated95"].append((applied.abs() >= 0.95 * limits).float().mean(dim=0).cpu().numpy())
            # Proposed Omega-normalized terms (diagnostic only): sum (tau/tau_lim)^2, sum |tau qd|/(tau_lim qd_lim)
            qd = robot.data.joint_vel[:, joints]
            tau["omega_torque"].append((applied / limits).square().sum(dim=1).mean().item())
            tau["omega_power"].append(((applied * qd).abs() / (limits * velocity_limits)).sum(dim=1).mean().item())
            return original(*a, **kw)

        tm.compute = compute
        samples = {k: dict(h=[], tilt=[]) for k in range(6)}
        h0, t0 = height_tilt()                      # initial reset (k = 0)
        samples[0]["h"].append(h0.cpu().numpy()); samples[0]["tilt"].append(t0.cpu().numpy())
        counter = torch.zeros(n, dtype=torch.long, device=dev)
        lengths, ids, term_labels = [], [], []
        reward_steps, reward_by_k = [], {k: [] for k in range(1, 6)}
        reward_term = env.reward_manager.get_term_cfg("rfm_core").func
        classify_s, classified = 0.0, 0
        term_steps = collections.Counter()
        obs = wrapped.get_observations()
        action_abs = []
        start = time.perf_counter()
        with torch.inference_mode():
            names = list(reward_term.values) if reward_term.values else None
            for step in range(args.steps):
                if args.actions == "zero":
                    action = torch.zeros(n, 22, device=dev)
                elif args.actions == "randn":
                    action = torch.randn(n, 22, device=dev, generator=generator)
                else:
                    action = policy.act(obs)
                action_abs.append(action.abs().mean(dim=0).cpu().numpy())
                obs, _, dones, extras = wrapped.step(action)
                if names is None:
                    names = list(reward_term.values)
                step_k = counter + 1
                for k in range(1, 6):
                    mask = step_k == k
                    samples[k]["h"].append(captured["h"][mask].cpu().numpy())
                    samples[k]["tilt"].append(captured["tilt"][mask].cpu().numpy())
                done = dones.bool()
                timeout = extras["time_outs"].bool()
                values = torch.stack([reward_term.values[name] for name in names])     # (C, N)
                reward_steps.append(values.mean(dim=1).cpu().numpy())
                for k in range(1, 6):
                    mask = step_k == k
                    if bool(mask.any()):
                        # component sums over the envs at episode step k, then their count (last entry)
                        reward_by_k[k].append(np.append(values[:, mask].sum(dim=1).cpu().numpy(), int(mask.sum())))
                flags = torch.stack([tm.get_term(name) for name in tm.active_terms], dim=1)
                term_steps.update({name: int(v) for name, v in zip(tm.active_terms, flags.sum(dim=0).tolist())})
                ended = done.nonzero(as_tuple=True)[0]
                lengths += step_k[ended].tolist()
                term_labels += [[name for name, f in zip(tm.active_terms, row) if f] for row in flags[ended].tolist()]
                hit = ended[env.reset_terminated[ended]]
                if len(hit) and args.classify_per_step:
                    pick = hit[torch.randperm(len(hit), device=dev, generator=generator)[:args.classify_per_step]]
                    t = time.perf_counter()
                    for i in pick.tolist():
                        ids.append((int(step_k[i]), termination_ids(env, i)))
                    classify_s += time.perf_counter() - t
                    classified += len(pick)
                ended = ended.tolist()
                if step % 20 == 0:
                    print(json.dumps(dict(step=step, ended=len(lengths), classified=classified,
                                          classify_s=round(classify_s, 1))), flush=True)
                if ended:
                    h, tilt = height_tilt()            # post-reset state of the envs reset in this step
                    samples[0]["h"].append(h[done].cpu().numpy()); samples[0]["tilt"].append(tilt[done].cpu().numpy())
                counter = torch.where(done, torch.zeros_like(counter), step_k)
        wall = time.perf_counter() - start

        lengths = np.asarray(lengths)
        term_id = dict(TERM_ID, time_out="time_out", body_contact="F1|S4|S2 (contact)", arm_contact="S1|S2 (contact)")
        per_term = collections.Counter(term_id[x] for labels in term_labels for x in labels)
        combos = collections.Counter("+".join(term_id[x] for x in labels) for labels in term_labels)
        by_term_len = {key: collections.Counter(int(k) for k, labels in zip(lengths, term_labels)
                                                if key in [term_id[x] for x in labels]) for key in per_term}
        per_id = collections.Counter(x for _, labels in ids for x in labels)
        id_combos = collections.Counter("+".join(labels) or "unlabelled" for _, labels in ids)
        by_id_len = {key: collections.Counter(k for k, labels in ids if key in labels) for key in per_id}
        dt = env.step_dt
        weight = lambda name: BASIC_WEIGHTS.get(name, 1.0)
        mean_steps = np.mean(reward_steps, axis=0) if reward_steps else np.zeros(len(names or []))
        rewards = {name: dict(raw=float(v), weighted=float(v * weight(name)), weighted_dt=float(v * weight(name) * dt))
                   for name, v in zip(names or [], mean_steps)}
        rewards_by_k = {}
        for k, rows in reward_by_k.items():
            if rows:
                total = np.sum(rows, axis=0)
                rewards_by_k[k] = {name: float(total[c] / total[-1] * weight(name) * dt) for c, name in enumerate(names)}
                rewards_by_k[k]["n_env_steps"] = int(total[-1])
        torque = {}
        torque["omega_torque_sum_mean"] = float(np.mean(tau["omega_torque"]))
        torque["omega_power_sum_mean"] = float(np.mean(tau["omega_power"]))
        torque["velocity_limits"] = {g: velocity_limits[idx].tolist() for g, idx in groups.items()}
        for kind in ("applied", "computed", "saturated95"):
            per_joint = np.mean(tau[kind], axis=0)
            torque[kind] = {g: dict(mean=float(per_joint[idx].mean()), per_joint=per_joint[idx].tolist())
                            for g, idx in groups.items()}
        torque["limits"] = {g: limits[idx].tolist() for g, idx in groups.items()}

        def stats(values, limit, below):
            v = np.concatenate(values) if values else np.zeros(0)
            if not len(v):
                return dict(n=0)
            hit = v < limit if below else v > limit
            return dict(n=int(len(v)), mean=float(v.mean()), min=float(v.min()), p05=float(np.percentile(v, 5)),
                        p50=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max()),
                        fraction_beyond_limit=float(hit.mean()))

        result.update(
            status="passed", wall_s=wall, episodes_ended=int(len(lengths)),
            episodes_censored_at_end=int(n),
            mean_completed_length=float(lengths.mean()) if len(lengths) else None,
            env_steps_per_reset=float(n * args.steps / max(len(lengths), 1)),
            episodes_per_term=dict(sorted(per_term.items())), episodes_per_term_combo=dict(combos.most_common()),
            length_histogram={int(k): int(c) for k, c in sorted(collections.Counter(lengths.tolist()).items())},
            length_histogram_per_term={key: dict(sorted(c.items())) for key, c in sorted(by_term_len.items())},
            classified_sample=dict(n=len(ids), seconds=classify_s, episodes_per_id=dict(sorted(per_id.items())),
                                   episodes_per_combo=dict(id_combos.most_common()),
                                   length_histogram_per_id={key: dict(sorted(c.items())) for key, c in sorted(by_id_len.items())}),
            reward_per_step=rewards, reward_per_step_weighted_dt_by_k=rewards_by_k, step_dt=dt, torque_abs_nm=torque,
            term_true_env_steps=dict(term_steps),
            base_height_m={k: stats(s["h"], FALL_HEIGHT_M, True) for k, s in samples.items()},
            base_tilt_rad={k: stats(s["tilt"], FALL_TILT_RAD, False) for k, s in samples.items()},
            limits=dict(fall_height_m=FALL_HEIGHT_M, fall_tilt_rad=FALL_TILT_RAD),
            mean_abs_action_per_channel=np.mean(action_abs, axis=0).tolist(),
            note="k=0: state right after reset; k>=1: post-physics, pre-reset state at episode step k. "
                 "IDs are multi-label (all conditions true at the ending step); length = control steps.")
        print(json.dumps({k: result[k] for k in ("episodes_ended", "mean_completed_length", "episodes_per_term",
                                                  "length_histogram")}, indent=1), flush=True)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "termination_probe.json").write_text(json.dumps(result, indent=1) + "\n")
        if env is not None:
            env.close()
        app.close()
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
