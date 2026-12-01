"""WP1 teacher latent probe (WP1_DR_TEACHER_STUDENT.md v0.4 §8, teacher gate at 3000; also run on the final model).

Two modes, each its own process:
  collect (GPU)  rollout of a teacher checkpoint on train-t1-dr-teacher with one held-out seed (startup DR, motor
                 strength and latency: cfg.dr.seed = seed; payload: seed + 10; env / commands: seed). Deterministic
                 actions (act_inference). Samples (z, DR parameters) at episode steps 50, 60, 70, ... of every
                 episode (skip the first 50 steps after each reset, then every 10th). -> probe_samples.npz
  fit (CPU)      least-squares linear map with intercept z -> each DR parameter on the fit set, R² on the disjoint
                 test set (different seed, no shared rows). Gate: R² >= 0.5 for payload_mass and friction; every
                 other DR parameter is reported for information. -> z_probe.json, exit 1 if the gate fails.

Targets are the DR slices of the privileged group (§4 layout, first 55 dims): an affine scaling of the sampled
parameter, so R² of a linear probe with intercept equals the R² for the raw parameter.
"""

import argparse
import json
from pathlib import Path

import numpy as np

TASK = "RobotLab-Isaac-Suite-Train-T1-DR-Teacher-Unitree-B2W-Z1-v0"
DR_SLICES = ("payload_mass", "friction", "base_mass_scale", "base_com_offset", "link_mass_scales", "motor_strength",
             "latency")                     # §4 order; wheel_forces and tcp_twist are measured, not DR parameters
GATE = ("payload_mass", "friction")
GATE_R2 = 0.5
PAYLOAD_SEED_OFFSET = 10


def sample_mask(episode_step, skip, every):
    """Rows to sample: episode step >= skip and (step - skip) % every == 0."""
    return (episode_step >= skip) & ((episode_step - skip) % every == 0)


def fit_probe(z, y):
    """Least squares with intercept: W (d_z + 1, d_y) minimizing ||[z, 1] W - y||² (float64)."""
    a = np.hstack([z, np.ones((len(z), 1))]).astype(np.float64)
    return np.linalg.lstsq(a, y.astype(np.float64), rcond=None)[0]


def r2(w, z, y):
    """Per-column R² = 1 - SSE / SST with the mean of y on this set; None for a constant column."""
    y = y.astype(np.float64)
    pred = np.hstack([z, np.ones((len(z), 1))]).astype(np.float64) @ w
    sse = ((y - pred) ** 2).sum(0)
    sst = ((y - y.mean(0)) ** 2).sum(0)
    return [None if t == 0 else float(1 - e / t) for e, t in zip(sse, sst)]


def probe(fit, test, gate=GATE, threshold=GATE_R2):
    """fit, test: dicts with z (N, d), y (N, k), names (k,) and seed. -> result dict (status passed / failed)."""
    names = [str(n) for n in fit["names"]]
    if names != [str(n) for n in test["names"]]:
        raise ValueError("Fit and test sets have different target names")
    if int(fit["seed"]) == int(test["seed"]):
        raise ValueError("Fit and test sets use the same seed (not held out)")
    w = fit_probe(fit["z"], fit["y"])
    test_r2, fit_r2 = r2(w, test["z"], test["y"]), r2(w, fit["z"], fit["y"])
    targets = {n: dict(r2_test=t, r2_fit=f) for n, t, f in zip(names, test_r2, fit_r2)}
    gate_r2 = {g: targets[g]["r2_test"] for g in gate}
    ok = all(v is not None and v >= threshold for v in gate_r2.values())
    return dict(status="passed" if ok else "failed", gate=dict(targets=list(gate), threshold=threshold, r2=gate_r2),
                n_fit=int(len(fit["z"])), n_test=int(len(test["z"])), seeds=dict(fit=int(fit["seed"]),
                test=int(test["seed"])), targets=targets)


def target_names(layout, link_bodies, joints):
    dims = dict(layout)
    out = []
    for name in DR_SLICES:
        if name == "link_mass_scales":
            out += [f"link_mass_scales/{b}" for b in link_bodies]
        elif name == "motor_strength":
            out += [f"motor_strength/{j}" for j in joints]
        elif dims[name] == 1:
            out.append(name)
        else:
            out += [f"{name}/{i}" for i in range(dims[name])]
    return out


def collect(args):
    import hashlib

    from isaaclab.app import AppLauncher
    app = AppLauncher(args).app
    env = None
    result = dict(status="started", mode="collect", checkpoint=str(args.checkpoint), seed=args.seed)
    try:
        import gymnasium as gym
        import torch
        from tensordict import TensorDict
        import robot_lab.tasks  # noqa: F401
        from robot_lab.tasks.manager_based.manipulation.standing_ee.runtime import JOINTS
        from robot_lab.tasks.manager_based.manipulation.walk_reach import dr as DR
        from robot_lab.tasks.manager_based.manipulation.walk_reach.agents.wp1_policies import load_policy
        from robot_lab.tasks.manager_based.manipulation.walk_reach.env_cfg import PRESETS

        names = target_names(DR.PRIVILEGED_LAYOUT, DR.LINK_BODIES, JOINTS)
        n_dr = sum(dict(DR.PRIVILEGED_LAYOUT)[s] for s in DR_SLICES)
        if len(names) != n_dr or [n for n, _ in DR.PRIVILEGED_LAYOUT][:len(DR_SLICES)] != list(DR_SLICES):
            raise ValueError("Privileged layout does not start with the DR slices")
        cfg = PRESETS["train-t1-dr-teacher"]()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.dr.seed = args.seed
        cfg.payload.seed = args.seed + PAYLOAD_SEED_OFFSET
        env = gym.make(TASK, cfg=cfg).unwrapped
        module, kind, dims = load_policy(str(args.checkpoint), device=env.device)
        if kind != "teacher" or dims != {"policy": 95, "privileged": DR.PRIVILEGED_DIM}:
            raise ValueError(f"Expected a WP1 teacher checkpoint with policy 95 / privileged 73, got {kind} {dims}")
        obs, _ = env.reset(seed=args.seed)
        rows = dict(z=[], y=[], env=[], episode_step=[], step=[])
        resets = 0
        for step in range(args.steps):
            with torch.inference_mode():
                td = TensorDict(dict(policy=obs["policy"], privileged=obs["privileged"]), batch_size=[env.num_envs])
                k = env.episode_length_buf.clone()
                mask = sample_mask(k, args.skip, args.every)
                if mask.any():
                    rows["z"].append(module.latent(td)[mask].cpu().numpy())
                    rows["y"].append(obs["privileged"][mask, :n_dr].cpu().numpy())
                    rows["env"].append(mask.nonzero()[:, 0].cpu().numpy())
                    rows["episode_step"].append(k[mask].cpu().numpy())
                    rows["step"].append(np.full(int(mask.sum()), step))
                action = module.act_inference(td)
            obs, _, terminated, truncated, _ = env.step(action)
            resets += int((terminated | truncated).sum())
        data = {k: np.concatenate(v) for k, v in rows.items()}
        if not len(data["z"]) or not np.isfinite(data["z"]).all():
            raise ValueError("No samples or non-finite latents")
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(args.out / "probe_samples.npz", names=np.array(names), seed=np.array(args.seed), **data)
        result.update(status="finished", samples=int(len(data["z"])), resets=resets, num_envs=env.num_envs,
                      steps=args.steps, skip=args.skip, every=args.every, physics_samples=args.steps * env.num_envs,
                      seeds=dict(env=args.seed, dr=cfg.dr.seed, payload=cfg.payload.seed),
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      task=TASK, preset="train-t1-dr-teacher", latent_dim=int(data["z"].shape[1]), targets=names)
    except Exception as exc:
        import traceback
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "collect.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("traceback", "targets")}, indent=1), flush=True)
        if result.get("traceback"):
            print(result["traceback"], flush=True)
        if env is not None:
            env.close()
        app.close()
    if result["status"] != "finished":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--num-envs", type=int, default=256)
    c.add_argument("--steps", type=int, default=1000)
    c.add_argument("--skip", type=int, default=50)
    c.add_argument("--every", type=int, default=10)
    c.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    f = sub.add_parser("fit")
    f.add_argument("--fit", type=Path, required=True, help="probe_samples.npz of the fit seed")
    f.add_argument("--test", type=Path, required=True, help="probe_samples.npz of the test seed")
    f.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    mode = parser.parse_known_args()[0].mode
    if mode == "collect":
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(c)
        args = parser.parse_args()
        args.headless = True
        collect(args)
        return
    args = parser.parse_args()
    with np.load(args.fit) as a, np.load(args.test) as b:
        result = probe(dict(a), dict(b))
    result.update(fit=str(args.fit), test=str(args.test))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "z_probe.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(dict(status=result["status"], gate=result["gate"], n_fit=result["n_fit"], n_test=result["n_test"]),
                     indent=1))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
