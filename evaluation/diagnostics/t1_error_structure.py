"""Error structure of one T1 evaluation (eval_t1.py artifacts; CPU, no simulator).

Per fixed target, over the steady window (last 2 s) of each trial:
- d_p, d_theta and the split of the TCP orientation error R_goal^T R_tcp into twist about the tool axis
  (link06 +x) and swing (rotation of the tool axis itself);
- arm joints at the 90 % soft-limit clamp: applied target within 1e-4 rad of a soft bound, and measured
  position within 0.02 rad of it (fraction of steady samples);
- per arm joint, |q - q_sample| against the sampler's joint-space configuration (one of possibly several IK
  branches, so indicative only);
- target features: height, distance and rotation from the nominal TCP pose, arm joint-space distance of
  the sampled configuration from the nominal arm pose.
Writes <out>/t1_error_structure.json with per-target rows, height bands and Spearman correlations.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

ARM = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
ARM_ACTION_INDEX = slice(16, 22)   # action order: 12 leg joints, 4 wheels, joint1..joint6
BANDS = [(0.6, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 2.0)]   # target TCP height above ground, m


def rot(wxyz):
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w])


def twist_swing(relative):
    """Twist angle about local +x and swing angle of relative rotation (both in [0, pi])."""
    x, y, z, w = relative.as_quat()
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    twist = 2 * np.arctan2(abs(x), w)
    swing = 2 * np.arccos(np.clip(np.hypot(w, x), 0, 1))
    return twist, swing


def seed_rows(seed_dir):
    meta = json.loads((seed_dir / "targets.json").read_text())
    targets = {t["target_id"]: t for t in meta["targets"] if t["family"] == "fixed"}
    soft = np.array([meta["soft_limits_rad"][j] for j in ARM])
    nominal_q = np.array([meta["nominal_joint_pos"][j] for j in ARM])
    nominal_p = np.array(meta["nominal_ee_pose_env"][:3])
    nominal_r = rot(meta["nominal_ee_pose_env"][3:])
    summary = {r["target_id"]: r for r in csv.DictReader((seed_dir / "trial_summary.csv").open())}
    samples = {}
    with (seed_dir / "steps.csv").open() as f:
        for r in csv.DictReader(f):
            if r["family"] == "fixed" and r["steady"] == "True" and r["orientation_error_geodesic_rad"]:
                samples.setdefault(r["target_id"], []).append(r)
    rows = []
    for tid, target in targets.items():
        steady = samples.get(tid, [])
        row = dict(seed=meta["seed"], target_id=tid, success=summary[tid]["success"] == "True",
                   failure_reason=summary[tid]["failure_reason"], steady_samples=len(steady))
        goal_r = rot(target["quaternion_world_wxyz"])
        origin_free = np.array(target["position_world_xyz"])   # env frame (targets.json: before origin shift)
        row.update(height_m=float(origin_free[2]),
                   goal_from_nominal_m=float(np.linalg.norm(origin_free - nominal_p)),
                   goal_from_nominal_rad=float((nominal_r.inv() * goal_r).magnitude()),
                   goal_from_nominal_twist_rad=float(twist_swing(nominal_r.inv() * goal_r)[0]),
                   goal_from_nominal_swing_rad=float(twist_swing(nominal_r.inv() * goal_r)[1]),
                   sample_from_nominal_joint_rad=float(np.linalg.norm(np.array(target["joint_space_sample_rad"]) - nominal_q)))
        if steady:
            dp = [float(r["position_error_m"]) for r in steady]
            dth = [float(r["orientation_error_geodesic_rad"]) for r in steady]
            split = [twist_swing(rot(json.loads(r["ee_goal_quat_world_wxyz"])).inv() * rot(json.loads(r["ee_quat_world_wxyz"])))
                     for r in steady]
            moved = [(nominal_r.inv() * rot(json.loads(r["ee_quat_world_wxyz"]))).magnitude() for r in steady]
            q = np.array([json.loads(r["joint_pos"])[ARM_ACTION_INDEX] for r in steady])
            u = np.array([json.loads(r["applied_joint_targets"])[ARM_ACTION_INDEX] for r in steady])
            at_target = (np.abs(u - soft[:, 0]) < 1e-4) | (np.abs(u - soft[:, 1]) < 1e-4)
            near_pos = (np.abs(q - soft[:, 0]) < 0.02) | (np.abs(q - soft[:, 1]) < 0.02)
            row.update(d_p=float(np.mean(dp)), d_theta=float(np.mean(dth)),
                       twist_rad=float(np.mean([s[0] for s in split])), swing_rad=float(np.mean([s[1] for s in split])),
                       tcp_rotated_from_nominal_rad=float(np.mean(moved)),
                       clamp_target_fraction={j: float(v) for j, v in zip(ARM, at_target.mean(axis=0))},
                       near_limit_position_fraction={j: float(v) for j, v in zip(ARM, near_pos.mean(axis=0))},
                       joint_deviation_from_sample_rad={j: float(v) for j, v in zip(
                           ARM, np.abs(q - np.array(target["joint_space_sample_rad"])).mean(axis=0))},
                       any_arm_target_clamped=bool(at_target.any()),
                       any_arm_target_clamped_majority=bool((at_target.mean(axis=0) > 0.5).any()))
        rows.append(row)
    return rows


def stats(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    return dict(n=int(v.size), mean=float(v.mean()) if v.size else None, median=float(np.median(v)) if v.size else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True, help="eval_t1 --out directory (contains seed-*/)")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    args = parser.parse_args()
    rows = [r for d in sorted(args.eval.glob("seed-*")) for r in seed_rows(d)]
    ok = [r for r in rows if r["success"] and "d_p" in r]
    with_steady = [r for r in rows if "d_p" in r]
    report = dict(eval=str(args.eval), n_fixed=len(rows), n_success=len(ok), n_with_steady=len(with_steady))
    report["success_errors"] = {k: stats([r[k] for r in ok]) for k in
                                ("d_p", "d_theta", "twist_rad", "swing_rad", "tcp_rotated_from_nominal_rad",
                                 "goal_from_nominal_rad", "goal_from_nominal_twist_rad", "goal_from_nominal_swing_rad")}
    report["clamp"] = dict(
        targets_with_any_clamped_arm_target=sum(r["any_arm_target_clamped"] for r in with_steady),
        targets_with_majority_clamped_arm_target=sum(r["any_arm_target_clamped_majority"] for r in with_steady),
        per_joint_targets_clamped_majority={j: sum(r["clamp_target_fraction"][j] > 0.5 for r in with_steady) for j in ARM},
        per_joint_targets_position_near_limit_majority={j: sum(r["near_limit_position_fraction"][j] > 0.5 for r in with_steady)
                                                         for j in ARM},
        n=len(with_steady))
    report["joint_deviation_from_sample_rad"] = {j: stats([r["joint_deviation_from_sample_rad"][j] for r in ok]) for j in ARM}
    report["height_bands"] = [dict(band_m=list(b), **{k: stats([r[k] for r in ok if b[0] <= r["height_m"] < b[1]])
                                                     for k in ("d_p", "d_theta", "twist_rad", "swing_rad")})
                              for b in BANDS]
    features = ("height_m", "goal_from_nominal_m", "goal_from_nominal_rad", "goal_from_nominal_twist_rad",
                "goal_from_nominal_swing_rad", "sample_from_nominal_joint_rad")
    report["spearman"] = {e: {f: dict(zip(("rho", "p"), map(float, spearmanr([r[f] for r in ok], [r[e] for r in ok]))))
                              for f in features} for e in ("d_p", "d_theta", "twist_rad", "swing_rad")}
    report["worst_d_theta"] = sorted(ok, key=lambda r: -r["d_theta"])[:5]
    report["best_d_theta"] = sorted(ok, key=lambda r: r["d_theta"])[:5]
    report["rows"] = rows
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "t1_error_structure.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "worst_d_theta", "best_d_theta")}, indent=1))


if __name__ == "__main__":
    main()
