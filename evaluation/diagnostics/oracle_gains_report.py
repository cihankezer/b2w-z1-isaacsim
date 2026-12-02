"""Oracle arm-gain study report (CPU, USD FK, no physics): one row per eval_t1.py --controller oracle run.

    oracle_gains_report.py <out-dir> <label>=<eval-dir> [<label>=<eval-dir> ...]

Fixed family, steady window (last 2 s of the 5 s hold), per trial mean, then over all trials of the 3 seeds:
TCP position / geodesic orientation error (mean, median), hits (trial mean < 5 cm and < 0.1 rad; a failed trial is a
miss), |q - q_target| per arm joint (q_target = applied, soft-limit-clamped target), base drift since t = 2 s
(position, orientation), effort-limit hits (Isaac Lab torque estimate kp e + kd e_dot + ff >= rating at the last
physics substep of a control step; fraction of samples; steady window and all phases). Circles: tracking-window mean.

FK decomposition of the steady TCP error (TCP = link06 x protocol.TCP, USD FK of the gripper asset):
  fk_vs_logged      FK(actual base, actual q) vs the logged measured TCP          -> should be ~0 (frame check)
  target_definition FK(nominal base, joint_space_sample) vs the goal             -> should be ~0 (target check)
  joints_only       FK(nominal base, actual q) vs goal       (base motion removed)
  base_only         FK(actual base, q_target) vs goal        (joint tracking error removed)
  (base_vs_nominal_last_steady: actual base pose vs the nominal base pose the targets were sampled at)
  clip_only         FK(nominal base, q_target) vs goal       (= target_definition if no clipping)
"""
import csv
import json
import sys
from pathlib import Path

import usd_loader  # noqa: F401  (must be first)
import numpy as np

csv.field_size_limit(1 << 30)
p, g, k, t = (usd_loader.t1_module(n) for n in ("protocol", "geometry", "kinematics", "targets"))
ARM = [f"joint{i}" for i in range(1, 7)]
JOINTS = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")] + \
    [f"{leg}_foot_joint" for leg in ("FR", "FL", "RR", "RL")] + ARM          # runtime.JOINTS (runtime imports Isaac Lab)
POS_HIT, ORI_HIT = 0.05, 0.1
js = json.loads


def stats(v):
    v = np.asarray(v, dtype=float)
    return dict(mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()), n=len(v)) if len(v) else None


def run_summary(eval_dir, model, nominal_joints):
    cfg = js((eval_dir / "interface.json").read_text())
    fixed, circle, decomposition = [], [], {n: [] for n in ("fk_vs_logged", "target_definition", "joints_only",
                                                           "base_only", "clip_only", "logged")}
    hits_all = hits_steady = n_all = n_steady = 0
    joint_hits_steady = np.zeros(6)
    for seed_dir in sorted(eval_dir.glob("seed-*")):
        targets = {x["target_id"]: x for x in p.load_targets(seed_dir / "targets.json")["targets"]}
        with (seed_dir / "trial_summary.csv").open(newline="") as f:
            trials = {r["trial_id"]: dict(r, seed=seed_dir.name, rows=[]) for r in csv.DictReader(f)}
        with (seed_dir / "steps.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["phase"] == "settle" or row["trial_id"] not in trials:
                    continue
                hit = np.array(js(row["arm_effort_limit_hit"]))
                n_all += 1
                hits_all += bool(hit.any())
                trials[row["trial_id"]]["rows"].append(row)
                if row["steady"] == "True":
                    n_steady += 1
                    hits_steady += bool(hit.any())
                    joint_hits_steady += hit
        for tr in trials.values():
            ok = tr["success"] == "True"
            if tr["family"] == "circle":
                rows = [r for r in tr["rows"] if r["scored"] == "True"]
                circle.append(dict(ok=ok, pos=np.mean([float(r["position_error_m"]) for r in rows]) if ok and rows else None,
                                   ori=np.mean([float(r["orientation_error_geodesic_rad"]) for r in rows]) if ok and rows else None))
                continue
            rows = [r for r in tr["rows"] if r["steady"] == "True"]
            rec = dict(ok=ok and bool(rows), seed=tr["seed"], target_id=tr["target_id"],
                       payload_kg=float(rows[-1]["payload_mass_kg"]) if rows else None)
            if rec["ok"]:
                target = targets[tr["target_id"]]
                rec.update(pos=np.mean([float(r["position_error_m"]) for r in rows]),
                           ori=np.mean([float(r["orientation_error_geodesic_rad"]) for r in rows]),
                           joint_err=np.mean([js(r["arm_joint_error_rad"]) for r in rows], axis=0),
                           drift_pos=np.mean([float(r["base_pos_drift_m"]) for r in rows]),
                           drift_ori=np.mean([float(r["base_ori_drift_rad"]) for r in rows]),
                           ff=np.mean([js(r["arm_tau_ff_nm"]) for r in rows], axis=0),
                           tau=np.mean([js(r["arm_tau_est_nm"]) for r in rows], axis=0))
                # FK decomposition on the last steady sample of the trial (the arm is at rest by then)
                r = rows[-1]
                q = np.array(js(r["joint_pos"]))
                q_app = np.array(js(r["applied_joint_targets"]))[16:]
                q_sample = np.array(target["joint_space_sample_rad"])
                goal = g.transform(js(r["ee_goal_pos_world_xyz"]), js(r["ee_goal_quat_world_wxyz"]))
                origin = np.array(js(r["ee_goal_pos_world_xyz"])) - np.array(target["position_world_xyz"])
                base_act = g.transform(js(r["base_pos_world_xyz"]), js(r["base_quat_world_wxyz"]))
                base_nom = g.transform(origin + np.array(p.NOMINAL_BASE_POSITION_XYZ), p.NOMINAL_BASE_QUAT_WXYZ)
                legs = dict(nominal_joints, **dict(zip(JOINTS, q.tolist())))
                tcp = lambda base, arm: model.forward(base, dict(legs, **dict(zip(ARM, arm.tolist()))))["link06"] @ p.TCP  # noqa: E731
                logged = g.transform(js(r["ee_pos_world_xyz"]), js(r["ee_quat_world_wxyz"]))
                for name, actual, desired in (("fk_vs_logged", tcp(base_act, q[16:]), logged),
                                              ("target_definition", tcp(base_nom, q_sample), goal),
                                              ("joints_only", tcp(base_nom, q[16:]), goal),
                                              ("base_only", tcp(base_act, q_app), goal),
                                              ("clip_only", tcp(base_nom, q_app), goal)):
                    decomposition[name].append(g.pose_error(actual, desired)[:2])
                decomposition["logged"].append([float(r["position_error_m"]), float(r["orientation_error_geodesic_rad"])])
                rec["clip_rad"] = float(np.abs(q_app - q_sample).max())
                rec["base_vs_nominal"] = [float(np.linalg.norm(base_act[:3, 3] - base_nom[:3, 3])),
                                          float(g.pose_error(base_act, base_nom)[1]),
                                          float(base_act[2, 3] - base_nom[2, 3])]
            fixed.append(rec)
    good = [x for x in fixed if x["ok"]]
    arm_cols = [cfg["joint_order"].index(j) for j in ARM]       # loaded parameters follow the articulation order
    loaded = {n: [cfg["loaded_joint_parameters"][n][c] for c in arm_cols]
              for n in ("joint_stiffness", "joint_damping", "joint_friction_coeff", "joint_effort_limits")}
    bins ={"0 kg": lambda m: m == 0, "(0,1] kg": lambda m: 0 < m <= 1, "(1,2] kg": lambda m: m > 1}
    return dict(
        config=dict(arm_gains=cfg.get("arm_gains"), arm_friction=cfg.get("arm_friction"),
                    payload=(cfg.get("payload") or {}).get("spec", "none"), seeds=cfg["seeds"],
                    protocol_version=cfg["protocol_version"], loaded_arm_parameters=loaded),
        fixed_trials=len(fixed), fixed_failed=len(fixed) - len(good),
        tcp_position_m=stats([x["pos"] for x in good]), tcp_orientation_rad=stats([x["ori"] for x in good]),
        hits=dict(position_5cm=sum(x["pos"] < POS_HIT for x in good) / len(fixed),
                  orientation_0p1rad=sum(x["ori"] < ORI_HIT for x in good) / len(fixed),
                  both=sum(x["pos"] < POS_HIT and x["ori"] < ORI_HIT for x in good) / len(fixed)),
        joint_error_rad={j: stats([x["joint_err"][i] for x in good]) for i, j in enumerate(ARM)},
        base_drift=dict(position_m=stats([x["drift_pos"] for x in good]), orientation_rad=stats([x["drift_ori"] for x in good])),
        base_vs_nominal_last_steady=dict(position_m=stats([x["base_vs_nominal"][0] for x in good]),
                                         orientation_rad=stats([x["base_vs_nominal"][1] for x in good]),
                                         height_m=stats([x["base_vs_nominal"][2] for x in good])),
        effort_limit_hits=dict(steady_fraction=hits_steady / max(n_steady, 1), all_phases_fraction=hits_all / max(n_all, 1),
                               steady_per_joint_fraction=dict(zip(ARM, (joint_hits_steady / max(n_steady, 1)).tolist()))),
        steady_torque_nm=dict(estimate_mean_abs=np.mean([np.abs(x["tau"]) for x in good], axis=0).tolist(),
                              feedforward_mean_abs=np.mean([np.abs(x["ff"]) for x in good], axis=0).tolist()),
        position_by_payload={b: stats([x["pos"] for x in good if f(x["payload_kg"])]) for b, f in bins.items()},
        orientation_by_payload={b: stats([x["ori"] for x in good if f(x["payload_kg"])]) for b, f in bins.items()},
        fk_decomposition={n: dict(position_m=stats(np.array(v)[:, 0]), orientation_rad=stats(np.array(v)[:, 1]))
                          for n, v in decomposition.items() if v},
        max_clip_rad=max((x["clip_rad"] for x in good), default=None),
        circle=dict(trials=len(circle), failed=sum(not c["ok"] for c in circle),
                    tcp_position_m=stats([c["pos"] for c in circle if c["pos"] is not None]),
                    tcp_orientation_rad=stats([c["ori"] for c in circle if c["ori"] is not None])))


def main():
    out = Path(sys.argv[1])
    from pxr import Usd
    model = k.UsdArmKinematics(Usd.Stage.Open(str(usd_loader.ASSET)), "/Unitree_B2W")
    _, nominal_joints = t.nominal_state(model)
    report = {}
    for spec in sys.argv[2:]:
        label, path = spec.split("=", 1)
        report[label] = run_summary(Path(path), model, nominal_joints)
        print(label, json.dumps({k: report[label][k] for k in ("tcp_position_m", "tcp_orientation_rad", "hits")}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_gains_report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
