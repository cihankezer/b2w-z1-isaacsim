"""A-T4-4 offline diagnosis (TASK_T4.md §11, §14 close-out step 2): hysteresis hypothesis.

Compares the measured arm torque (PhysX projected joint forces) of each env with the analytic static holding
torque a(q, b) + m u(q, b) (walk_reach.payload.ArmStatics) at that env's OWN current state (arm joint positions
and base pitch/roll), per window. Also reports joint position / base pitch / height differences vs. the
constant-mass reference env and whether the 2 kg state had settled before the switch.

CPU only. Inputs: payload_a4diag_series.npz + payload_a4diag.json (a4diag run) and the arm inertial model from a
payload feasibility artifact's metadata (same usd_arm_inertia() call). Prints one JSON document.
  run: .wt/wt_run_cpu.sh a4same evaluation/diagnostics/payload_a4_same_state.py --a4diag <dir> --model <npz>
"""

import argparse
import importlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WALK = ROOT / "training/robot_lab_overlay/source/robot_lab/robot_lab/tasks/manager_based/manipulation/walk_reach"
for _name, _path in (("_t4m", WALK.parent), ("_t4m.walk_reach", WALK)):
    _m = types.ModuleType(_name)
    _m.__path__ = [str(_path)]
    sys.modules[_name] = _m
PL = importlib.import_module("_t4m.walk_reach.payload")
WINDOW = 25


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a4diag", type=Path, required=True, help="a4diag run dir (contains artifacts/)")
    ap.add_argument("--model", type=Path, required=True, help="payload_feasibility.npz (metadata.model)")
    args = ap.parse_args()
    s = np.load(args.a4diag / "artifacts/payload_a4diag_series.npz")
    diag = json.loads((args.a4diag / "artifacts/payload_a4diag.json").read_text())
    with np.load(args.model, allow_pickle=False) as d:
        model = json.loads(str(d["metadata"]))["model"]
    statics = PL.ArmStatics(model)
    start, after = torch.as_tensor(s["start"]).double(), torch.as_tensor(s["after"]).double()
    pre = {k[4:]: torch.as_tensor(s[k]).double() for k in s.files if k.startswith("pre_")}
    post = {k[5:]: torch.as_tensor(s[k]).double() for k in s.files if k.startswith("post_")}

    def win(rows, end, key):
        return rows[key][end - WINDOW:end].mean(0)

    def state(rows, end, m):
        q, b, proj = win(rows, end, "q"), win(rows, end, "b"), win(rows, end, "proj")
        a, u = statics.torques(torch.cat([q, b], 1))
        return dict(q=q, b=b, proj=proj, a=a, u=u, hold=a + m[:, None] * u, z=win(rows, end, "z"),
                    q_all=win(rows, end, "q_all"))

    n_pre, n_post = len(pre["proj"]), len(post["proj"])
    ends = [e for e in (25, 50, 100, 200, 400, n_post) if e <= n_post]
    ref_pre = state(pre, n_pre, start)
    # Sign convention of the projected forces vs. the holding torque: pick the one that fits the constant envs.
    const = [c["ref_env"] for c in diag["cases"]]
    fit = {sgn: (sgn * ref_pre["proj"][const] - ref_pre["hold"][const]).abs().max().item() for sgn in (1, -1)}
    sgn = min(fit, key=fit.get)
    cases = []
    for c in diag["cases"]:
        i, r = c["env"], c["ref_env"]
        p0 = ref_pre
        row = dict(env=i, ref_env=r, mass_from=c["mass_from"], mass_to=c["mass_to"],
                   pre_end=dict(residual_same_state=(sgn * p0["proj"][i] - p0["hold"][i]).tolist(),
                                residual_ref_env=(sgn * p0["proj"][r] - p0["hold"][r]).tolist()),
                   windows={})
        for end in ends:
            st = state(post, end, after)
            res_i = sgn * st["proj"][i] - st["hold"][i]
            res_r = sgn * st["proj"][r] - st["hold"][r]
            row["windows"][str(end)] = dict(
                residual_same_state_max_abs=res_i.abs().max().item(),
                residual_same_state=res_i.tolist(),
                residual_ref_env_max_abs=res_r.abs().max().item(),
                torque_vs_ref_env_max_abs=(st["proj"][i] - st["proj"][r]).abs().max().item(),
                q_arm_vs_ref_max_abs_rad=(st["q"][i] - st["q"][r]).abs().max().item(),
                q_all_vs_ref_max_abs_rad=(st["q_all"][i] - st["q_all"][r]).abs().max().item(),
                pitch_vs_ref_rad=(st["b"][i, 1] - st["b"][r, 1]).item(),
                z_vs_ref_m=(st["z"][i] - st["z"][r]).item())
        # A-T4-4 check formula (payload_physics_checks.py): expected = a(q_post) + m_to u(q_post)
        # - (a(q_pre) + m_from u(q_POST)); the same-state value uses u(q_pre). Difference: m_from (u_pre - u_post).
        fin = state(post, n_post, after)
        row["criterion_u_term"] = dict(
            m_from_times_u_pre_minus_u_post=(c["mass_from"] * (p0["u"][i] - fin["u"][i])).tolist(),
            a4_criterion_abs_error_at_end=c["a4_criterion_at_end"]["abs_error"],
            same_state_expected_abs_error=((fin["proj"][i] - p0["proj"][i])
                                           - (fin["hold"][i] - p0["hold"][i])).abs().tolist())
        cases.append(row)
    # Settling of the pre-switch state: compare the end of the 300-step pre window with the settled post end.
    end = state(post, n_post, after)
    loaded_const = [c["ref_env"] for c in diag["cases"] if c["mass_from"] == 0.0]          # constant 2 kg envs
    unloaded_const = [c["ref_env"] for c in diag["cases"] if c["mass_from"] == 2.0]        # constant 0 kg envs
    settle = dict(
        const_2kg_torque_pre_end_vs_post_end_max_abs=(ref_pre["proj"][loaded_const] - end["proj"][loaded_const]).abs().max().item(),
        const_2kg_q_arm_pre_end_vs_post_end_max_abs_rad=(ref_pre["q"][loaded_const] - end["q"][loaded_const]).abs().max().item(),
        const_0kg_torque_pre_end_vs_post_end_max_abs=(ref_pre["proj"][unloaded_const] - end["proj"][unloaded_const]).abs().max().item(),
        const_0kg_q_arm_pre_end_vs_post_end_max_abs_rad=(ref_pre["q"][unloaded_const] - end["q"][unloaded_const]).abs().max().item())
    # Late-settling per-step series of the constant envs (max |torque - final torque|), to see where they settle.
    tail = {}
    for name, envs, rows in (("const_2kg_pre", loaded_const, pre), ("const_0kg_pre", unloaded_const, pre)):
        final = end["proj"][envs]
        dev = (rows["proj"][:, envs] - final).abs().amax(dim=(1, 2))
        tail[name] = {str(k): dev[k - 1].item() for k in (25, 50, 100, 200, 300) if k <= len(dev)}
    out = dict(test="a4-same-state", a4diag=str(args.a4diag), model=str(args.model), window=WINDOW,
               projected_force_sign=sgn, sign_fit_max_abs=fit, pre_steps=n_pre, post_steps=n_post,
               cases=cases, settling=settle, const_env_deviation_from_final_by_step=tail)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
