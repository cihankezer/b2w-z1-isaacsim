"""Block summary of one ordinary RSL-RL training run from its TensorBoard events (CPU, no simulator).

Each row is the mean over a block of --every iterations (1-50, 51-100, ...): step-weighted d_p and d_theta,
twist and swing of d_theta about the tool axis (if logged), policy std, r_reg and its exponent split, termination
shares by class, episode length and total steps/s. Per-joint policy std (legs/wheels mean, arm joint1..joint6) is
read from the checkpoint saved at the end of each block (model_<start+every>.pt, or the final one); None if absent.
Writes training_summary.{json,csv} to --out.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLUMNS = {"d_p_step": "SuiteReward/d_p_step", "d_theta_step": "SuiteReward/d_theta_step",
           "twist_step": "SuiteReward/d_twist_step", "swing_step": "SuiteReward/d_swing_step",
           "policy_std": "Policy/mean_noise_std", "r_reg": "SuiteReward/r_reg", "reg_omega": "SuiteReward/reg_omega",
           "reg_vz": "SuiteReward/reg_vz", "reg_lim": "SuiteReward/reg_lim",
           "episode_length": "Train/mean_episode_length", "total_reward": "Train/mean_reward",
           "steps_per_s": "Perf/total_fps"}


def std_from_checkpoint(checkpoints, iteration):
    """Action std per channel group (action order: 12 legs, 4 wheels, joint1..joint6)."""
    names = ["std_legs", "std_wheels"] + [f"std_joint{j}" for j in range(1, 7)]
    if iteration not in checkpoints:
        return dict.fromkeys(["std_checkpoint"] + names)
    import torch
    state = torch.load(checkpoints[iteration], map_location="cpu", weights_only=False)["model_state_dict"]
    key = "std" if "std" in state else "log_std"
    std = state[key].exp() if key == "log_std" else state[key]
    values = [std[:12].mean(), std[12:16].mean(), *std[16:22]]
    return dict(std_checkpoint=iteration, **{n: float(v) for n, v in zip(names, values)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="logs/rsl_rl/<experiment> directory of one job")
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    args = parser.parse_args()
    directories = {p.parent for p in args.root.rglob("events.out.tfevents.*")}
    if len(directories) != 1:
        raise RuntimeError(f"Expected one event directory, found {sorted(map(str, directories))}")
    events = EventAccumulator(str(directories.pop()), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    columns = dict(COLUMNS, **{"term_" + t.split("/")[-1]: t for t in sorted(tags) if t.startswith("Episode_Termination/")})
    series = {k: {e.step: e.value for e in events.Scalars(t)} for k, t in columns.items() if t in tags}
    last = max(max(v) for v in series.values()) + 1
    run_dir = Path(events.path)
    checkpoints = {int(p.stem.split("_")[1]): p for p in run_dir.glob("model_*.pt")}
    rows = []
    for start in range(0, last, args.every):
        block = range(start, min(start + args.every, last))
        row = dict(iterations=f"{start + 1}-{block[-1] + 1}")
        for k, values in series.items():
            vals = [values[i] for i in block if i in values]
            row[k] = float(np.mean(vals)) if vals else None
        row.update(std_from_checkpoint(checkpoints, min(start + args.every, max(checkpoints, default=-1))))
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "training_summary.json").write_text(json.dumps(dict(iterations=last, rows=rows), indent=1) + "\n")
    with (args.out / "training_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(iterations=last, blocks=len(rows), columns=list(rows[0])), indent=1))


if __name__ == "__main__":
    main()
