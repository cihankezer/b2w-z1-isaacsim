"""Block summary of one ordinary RSL-RL training run from its TensorBoard events (CPU, no simulator).

Each row is the mean over a block of --every iterations (1-50, 51-100, ...): step-weighted d_p and d_theta,
policy std, r_reg and its exponent split, termination shares by class, episode length and total steps/s.
Writes training_summary.{json,csv} to --out.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLUMNS = {"d_p_step": "SuiteReward/d_p_step", "d_theta_step": "SuiteReward/d_theta_step",
           "policy_std": "Policy/mean_noise_std", "r_reg": "SuiteReward/r_reg", "reg_omega": "SuiteReward/reg_omega",
           "reg_vz": "SuiteReward/reg_vz", "reg_lim": "SuiteReward/reg_lim",
           "episode_length": "Train/mean_episode_length", "total_reward": "Train/mean_reward",
           "steps_per_s": "Perf/total_fps"}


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
    rows = []
    for start in range(0, last, args.every):
        block = range(start, min(start + args.every, last))
        row = dict(iterations=f"{start + 1}-{block[-1] + 1}")
        for k, values in series.items():
            vals = [values[i] for i in block if i in values]
            row[k] = float(np.mean(vals)) if vals else None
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
