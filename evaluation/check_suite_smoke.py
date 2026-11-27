"""B-5: evaluate the fixed 200-iteration criteria without tuning. Export curves and checkpoints.

Criteria (BASELINE_REWARD_PPO.md §7, corrected 2026-11-26): no NaN/Inf; mean episode length over iterations
181-200 >= mean over 1-20; STEP-weighted mean TCP position error d_p (SuiteReward/d_p_step) over 181-200 lower
than over 1-20; checkpoints saved. Also reported: step-weighted d_theta, episode-mean r_ep, policy std, r_reg and
its exponent split, termination shares. Logs without SuiteReward/d_p_step cannot be evaluated for tracking.

Run on CPU after a completed ordinary train.py invocation; nonzero exit means stop before the next phase.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="one job's logs/rsl_rl/<preset> directory")
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    directories = {p.parent for p in args.root.rglob("events.out.tfevents.*")}
    if len(directories) != 1:
        raise RuntimeError(f"Expected one training event directory, found {sorted(map(str, directories))}")
    directory = directories.pop()
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}).Reload()
    tags = events.Tags()["scalars"]
    nonfinite = [tag for tag in tags if any(not np.isfinite(e.value) for e in events.Scalars(tag))]
    selected = {"episode_length": "Train/mean_episode_length", "d_p_step": "SuiteReward/d_p_step",
                "total_reward": "Train/mean_reward"}
    reported = {"d_theta_step": "SuiteReward/d_theta_step", "r_ep": "SuiteReward/r_ep",
                "policy_std": "Policy/mean_noise_std", "r_reg": "SuiteReward/r_reg",
                "reg_omega": "SuiteReward/reg_omega", "reg_vz": "SuiteReward/reg_vz", "reg_lim": "SuiteReward/reg_lim",
                **{"termination_" + t.split("/")[-1]: t for t in tags if t.startswith("Episode_Termination/")}}
    selected.update({k: v for k, v in reported.items() if v in tags})
    legacy = "SuiteReward/d_p_step" not in tags
    curves = {name: {e.step: e.value for e in events.Scalars(tag)} if tag in tags else {}
              for name, tag in selected.items()}
    performance = {name: {e.step: e.value for e in events.Scalars(tag)} if tag in tags else {}
                   for name, tag in {"total_steps_per_s": "Perf/total_fps",
                                     "collection_s": "Perf/collection time",
                                     "learning_s": "Perf/learning_time"}.items()}
    performance["collection_steps_per_s"] = {
        k: 4096 * 24 / v for k, v in performance["collection_s"].items() if v > 0}
    curves.update(performance)
    if legacy:
        curves.pop("d_p_step")
    missing = {name: sorted(set(range(200)) - values.keys()) for name, values in curves.items()
               if not set(range(200)) <= values.keys()}
    result = dict(status="failed", criterion="B-5", training_directory=str(directory),
                  nonfinite_scalar_tags=nonfinite, missing_iterations=missing,
                  checkpoints=sorted(str(p) for p in directory.glob("model_*.pt")))
    if not missing:
        means = {name: {"iterations_1_20": float(np.mean([values[k] for k in range(20)])),
                        "iterations_181_200": float(np.mean([values[k] for k in range(180, 200)]))}
                 for name, values in curves.items()}
        result.update(means=means,
                      length_pass=means["episode_length"]["iterations_181_200"] >= means["episode_length"]["iterations_1_20"],
                      tracking_pass=None if legacy else
                      means["d_p_step"]["iterations_181_200"] < means["d_p_step"]["iterations_1_20"],
                      tracking_note="no SuiteReward/d_p_step in these logs" if legacy else "step-weighted d_p")
        with (args.out / "smoke_curves.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", *curves])
            writer.writerows([k + 1, *(curves[name][k] for name in curves)] for k in range(200))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 1, figsize=(8, 9), sharex=True, layout="constrained")
        labels = ["Episode length (steps)", "Step-weighted TCP position error d_p (m)", "Total episode reward"]
        for ax, name, label in zip(axes, ("episode_length", "d_p_step", "total_reward"), labels):
            values = curves.get(name, curves["r_ep"] if name == "d_p_step" else None)
            if name == "d_p_step" and legacy:
                label = "Episode-mean r_ep (legacy log)"
            ax.plot(range(1, 201), [values[k] for k in range(200)], linewidth=1.2)
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
        for name in ("total_steps_per_s", "collection_steps_per_s"):
            axes[3].plot(range(1, 201), [curves[name][k] for k in range(200)], label=name)
        axes[3].set_ylabel("Environment steps/s")
        axes[3].grid(alpha=0.25)
        axes[3].legend()
        axes[-1].set_xlabel("PPO iteration")
        fig.savefig(args.out / "smoke_curves.png", dpi=160)
        plt.close(fig)
        result["training_compute_wall_s"] = sum(performance["collection_s"].values()) + sum(performance["learning_s"].values())
    result["finite_checkpoint"] = False
    if result["checkpoints"]:
        import torch
        latest = max(directory.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)

        def finite(value):
            if isinstance(value, torch.Tensor):
                return bool(torch.isfinite(value).all())
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, (tuple, list)):
                return all(finite(v) for v in value)
            if isinstance(value, float):
                return bool(np.isfinite(value))
            return True
        result["finite_checkpoint"] = finite(checkpoint)
        result["latest_checkpoint"] = str(latest)
    if (not missing and not nonfinite and result["finite_checkpoint"]
            and result["length_pass"] and result["tracking_pass"]):
        result["status"] = "passed"
    (args.out / "smoke_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
