"""WP1 §8 smoke gates for a 200-iteration train.py run (teacher or student). CPU only; reads TensorBoard + checkpoints.

Gates (WP1_DR_TEACHER_STUDENT.md v0.4 §8, TS-A3): no NaN/Inf in any logged scalar or the final checkpoint;
action std (Policy/mean_noise_std) < 1.0 at every iteration; mean episode length over iterations 181-200 >
mean over 1-20. Recorded: total and collection-only env-steps/s; estimator loss trend (student).
"""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="training run dir (contains logs/rsl_rl/<exp>/<ts>/)")
    parser.add_argument("--steps-per-iteration", type=int, default=24 * 4096)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts/smoke_gates.json"))
    args = parser.parse_args()
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    logdirs = sorted(p.parent for p in args.run.glob("logs/rsl_rl/*/*/events.out.tfevents.*"))
    if len(logdirs) != 1:
        raise SystemExit(f"expected one training log dir, found {logdirs}")
    logdir = logdirs[0]
    ev = EventAccumulator(str(logdir), size_guidance={"scalars": 0}).Reload()
    scalars = {t: [(e.step, e.value) for e in ev.Scalars(t)] for t in ev.Tags()["scalars"]}
    nonfinite = sorted(t for t, v in scalars.items() if any(not math.isfinite(x) for _, x in v))
    series = lambda tag: [x for _, x in sorted(scalars[tag])]  # noqa: E731
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    std = series("Policy/mean_noise_std")
    length = series("Train/mean_episode_length")
    fps = series("Perf/total_fps")
    collection = [args.steps_per_iteration / t for t in series("Perf/collection time") if t > 0]
    ckpts = sorted(logdir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    state = torch.load(ckpts[-1], map_location="cpu", weights_only=False)["model_state_dict"]
    ckpt_finite = all(bool(torch.isfinite(v).all()) for v in state.values() if torch.is_tensor(v))
    result = dict(logdir=str(logdir), iterations=len(std), checkpoint=str(ckpts[-1]), checkpoint_finite=ckpt_finite,
                  nonfinite_tags=nonfinite, std_max=max(std), std_first=std[0], std_last=std[-1],
                  episode_length_1_20=mean(length[:20]), episode_length_181_200=mean(length[180:200]),
                  total_steps_per_s_mean=mean(fps), total_steps_per_s_1_20=mean(fps[:20]),
                  total_steps_per_s_181_200=mean(fps[180:200]), collection_steps_per_s_mean=mean(collection))
    if "Loss/estimator" in scalars:
        est = series("Loss/estimator")
        result.update(estimator_loss_1_20=mean(est[:20]), estimator_loss_181_200=mean(est[180:200]))
    gates = dict(iterations_200=len(std) >= 200, no_nan=not nonfinite and ckpt_finite, std_below_1=max(std) < 1.0,
                 episode_length_increasing=result["episode_length_181_200"] > result["episode_length_1_20"])
    result.update(gates=gates, status="passed" if all(gates.values()) else "failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
