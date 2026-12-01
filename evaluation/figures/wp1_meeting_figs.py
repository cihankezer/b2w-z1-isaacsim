"""WP1 weekly-meeting figures from existing logs (CPU only; no simulator, no new runs).

  F1  T1 accuracy: nominal baseline v0.9 policy vs oracle vs DLS-IK (steady position / orientation error, mean and
      median over successful fixed targets, pooled over seeds; 5 cm / 0.1 rad target lines). DLS-IK is marked as
      affected by open item P-2 (BASELINE_REWARD_PPO.md).
  F2  WP1 DR teacher training curves (step-weighted d_p, d_theta, episode length, action std) with nominal v0.9
      train-t1 overlaid; plateau-rule blocks 2001-2500 and 2501-3000 shaded (WP1 §8).
  F3  T4 payload feasibility (pinned artifacts, k = 1.0 and 0.8): m_max per height band (training pool) and
      coverage at 2.0 kg per band and set.
  F4  Time per training iteration: collection / learning from TensorBoard (nominal v0.9 train-t1, DR teacher before
      the recorder fix = §8 smoke run, after = full run; median over iterations 100-199), and the component
      breakdown of the one timing run (DR teacher, before the fix; CUDA-synchronized timers, upper bounds).
  F5  Block diagram of the WP1 teacher and student (wp1_policies.py, rsl_rl_wp1_cfg.py).

Run in the Isaac image (numpy, matplotlib, tensorboard), e.g.
  LAUNCH_TASK=wp1 evaluation/diagnostics/launch.sh cpu meeting-figs 900 evaluation/figures/wp1_meeting_figs.py
then copy <run>/artifacts/figures/*.png to repos/robot_lab/logs/wp1/figures/<date>/ (the repo is mounted read-only).
Every number is read from the run directories below; sources.json lists them with the values plotted.
"""

import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

LOGS = Path(__file__).resolve().parents[2] / "repos/robot_lab/logs"
T1_RUNS = {   # (label, glob of trial_summary.csv relative to LOGS, run id)
    "policy": ("v0.9 policy\n(3 seeds)",
               "t3/diag-wp1-t1eval-3000-20261127T074239Z-81d28282/artifacts/eval/seed-*/trial_summary.csv"),
    "oracle": ("Oracle\n(seed 1101)",
               "t3/diag-reg-t1-v21-20261124T130420Z-949b131f/artifacts/validation/runs/evaluate_1/artifacts/"
               "seed-*/trial_summary.csv"),
    "ik": ("DLS-IK (3 seeds)\naffected by P-2",
           "t3/diag-t1eval-ik-v21-20261127T133015Z-739d076f/artifacts/eval/seed-*/trial_summary.csv"),
}
TEACHER_RUN = "wp1/diag-wp1-teacher-7000-20261130T185251Z-5e1321bc"
SMOKE_TEACHER_RUN = "wp1/diag-wp1-smoke-teacher-20261130T173443Z-cce25943"
V09_RUN = "t3/diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6"
TIMING_RUN = "wp1/diag-wp1-timing-k08-20261130T184346Z-2d423de0"     # train preset k = 0.8
FEASIBILITY = {1.0: "t3/t4-a8-k1.0-20261129T132733Z-4d196d09", 0.8: "t3/t4-a8-k0.8-20261129T132845Z-ff6cb64b"}
TARGET_P_M, TARGET_O_RAD = 0.05, 0.10
PLATEAU_BLOCKS = ((2001, 2500), (2501, 3000))
SMOOTH = 50                           # iterations, centred moving mean in F2
PERF_WINDOW = (100, 199)              # iterations for F4 (the smoke run has 200)

# Style: reference light palette (dataviz skill references/palette.md), validated; text inks, recessive grid.
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", green="#008a17",
         violet="#6a4ce2", gray="#9c9c9c")
FIGSIZE = (13.33, 7.5)                # 16:9 slide
SOURCES = {}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17,
        "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15, "figure.titlesize": 22,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "hatch.color": SURFACE, "hatch.linewidth": 2.0})


def save(fig, out, name, note):
    import textwrap
    fig.text(0.01, 0.01, textwrap.fill(note, 160), fontsize=11, color=INK2, ha="left", va="bottom")
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def label_bars(ax, bars, fmt, inside=False):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=13, color=INK)


# ------------------------------------------------------------------------------------------------ F1

def t1_rows(pattern):
    files = sorted(glob.glob(str(LOGS / pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    rows = []
    for f in files:
        with open(f) as fh:
            rows += [r for r in csv.DictReader(fh) if r["family"] == "fixed" and r["success"] == "True"]
    p = np.array([float(r["steady_position_m_mean"]) for r in rows])
    o = np.array([float(r["steady_orientation_geodesic_rad_mean"]) for r in rows])
    return files, p, o


def fig_t1(out):
    stats = {}
    for key, (label, pattern) in T1_RUNS.items():
        files, p, o = t1_rows(pattern)
        stats[key] = dict(label=label, n=len(p), seeds=len(files), p_mean=p.mean(), p_median=np.median(p),
                          o_mean=o.mean(), o_median=np.median(o), both=int(((p <= TARGET_P_M) & (o <= TARGET_O_RAD)).sum()))
    SOURCES["F1"] = dict(runs={k: v[1] for k, v in T1_RUNS.items()},
                         values={k: {a: (float(b) if not isinstance(b, str) else b) for a, b in s.items()}
                                 for k, s in stats.items()})
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    keys = list(T1_RUNS)
    colors = [C["blue"], C["orange"], C["aqua"]]
    x = np.arange(len(keys))
    w = 0.38
    for ax, (metric, unit, target, tlabel) in zip(axes, (("p", "m", TARGET_P_M, "target 5 cm"),
                                                         ("o", "rad", TARGET_O_RAD, "target 0.1 rad"))):
        mean = [stats[k][f"{metric}_mean"] for k in keys]
        med = [stats[k][f"{metric}_median"] for k in keys]
        b1 = ax.bar(x - w / 2 - 0.01, mean, w, color=colors, edgecolor=SURFACE, linewidth=2)
        b2 = ax.bar(x + w / 2 + 0.01, med, w, color=colors, edgecolor=SURFACE, linewidth=2, hatch="//", alpha=0.75)
        label_bars(ax, b1, "{:.3f}" if unit == "m" else "{:.2f}")
        label_bars(ax, b2, "{:.3f}" if unit == "m" else "{:.2f}")
        ax.axhline(target, color=INK, linestyle="--", linewidth=2)
        ax.annotate(tlabel, (x[-1] + 0.62, target), xytext=(0, 4), textcoords="offset points", ha="right",
                    va="bottom", fontsize=14, color=INK)
        ax.set_xticks(x, [stats[k]["label"] for k in keys], fontsize=14)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_ylim(0, max(mean + med) * 1.18)
        ax.set_ylabel(("Steady position error" if metric == "p" else "Steady orientation error (geodesic)") +
                      f" ({unit})")
        ax.set_title("Position" if metric == "p" else "Orientation")
    for tick in axes[0].get_xticklabels() + axes[1].get_xticklabels():
        if "P-2" in tick.get_text():
            tick.set_color(INK2)
            tick.set_fontstyle("italic")
    axes[0].legend(handles=[Patch(facecolor=C["gray"], label="mean"),
                            Patch(facecolor=C["gray"], hatch="//", label="median")], loc="upper right")
    counts = ", ".join(f"{stats[k]['label'].split(chr(10))[0]}: {stats[k]['both']}/{stats[k]['n']}" for k in keys)
    fig.suptitle("T1 accuracy (protocol 2.1.0, fixed targets, successful trials)")
    fig.text(0.5, 0.885, f"Targets meeting 5 cm and 0.1 rad: {counts}", ha="center", fontsize=14, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    save(fig, out, "F1_t1_accuracy",
         "Mean and median over successful fixed targets, pooled over seeds (trial_summary.csv). Oracle commands the "
         "sampled joint configuration. DLS-IK uses link-CoM Jacobian rows with a link-origin error (open item P-2, "
         "BASELINE_REWARD_PPO.md); its numbers may change.")


# ------------------------------------------------------------------------------------------------ F2

def scalars(run, tags):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = glob.glob(str(LOGS / run / "logs/rsl_rl/*/*/events*"))
    if len(files) != 1:
        raise FileNotFoundError(f"{run}: expected one event file, got {files}")
    acc = EventAccumulator(files[0], size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in tags:
        if tag in acc.Tags()["scalars"]:
            s = acc.Scalars(tag)
            out[tag] = (np.array([e.step for e in s]), np.array([e.value for e in s], dtype=float))
    return files[0], out


def moving_mean(y, n):
    if len(y) < n:
        return y
    k = np.ones(n) / n
    pad = np.pad(y, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def fig_training(out):
    panels = (("SuiteReward/d_p_step", "d_p (m)", "Step-weighted position error"),
              ("SuiteReward/d_theta_step", "d_θ (rad)", "Step-weighted orientation error"),
              ("Train/mean_episode_length", "steps", "Mean episode length"),
              ("Policy/mean_noise_std", "std (normalized action)", "Mean action std"))
    tags = [p[0] for p in panels]
    f_t, teacher = scalars(TEACHER_RUN, tags)
    f_v, v09 = scalars(V09_RUN, tags)
    SOURCES["F2"] = dict(teacher=f_t, v09=f_v, smoothing=f"centred moving mean, {SMOOTH} iterations",
                         tags_missing_in_v09=[t for t in tags if t not in v09])
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    for ax, (tag, ylabel, title) in zip(axes.ravel(), panels):
        for i, (a, b) in enumerate(PLATEAU_BLOCKS):
            ax.axvspan(a, b, color=C["gray"], alpha=0.12 if i == 0 else 0.24, linewidth=0)
        if tag in v09:
            x, y = v09[tag]
            ax.plot(x, moving_mean(y, SMOOTH), color=C["orange"], label="Nominal v0.9 train-t1")
        x, y = teacher[tag]
        ax.plot(x, moving_mean(y, SMOOTH), color=C["blue"], label="DR teacher (train-t1-dr-teacher)")
        ax.set_title(title, fontsize=17)
        ax.set_ylabel(ylabel, fontsize=15)
        late = np.concatenate([moving_mean(d[tag][1], SMOOTH)[d[tag][0] >= 100] for d in (teacher, v09) if tag in d])
        ax.set_ylim(0, late.max() * 1.15)
    for ax in axes[1]:
        ax.set_xlabel("Training iteration")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=C["gray"], alpha=0.3, label="plateau-rule blocks 2001-2500 / 2501-3000"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93), fontsize=14)
    fig.suptitle("WP1 DR teacher training (7000 iterations, 4096 envs, seed 42)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    save(fig, out, "F2_teacher_training",
         f"TensorBoard scalars, {SMOOTH}-iteration centred moving mean; y-axes scaled to iterations >= 100 (the first "
         "iterations of d_p reach 1.9 m). v0.9: 3000 iterations, nominal train-t1 (no DR). Plateau rule (WP1 §8): "
         "block means of 2501-3000 vs 2001-2500 each improve < 3 %.")


# ------------------------------------------------------------------------------------------------ F3

def load_feasibility(k):
    path = LOGS / FEASIBILITY[k] / "artifacts/payload_feasibility.npz"
    with np.load(path, allow_pickle=False) as d:
        arrays = {n: d[n] for n in d.files if n != "metadata"}
        meta = json.loads(str(d["metadata"]))
    return path, arrays, meta


def fig_feasibility(out):
    data = {k: load_feasibility(k) for k in FEASIBILITY}
    bands = [b[0] for b in data[1.0][2]["config"]["height_bands"]]
    sets = ("train", "eval", "t1", "t2")
    cover, counts = {}, {}
    for k, (_, arr, _) in data.items():
        for s in sets:
            m, band = arr[f"{s}_m_max"], arr[f"{s}_height_band"]
            for i, b in enumerate(bands):
                sel = band == i
                counts[(k, s, b)] = int(sel.sum())
                cover[(k, s, b)] = float((m[sel] >= 2.0).mean()) if sel.any() else None
    SOURCES["F3"] = dict(files={str(k): str(v[0]) for k, v in data.items()},
                         coverage_2kg={f"k{k}/{s}/{b}": v for (k, s, b), v in cover.items()},
                         counts={f"k{k}/{s}/{b}": v for (k, s, b), v in counts.items()},
                         home_m_max={str(k): float(v[1]["home_m_max"][0]) for k, v in data.items()})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw=dict(width_ratios=(1.4, 1)))
    used = [b for b in bands if counts[(1.0, "train", b)] > 0]
    x = np.arange(len(used))
    w = 0.19
    quant = {}
    for j, (k, color) in enumerate(((1.0, C["blue"]), (0.8, C["orange"]))):
        arr = data[k][1]
        vals = [arr["train_m_max"][arr["train_height_band"] == bands.index(b)] for b in used]
        mins, p5 = [float(v.min()) for v in vals], [float(np.percentile(v, 5)) for v in vals]
        quant[str(k)] = dict(min=dict(zip(used, mins)), p5=dict(zip(used, p5)),
                             median=dict(zip(used, [float(np.median(v)) for v in vals])))
        b1 = ax1.bar(x + (2 * j - 1.5) * w, mins, w * 0.95, color=color, edgecolor=SURFACE, linewidth=2)
        b2 = ax1.bar(x + (2 * j - 0.5) * w, p5, w * 0.95, color=color, edgecolor=SURFACE, linewidth=2, hatch="//",
                     alpha=0.75)
        for bars in (b1, b2):
            for bar in (b for b in bars if b.get_height() < 2.5):
                ax1.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=11)
    SOURCES["F3"]["train_quantiles"] = quant
    ax1.axhline(2.0, color=INK, linestyle="--", linewidth=2)
    ax1.set_xticks(x, [f"{b}\n(n = {counts[(1.0, 'train', b)]})" for b in used])
    ax1.set_xlabel("Goal height band (training pool)")
    ax1.set_ylabel("m_max (kg), capped at 2.5")
    ax1.set_ylim(0, 3.1)
    medians = sorted({round(v, 3) for q in quant.values() for v in q["median"].values()})
    ax1.set_title(f"m_max per band: minimum and 5th percentile\n(median {', '.join(map(str, medians))} kg; "
                  "unlabelled bars are at the 2.5 kg cap)", fontsize=15)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(facecolor=C["blue"], label="k = 1.0 (nominal eval)"),
                        Patch(facecolor=C["orange"], label="k = 0.8 (training)"),
                        Patch(facecolor=C["gray"], label="minimum"),
                        Patch(facecolor=C["gray"], hatch="//", label="5th percentile"),
                        Line2D([], [], color=INK, linestyle="--", label="2.0 kg (training max) / stop gate 0.5")],
               loc="upper center", ncol=5, fontsize=12, bbox_to_anchor=(0.5, 0.875))
    for j, (k, color) in enumerate(((1.0, C["blue"]), (0.8, C["orange"]))):
        v = [cover[(k, "train", b)] for b in used]
        bars = ax2.bar(x + (j - 0.5) * 0.4, v, 0.38, color=color, edgecolor=SURFACE, linewidth=2)
        for bar, val in zip(bars, v):
            ax2.annotate(f"{val:.2f}", (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=12)
    ax2.axhline(0.5, color=INK, linestyle="--", linewidth=2)
    ax2.set_xticks(x, used)
    ax2.set_xlabel("Goal height band (training pool)")
    ax2.set_ylabel("Fraction with m_max ≥ 2.0 kg")
    ax2.set_ylim(0, 1.2)
    lowest = {k: min(v for (kk, _, _), v in cover.items() if kk == k and v is not None) for k in FEASIBILITY}
    ax2.set_title(f"Coverage at 2.0 kg (training pool)\nmin over all sets and bands: "
                  f"{lowest[1.0]:.2f} / {lowest[0.8]:.2f}", fontsize=15)
    home = SOURCES["F3"]["home_m_max"]
    fig.suptitle(f"T4 payload feasibility (static screen |τ| ≤ 0.8·k·τ_max)\nhome m_max {home['1.0']:.2f} / "
                 f"{home['0.8']:.2f} kg for k = 1.0 / 0.8", fontsize=19)
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    save(fig, out, "F3_payload_feasibility",
         "Pinned artifacts payload_feasibility.npz (A-T4-8, 2026-11-29). m_max = largest payload with every lighter one "
         "feasible at the goal posture and along its 10-point segment check; capped at 2.5 kg. Sets: train pool, "
         "eval pool, T1 targets, T2 targets. "
         "Static screen only (acceleration torques ignored).")


# ------------------------------------------------------------------------------------------------ F4

def fig_timing(out):
    perf = {}
    for key, run, label in (("nominal", V09_RUN, "Nominal v0.9\ntrain-t1"),
                            ("before", SMOKE_TEACHER_RUN, "DR teacher\nbefore fix"),
                            ("after", TEACHER_RUN, "DR teacher\nafter fix")):
        f, s = scalars(run, ("Perf/collection time", "Perf/learning_time", "Perf/total_fps"))
        win = lambda t: s[t][1][(s[t][0] >= PERF_WINDOW[0]) & (s[t][0] <= PERF_WINDOW[1])]  # noqa: E731
        perf[key] = dict(label=label, file=f, collection=float(np.median(win("Perf/collection time"))),
                         learning=float(np.median(win("Perf/learning_time"))),
                         fps=float(np.median(win("Perf/total_fps"))))
    timing = json.loads((LOGS / TIMING_RUN / "artifacts/timing.json").read_text())
    t = timing["per_iteration_s"]
    comp = {"Payload reset": t["payload_reset"], "Physics": t["physics"],
            "Other env step": t["rest_of_env_step"] - t["physics"], "Privileged obs": t["privileged_obs"],
            "Goal sampling": t["goal_sampling"], "Learning": t["learning"],
            "Other (latency, act, storage, runner)": t["latency_action"] + t["policy_act"] + t["storage"]
            + (t["iteration_wall"] - t["env_step"] - t["policy_act"] - t["storage"] - t["learning"])}
    SOURCES["F4"] = dict(tensorboard={k: {a: b for a, b in v.items() if a != "label"} for k, v in perf.items()},
                         window=PERF_WINDOW, timing_run=str(LOGS / TIMING_RUN / "artifacts/timing.json"),
                         components_s=comp, iteration_wall_s=t["iteration_wall"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw=dict(width_ratios=(1, 1.3)))
    keys = list(perf)
    x = np.arange(len(keys))
    col = [perf[k]["collection"] for k in keys]
    lrn = [perf[k]["learning"] for k in keys]
    ax1.bar(x, col, 0.6, color=C["blue"], edgecolor=SURFACE, linewidth=2, label="collection")
    ax1.bar(x, lrn, 0.6, bottom=col, color=C["orange"], edgecolor=SURFACE, linewidth=2, label="learning")
    for i, k in enumerate(keys):
        total = col[i] + lrn[i]
        ax1.annotate(f"{total:.2f} s\n{perf[k]['fps'] / 1000:.0f} k steps/s", (x[i], total), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=13)
        ax1.annotate(f"{col[i]:.2f}", (x[i], col[i] / 2), ha="center", va="center", fontsize=13, color=SURFACE)
    ax1.set_xticks(x, [perf[k]["label"] for k in keys], fontsize=14)
    ax1.set_ylabel("Time per iteration (s)")
    ax1.set_ylim(0, max(c + l for c, l in zip(col, lrn)) * 1.3)
    ax1.set_title(f"Collection / learning (TensorBoard,\nmedian of iterations {PERF_WINDOW[0]}-{PERF_WINDOW[1]})",
                  fontsize=16)
    ax1.legend(loc="upper left")
    palette = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"]]
    left = 0.0
    for (name, val), color in zip(comp.items(), palette):
        ax2.barh(0, val, 0.5, left=left, color=color, edgecolor=SURFACE, linewidth=2, label=f"{name}: {val:.2f} s")
        if val >= 0.3:
            ax2.annotate(f"{val:.2f}", (left + val / 2, 0), ha="center", va="center", fontsize=13, color=INK)
        left += val
    ax2.set_xlim(0, left * 1.05)
    ax2.set_ylim(-0.4, 1.3)
    ax2.set_yticks([])
    ax2.set_xlabel("Time per iteration (s)")
    ax2.set_title(f"DR teacher before fix, by component (timing run,\n{timing['num_envs']} envs, "
                  f"{timing['iterations_averaged']} iterations; total {t['iteration_wall']:.2f} s)", fontsize=16)
    ax2.legend(loc="upper left", fontsize=13, ncol=2)
    ax2.grid(axis="y", visible=False)
    fig.suptitle("Time per training iteration (24 env steps × 4096 envs)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, out, "F4_iteration_time",
         "Recorder fix = 578382a (DR presets without recorders). Component timers are CUDA-synchronized (upper bounds); "
         "no component timing exists for nominal train-t1 or after the fix.")


# ------------------------------------------------------------------------------------------------ F5

def box(ax, xy, w, h, text, color, fontsize=13):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor=color, edgecolor=INK2, linewidth=1.5))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fontsize, color=INK)


def arrow(ax, a, b, style="-|>", color=INK2, ls="-", text=None, toff=(0, 0)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=18, color=color, linewidth=2, linestyle=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1], text, fontsize=11, color=INK2,
                ha="center", va="center")


def fig_diagram(out):
    obs, net, lat, loss = "#e8f1fc", "#fde9de", "#d9f4ee", "#f2f2f2"
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax in axes:
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.08, 1)
        ax.axis("off")
    # Teacher
    ax = axes[0]
    ax.set_title("Teacher (PPO)", fontsize=19)
    box(ax, (0.2, 0.85), 0.34, 0.1, "privileged group\n73 dims (DR params,\nwheel forces, TCP twist)", obs, 11)
    box(ax, (0.2, 0.6), 0.3, 0.1, "encoder E\nMLP [256, 128]", net)
    box(ax, (0.2, 0.38), 0.22, 0.08, "latent z (32)", lat)
    box(ax, (0.72, 0.85), 0.34, 0.1, "policy obs 95\n(normalized)", obs)
    box(ax, (0.6, 0.38), 0.34, 0.1, "actor\nMLP [512, 256, 128]", net)
    box(ax, (0.6, 0.14), 0.28, 0.08, "actions (22)", obs)
    box(ax, (0.88, 0.6), 0.25, 0.13, "critic\n[512, 256, 128]\nin: policy +\nprivileged", net, 11)
    arrow(ax, (0.2, 0.8), (0.2, 0.65))
    arrow(ax, (0.2, 0.55), (0.2, 0.42))
    arrow(ax, (0.31, 0.38), (0.43, 0.38), text="concat", toff=(0, 0.03))
    arrow(ax, (0.66, 0.8), (0.6, 0.43))
    arrow(ax, (0.6, 0.33), (0.6, 0.18))
    arrow(ax, (0.8, 0.8), (0.86, 0.66))
    arrow(ax, (0.37, 0.84), (0.79, 0.64), ls="--")
    box(ax, (0.22, 0.04), 0.42, 0.09, "PPO loss (surrogate + value)\ntrains E, actor, critic", loss, 12)
    # Student
    ax = axes[1]
    ax.set_title("Student (PPO + estimator)", fontsize=19)
    box(ax, (0.2, 0.85), 0.34, 0.1, "proprio history\n10 frames × 72 = 720", obs)
    box(ax, (0.2, 0.6), 0.3, 0.1, "history encoder S\nMLP [512, 256]", net)
    box(ax, (0.2, 0.38), 0.22, 0.08, "ẑ (32)", lat)
    box(ax, (0.72, 0.85), 0.34, 0.1, "policy obs 95\n(normalized)", obs)
    box(ax, (0.6, 0.38), 0.34, 0.1, "actor (warm start\nfrom teacher)", net)
    box(ax, (0.6, 0.14), 0.28, 0.08, "actions (22)", obs)
    box(ax, (0.88, 0.6), 0.25, 0.13, "critic (warm\nstart), in: policy\n+ privileged", net, 11)
    box(ax, (0.2, 0.17), 0.3, 0.08, "E frozen (teacher)\non privileged → z", "#eeeeee", 11)
    arrow(ax, (0.2, 0.8), (0.2, 0.65))
    arrow(ax, (0.2, 0.55), (0.2, 0.42))
    arrow(ax, (0.31, 0.38), (0.43, 0.38), text="detach", toff=(0, 0.03))
    arrow(ax, (0.66, 0.8), (0.6, 0.43))
    arrow(ax, (0.6, 0.33), (0.6, 0.18))
    arrow(ax, (0.8, 0.8), (0.86, 0.66))
    arrow(ax, (0.2, 0.21), (0.2, 0.34), ls="--", text="target sg(z)", toff=(0.1, 0))
    box(ax, (0.2, 0.0), 0.4, 0.09, "L_est = ‖ẑ − sg(z)‖²\ntrains S only (own Adam)", loss, 12)
    box(ax, (0.76, 0.0), 0.44, 0.09, "PPO loss: actor, critic\n(not E, not S)", loss, 12)
    fig.suptitle("WP1 teacher / student (wp1_policies.py; 7000 / 4000 iterations)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, out, "F5_teacher_student",
         "Dashed: privileged input to the critic (teacher) / estimator target (student). Activation ELU; latent 32.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("/t1-run/artifacts/figures"))
    parser.add_argument("--only", nargs="*", choices=("F1", "F2", "F3", "F4", "F5"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    figs = dict(F1=fig_t1, F2=fig_training, F3=fig_feasibility, F4=fig_timing, F5=fig_diagram)
    for name, fn in figs.items():
        if not args.only or name in args.only:
            fn(args.out)
    (args.out / "sources.json").write_text(json.dumps(SOURCES, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
