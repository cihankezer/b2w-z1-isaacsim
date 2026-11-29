#!/usr/bin/env bash
# WP1 comparison sweep (BASELINE_REWARD_PPO.md §9): train-t1, 1000 iterations, 4096 envs, sequential.
# Each variant changes one thing via a Hydra override (code defaults untouched); save_interval 50 for per-joint std.
#   A: sigma_o = 1.0   B: entropy_coef = 0.005   C: A + B
# Then 50-iteration summaries and T1 evaluations (3 seeds, own processes, in parallel) of the final checkpoints
# and of the reference (3000-iteration run, model_1000.pt). Usage: run_sweep_t1.sh
# A variant whose run directory already finished with exit 0 is reused (resume). SWEEP_SHARED_GPU=1 skips the
# busy-GPU check (researcher-approved sharing). SWEEP_EVAL_PARALLEL (default 4) evaluations run at a time.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
L=repos/robot_lab/logs/t3
REF=$L/diag-wp1-train-t1-3000-20261126T212025Z-aab6eeb6
TRAIN=repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py
SIGMA=env.rewards.rfm_core.params.parameters.sigma_o=1.0
ENT=agent.algorithm.entropy_coef=0.005
declare -A OVERRIDES=([A-sigma-o-1]="$SIGMA" [B-ent-0005]="$ENT" [C-both]="$SIGMA $ENT")
declare -A RUNS
for v in A-sigma-o-1 B-ent-0005 C-both; do
  done_run=$(grep -l '"exit_code":0' $L/diag-wp1-sweep-$v-2*/host_result.json 2>/dev/null | head -1)
  if [ -n "$done_run" ]; then RUNS[$v]=$(dirname "$done_run"); echo "REUSED $v -> ${RUNS[$v]}"; continue; fi
  [ "${SWEEP_SHARED_GPU:-0}" = 1 ] || {
  busy=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v gnome-remote-desktop || true)
  [ -z "$busy" ] || { echo "GPU busy before $v: $busy"; exit 3; }; }
  out=$(LAUNCH_WORKDIR=/t1-run LAUNCH_TASK=t3 evaluation/diagnostics/launch.sh gpu "wp1-sweep-$v" 3600 "$TRAIN" \
        --task RobotLab-Isaac-Suite-Train-T1-Unitree-B2W-Z1-v0 --headless --num_envs 4096 --max_iterations 1000 \
        ${OVERRIDES[$v]} agent.save_interval=50 | tail -1)
  RUNS[$v]=${out#$ROOT/}
  echo "TRAINED $v -> ${RUNS[$v]} $(cat "$ROOT/${RUNS[$v]}/host_result.json")"
  LAUNCH_TASK=t3 evaluation/diagnostics/launch.sh cpu "wp1-sweep-summary-$v" 600 evaluation/diagnostics/summarize_training.py \
    --root "/workspace/${RUNS[$v]}/logs/rsl_rl/train-t1" --every 50 | tail -1
done
[ -n "$(ls -d $L/diag-wp1-sweep-summary-ref-* 2>/dev/null)" ] || LAUNCH_TASK=t3 evaluation/diagnostics/launch.sh cpu wp1-sweep-summary-ref 600 evaluation/diagnostics/summarize_training.py \
  --root "/workspace/$REF/logs/rsl_rl/train-t1" --every 50 | tail -1
declare -A CKPT=([ref1000]=$(ls "$REF"/logs/rsl_rl/train-t1/*/model_1000.pt))
for v in A-sigma-o-1 B-ent-0005 C-both; do CKPT[$v]=$(ls "${RUNS[$v]}"/logs/rsl_rl/train-t1/*/model_999.pt); done
for v in ref1000 A-sigma-o-1 B-ent-0005 C-both; do
  LAUNCH_TASK=t3 evaluation/diagnostics/launch.sh gpu "wp1-sweep-t1eval-$v" 10800 evaluation/eval_t1.py --mode evaluate \
    --controller policy --checkpoint "/workspace/${CKPT[$v]}" --seeds 1101,1102,1103 --num-envs 10 \
    --out /t1-run/artifacts/eval > /dev/null 2>&1 &
  sleep 20
  while [ "$(jobs -rp | wc -l)" -ge "${SWEEP_EVAL_PARALLEL:-4}" ]; do sleep 30; done
done
wait
echo SWEEP_DONE
