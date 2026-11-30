#!/usr/bin/env bash
# WP1 DR stage-1 GPU verification queue (no training). Each item is its own launch.sh process under logs/wp1/.
#   run_wp1_dr_checks.sh <item> [<item> ...]      items: see case below
# Before every launch: >= 6 GB free on the allocated GPU (config.yaml), else stop.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GPU_UUID=${ISAAC_GPU_UUID:-$(awk '/uuid:/{print $2; exit}' "$ROOT/config.yaml")}
L=$ROOT/evaluation/diagnostics/launch.sh
REF=/workspace/repos/robot_lab/logs
gpu_free() {
  local free
  free=$(nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  echo "$(date -u +%FT%TZ) GPU $GPU_UUID free ${free} MiB"
  [ "$free" -ge 6144 ] || { echo "less than 6 GB free: stop"; exit 3; }
}
run() { gpu_free; LAUNCH_TASK=wp1 ISAAC_GPU_UUID=$GPU_UUID "$L" gpu "$@"; }
for item in "$@"; do
  case $item in
    build|readback|friction|a6|a3|a1|latency|fallback)
      run "dr-$item" 1800 evaluation/diagnostics/wp1_dr_checks.py --check "$item" ${FRICTION_FILTER:+--ground-filter "$FRICTION_FILTER"} ;;
    a3-dt1ms) run dr-a3-dt1ms 1800 evaluation/diagnostics/wp1_dr_checks.py --check a3 --sim-dt 0.001 ;;
    materials-dr) run dr-materials-dr 900 evaluation/diagnostics/wp1_dr_checks.py --check materials --preset train-t1-dr-teacher ;;
    materials-nominal) run dr-materials-nominal 900 evaluation/diagnostics/wp1_dr_checks.py --check materials --preset train-t1 ;;
    a5-t1) run a5-t1 1800 evaluation/suite_trace.py --preset t1 --reference $REF/t3/diag-v11-ref-t1-20261126T104822Z-bd2f0bb1/artifacts/trace.npz ;;
    a5-t2) run a5-t2 1800 evaluation/suite_trace.py --preset t2 --reference $REF/t3/diag-v11-ref-t2-20261126T104955Z-e953af0a/artifacts/trace.npz ;;
    a5-train-t1) run a5-train-t1 1800 evaluation/suite_trace.py --preset train-t1 --reference $REF/t3/diag-v11-ref-train-t1-20261126T105023Z-5d4dcd67/artifacts/trace.npz ;;
    a5-train-t1t2) run a5-train-t1t2 1800 evaluation/suite_trace.py --preset train-t1t2 --reference $REF/t3/diag-v11-ref-train-t1t2-20261126T105053Z-c7ee6e7e/artifacts/trace.npz ;;
    a5-train-t3) run a5-train-t3 1800 evaluation/suite_trace.py --preset train-t3 --reference $REF/t3/diag-v12-train-t3-reference-20261126T105809Z-c3a61120/artifacts/trace.npz ;;
    a9-train-t4s) run a9-train-t4s 1800 evaluation/suite_trace.py --preset train-t4s --payload-fixed 0 --reference $REF/t4/a1-train-t1t2-20261127T223803Z-6f547d1d/artifacts/trace.npz ;;
    a9-train-t4) run a9-train-t4 1800 evaluation/suite_trace.py --preset train-t4 --payload-fixed 0 --reference $REF/t4/a1-train-t3-20261127T223935Z-99937908/artifacts/trace.npz ;;
    a9r-train-t4s) run a9r-train-t4s 1800 evaluation/suite_trace.py --preset train-t4s --strict ${A9R_REF:+--reference "$A9R_REF"} ;;
    smoke-teacher)   # §8 smoke: 200 iterations, ordinary installed train.py (B-5 style)
      LAUNCH_WORKDIR=/t1-run run wp1-smoke-teacher 7200 repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py \
        --task RobotLab-Isaac-Suite-Train-T1-DR-Teacher-Unitree-B2W-Z1-v0 --headless --num_envs 4096 --max_iterations 200 ;;
    smoke-student)   # needs TEACHER_CKPT (container path of the teacher smoke checkpoint)
      [ -n "${TEACHER_CKPT:-}" ] || { echo "TEACHER_CKPT unset"; exit 2; }
      LAUNCH_WORKDIR=/t1-run run wp1-smoke-student 7200 repos/robot_lab/scripts/reinforcement_learning/rsl_rl/train.py \
        --task RobotLab-Isaac-Suite-Train-T1-DR-Student-Unitree-B2W-Z1-v0 --headless --num_envs 4096 --max_iterations 200 \
        "agent.policy.teacher_checkpoint=$TEACHER_CKPT" ;;
    *) echo "unknown item $item"; exit 2 ;;
  esac
  echo "$(date -u +%FT%TZ) done $item"
done
