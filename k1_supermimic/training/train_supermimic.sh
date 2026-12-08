#!/usr/bin/env bash
# Train a deployable SuperMimic motion tracker for Booster K1.
#
#   bash train_supermimic.sh <motion.npz[,more.npz]> [run_name] [gpu] [extra tyro args...]
#
# Deployable settings (differ from SuperMimic's defaults):
#   --runner.actor_obs proprio      actor sees only IMU + joint encoders + last action
#                                   (default "rep_state" uses privileged full state -> not deployable)
#   --runner.history_length 10      10-frame proprioceptive history, as in the paper
# Everything else follows the paper (Table A.5): 4096 envs, H=32 imagined steps,
# world model MLP(2048x3), cosine LR decay, return-based reset sampling.
# Logs: supermimic/logs/SuperMimic-GenCoord-K1/<timestamp>/ (+ W&B project "supermimic").
# Checkpoints and ONNX (policy_motion.onnx) are written every --runner.save-interval iterations.
#
# Offline (no W&B account):  WANDB_MODE=offline bash train_supermimic.sh ...
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$(dirname "$HERE")")"
MOTION="${1:?motion npz}"; RUN="${2:-k1_$(basename "${MOTION%%,*}" .npz)}"; GPU="${3:-0}"
shift $(( $# >= 3 ? 3 : $# ))
TASK="${TASK:-SuperMimic-GenCoord-K1}"   # or SuperMimic-MaxCoord-K1

MOTION_ABS="$(python3 -c "import os,sys; print(','.join(os.path.abspath(p) for p in sys.argv[1].split(',')))" "$MOTION")"
cd "$WS/supermimic"
CUDA_VISIBLE_DEVICES="$GPU" uv run src/supermimic/scripts/train.py "$TASK" \
  --motion-file "$MOTION_ABS" \
  --num-envs "${NUM_ENVS:-4096}" \
  --runner.run-name "$RUN" \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.save-interval "${SAVE_INTERVAL:-2000}" \
  "$@"
