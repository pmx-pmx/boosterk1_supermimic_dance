#!/usr/bin/env bash
# Copy the newest exported policy (policy_motion.onnx + checkpoints) of a run to deploy/.
#
#   bash collect_onnx.sh [log_dir]   (default: newest supermimic/logs/SuperMimic-GenCoord-K1/*)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$(dirname "$HERE")")"
LOG="${1:-$(ls -td "$WS"/supermimic/logs/SuperMimic-*-K1/*/ | head -1)}"
ONNX="$(ls -t "$LOG"/policy_motion.onnx "$LOG"/*/policy_motion.onnx 2>/dev/null | head -1)"
[[ -n "$ONNX" ]] || { echo "no policy_motion.onnx under $LOG (exported at every save_interval)"; exit 1; }
mkdir -p "$WS/deploy"
cp "$ONNX" "$WS/deploy/k1_policy_motion.onnx"
echo "copied $ONNX -> $WS/deploy/k1_policy_motion.onnx"
echo "sim2sim: cd $WS/supermimic && uv run python ../k1_supermimic/training/sim2sim_mujoco.py --onnx ../deploy/k1_policy_motion.onnx --motion ../motions/<motion>.npz"
