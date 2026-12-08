#!/usr/bin/env bash
# BeyondMimic-style PPO baseline on the same K1 task (mjlab), for comparison with SuperMimic.
#
#   bash train_ppo_baseline.sh <motion.npz> [run_name] [gpu] [extra tyro args...]
#
# Logs: mjlab_research/logs/rsl_rl/k1_tracking/<timestamp>/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$(dirname "$HERE")")"
MOTION="$(python3 -c "import os,sys; print(os.path.abspath(sys.argv[1]))" "${1:?motion npz}")"
RUN="${2:-k1_ppo}"; GPU="${3:-0}"
shift $(( $# >= 3 ? 3 : $# ))
cd "$WS/supermimic"   # same uv env (mjlab is an editable dependency)
CUDA_VISIBLE_DEVICES="$GPU" uv run train Mjlab-Tracking-Flat-Booster-K1 \
  --env.commands.motion.motion-file "$MOTION" \
  --env.scene.num-envs "${NUM_ENVS:-4096}" \
  --agent.run-name "$RUN" \
  "$@"
