#!/usr/bin/env bash
# Play back a trained SuperMimic K1 policy (viser viewer in the browser by default).
#
#   bash play.sh <wandb_run_path entity/supermimic/run_id> [motion.npz]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$(dirname "$HERE")")"
RUN_PATH="${1:?W&B run path, e.g. myteam/supermimic/abc123}"
EXTRA=()
if [[ $# -ge 2 ]]; then EXTRA=(--motion-file "$(python3 -c "import os,sys; print(os.path.abspath(sys.argv[1]))" "$2")"); fi
cd "$WS/supermimic"
uv run src/supermimic/scripts/play.py "${TASK:-SuperMimic-GenCoord-K1}" --wandb-path "$RUN_PATH" "${EXTRA[@]}"
