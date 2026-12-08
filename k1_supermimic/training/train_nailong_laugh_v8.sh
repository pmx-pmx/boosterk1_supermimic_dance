#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/nailong_laugh_v8.env"
MODE=train
case "${1:-}" in
  --dry-run) MODE=dry_run; shift ;;
  --check) MODE=check; shift ;;
  -h|--help)
    echo 'Usage: bash training/train_nailong_laugh_v8.sh [--dry-run|--check] [extra train.py args...]'
    echo 'Override MOTION_DIR, MOTION_FILE, GPU, NUM_ENVS, MAX_ITERATIONS, RUN_NAME, SUPERMIMIC_DIR, PYTHON_BIN, WANDB_MODE via environment.'
    exit 0 ;;
esac
[[ -f "$MOTION_FILE" ]] || { echo "Missing motion: $MOTION_FILE" >&2; exit 1; }
[[ -f "$SUPERMIMIC_DIR/src/supermimic/scripts/train.py" ]] || { echo "Missing SuperMimic: $SUPERMIMIC_DIR" >&2; exit 1; }
CMD=("$PYTHON_BIN" "$SUPERMIMIC_DIR/src/supermimic/scripts/train.py" "$TASK"
  --motion-file "$MOTION_FILE" --num-envs "$NUM_ENVS" --runner.run-name "$RUN_NAME"
  --runner.actor-obs proprio --runner.history-length 10 --runner.save-interval "$SAVE_INTERVAL" --runner.max-iterations "$MAX_ITERATIONS" "$@")
if [[ "$MODE" == dry_run ]]; then
  printf 'cd %q\n' "$SUPERMIMIC_DIR"
  printf 'CUDA_VISIBLE_DEVICES=%q WANDB_MODE=%q ' "$GPU" "$WANDB_MODE"
  printf '%q ' "${CMD[@]}"; printf '\n'
  echo 'Dry run only. K1 model/task registration and a working MuJoCo runtime are required.'
  exit 0
fi
[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python runtime: $PYTHON_BIN" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU" WANDB_MODE
cd "$SUPERMIMIC_DIR"
# Imports and task lookup only: no simulation, GPU rollout or training starts here.
"$PYTHON_BIN" - "$MOTION_FILE" "$TASK" "$HERE/README_nailong_laugh_v8.md" <<'PYCHECK'
import sys
import numpy as np
p, task, readme = sys.argv[1:]
with np.load(p, allow_pickle=False) as d:
    n = len(d['joint_pos'])
    assert d['joint_pos'].shape == (n,22)
    for key in ('joint_pos','joint_vel','root_pos_w','root_quat_w','root_lin_vel_w','root_ang_vel_w'):
        assert len(d[key]) == n and np.isfinite(d[key]).all(), key
    assert float(d['fps'].item()) == 50
    print(f'Motion file OK: {n} frames, 22 joints, 50 Hz', flush=True)
try:
    import mjlab.tasks, supermimic.tasks
    from mjlab.tasks.registry import list_tasks
    if task not in list_tasks():
        raise RuntimeError(f'{task} is not registered; install K1 model and tasks in this workspace first')
except Exception as exc:
    print(f'Training environment is not ready: {type(exc).__name__}: {exc}',file=sys.stderr)
    print(f'See {readme}',file=sys.stderr)
    sys.exit(2)
print(f'Task import OK: {task}. Simulation and training have not been tested.')
PYCHECK
[[ "$MODE" != check ]] || exit 0
exec "${CMD[@]}"
