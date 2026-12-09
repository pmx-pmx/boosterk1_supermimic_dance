#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN=(bash "$HERE/k1_supermimic/training/train_nailong_laugh_v8.sh" "$@")
case "${1:-}" in
  --dry-run|-h|--help) exec "${TRAIN[@]}" ;;
esac

CACHE_ROOT="$HERE/cache/training"
export TMPDIR="${K1_TRAIN_TMPDIR:-$CACHE_ROOT/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT/xdg}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CACHE_ROOT/cuda}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$CACHE_ROOT/wandb-data}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$CACHE_ROOT/wandb-cache}"
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" \
  "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"

if [[ "${1:-}" == --check ]]; then
  exec "${TRAIN[@]}"
fi

RECORD_ARGS=(--profile "${RECORD_PROFILE:-$HERE/tools/video_profiles/nailong.json}"
  --gpu "${RECORD_GPU:-${GPU:-0}}")
if [[ "${RECORD_VIDEO:-1}" == 0 ]]; then
  RECORD_ARGS+=(--no-video)
fi
exec python3 "$HERE/tools/record_training_video.py" after "${RECORD_ARGS[@]}" -- "${TRAIN[@]}"
