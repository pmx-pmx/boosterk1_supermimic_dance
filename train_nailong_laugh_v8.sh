#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN=(bash "$HERE/k1_supermimic/training/train_nailong_laugh_v8.sh" "$@")
case "${1:-}" in
  --dry-run|--check|-h|--help) exec "${TRAIN[@]}" ;;
esac

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HERE/cache/training/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HERE/cache/training/triton}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$HERE/cache/training/wandb-data}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$HERE/cache/training/wandb-cache}"
mkdir -p -- "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"

if [[ "${RECORD_VIDEO:-0}" == 1 ]]; then
  exec python3 "$HERE/tools/record_training_video.py" after \
    --profile "${RECORD_PROFILE:-$HERE/tools/video_profiles/nailong.json}" \
    --gpu "${RECORD_GPU:-${GPU:-0}}" -- "${TRAIN[@]}"
fi
exec "${TRAIN[@]}"
