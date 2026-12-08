#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/k1_supermimic/training/train_nailong_laugh_v8.sh" "$@"
