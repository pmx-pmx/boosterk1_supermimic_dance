#!/usr/bin/env bash
# One-time setup of a SuperMimic workspace for Booster K1.
#
#   bash k1_supermimic/training/setup_workspace.sh [WS_DIR]
#
# Result:
#   WS/supermimic        HybridRobotics/supermimic   (training code, uv project)
#   WS/mjlab_research    HybridRobotics/mjlab_research (simulator / tasks, editable dep)
#   WS/booster_assets    BoosterRobotics/booster_assets (official K1 model + meshes)
#   WS/k1_supermimic     this package (K1 asset, tasks, motions, tools)
#   WS/motions/          reference motions used for training
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${1:-$(dirname "$HERE")}"
cd "$WS"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[[ -d supermimic ]]     || git clone https://github.com/HybridRobotics/supermimic.git
[[ -d mjlab_research ]] || git clone https://github.com/HybridRobotics/mjlab_research.git
[[ -d booster_assets ]] || git clone https://github.com/BoosterRobotics/booster_assets.git
[[ -d k1_supermimic ]]  || ln -s "$HERE" k1_supermimic

# K1 asset + mjlab tracking task + SuperMimic K1 tasks
bash k1_supermimic/install.sh "$WS"

# python env (Python 3.13, torch, mujoco-warp ... as pinned by supermimic/uv.lock)
(cd supermimic && uv sync)

# reference motions
mkdir -p motions
cp -n k1_supermimic/motions/*.npz motions/ 2>/dev/null || true

echo
echo "Workspace ready: $WS"
echo "Next:  cd $WS/supermimic && uv run python ../k1_supermimic/training/check_k1_env.py --motion ../motions/dance1_subject2_k1_stand.npz"
