#!/usr/bin/env bash
# Install the Booster K1 pieces into a SuperMimic workspace (idempotent).
#
#   supermimic_ws/
#   ├── supermimic/          git clone https://github.com/HybridRobotics/supermimic
#   ├── mjlab_research/      git clone https://github.com/HybridRobotics/mjlab_research
#   ├── booster_assets/      git clone https://github.com/BoosterRobotics/booster_assets
#   └── k1_supermimic/       this folder
#
# usage: bash k1_supermimic/install.sh [WS_DIR]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${1:-$(dirname "$HERE")}"
MJLAB="$WS/mjlab_research/src/mjlab"
SM="$WS/supermimic/src/supermimic"
BOOSTER_K1="$WS/booster_assets/robots/K1"

for d in "$MJLAB" "$SM" "$BOOSTER_K1"; do
  [[ -d "$d" ]] || { echo "missing $d"; exit 1; }
done

# 1) K1 asset for mjlab: MJCF generated from the official model + meshes
ROBOT_DIR="$MJLAB/asset_zoo/robots/booster_k1"
mkdir -p "$ROBOT_DIR/xmls"
cp "$HERE/mjlab_k1/asset_zoo/robots/booster_k1/"*.py "$ROBOT_DIR/"
python3 "$HERE/assets/make_k1_mjlab_xml.py" "$BOOSTER_K1/K1_22dof.xml" "$ROBOT_DIR/xmls/k1_22dof_mjlab.xml"
rm -rf "$ROBOT_DIR/xmls/meshes" && cp -r "$BOOSTER_K1/meshes" "$ROBOT_DIR/xmls/meshes"

# 2) mjlab tracking task for K1 (auto-discovered by mjlab.tasks)
mkdir -p "$MJLAB/tasks/tracking/config/k1"
cp "$HERE/mjlab_k1/tasks/tracking/config/k1/"*.py "$MJLAB/tasks/tracking/config/k1/"

# 3) SuperMimic K1 tasks
cp "$HERE/supermimic_k1/k1_env_cfgs.py" "$SM/tasks/k1_env_cfgs.py"
if ! grep -q "SuperMimic-GenCoord-K1" "$SM/tasks/__init__.py"; then
  cat "$HERE/supermimic_k1/register_k1.py" >> "$SM/tasks/__init__.py"
fi

echo "installed. check with:"
echo "  cd $WS/supermimic && uv run python -c 'import mjlab.tasks, supermimic.tasks; from mjlab.tasks.registry import list_tasks; print([t for t in list_tasks() if \"K1\" in t])'"
