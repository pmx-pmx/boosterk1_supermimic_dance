#!/usr/bin/env bash
# BVH -> collision-free K1 reference motion (mjlab npz + Booster CSV) + reports.
#
#   bash run_retarget.sh <file.bvh> <booster_assets/robots/K1> <out_dir> [gmr|numpy]
#
# gmr   : production IK (needs the GMR env: mink + mujoco)
# numpy : same objective without MuJoCo (slower, used for validation here)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BVH="$1"; K1="$2"; OUT="$3"; MODE="${4:-gmr}"
NAME="$(basename "${BVH%.*}")"
XML="$HERE/assets/k1_22dof_mjlab.xml"
CFG="$HERE/retarget/bvh_lafan1_to_k1.json"
mkdir -p "$OUT"

# 1) IK forwards and backwards in time (50 Hz, self-collision aware), run in parallel
if [[ "$MODE" == gmr ]]; then
  IK=(python "$HERE/retarget/retarget_bvh_to_k1_gmr.py" --bvh "$BVH" --k1_xml "$K1/K1_22dof.xml" --ik_config "$CFG")
else
  IK=(python3 "$HERE/retarget/numpy_ik_preview.py" --bvh "$BVH" --robot_xml "$XML" --ik_config "$CFG" --mesh_dir "$K1/meshes")
fi
"${IK[@]}" --out "$OUT/${NAME}_fwd.npz" > "$OUT/ik_fwd.log" 2>&1 &
"${IK[@]}" --out "$OUT/${NAME}_bwd.npz" --reverse > "$OUT/ik_bwd.log" 2>&1 &
wait

# 2) merge the two tracks (Viterbi, only velocity-feasible switches)
python3 "$HERE/retarget/merge_tracks.py" --tracks "$OUT/${NAME}_fwd.npz" "$OUT/${NAME}_bwd.npz" --out "$OUT/${NAME}_merged.npz"

# 3) windowed trajectory repair until no link pair penetrates (visual mesh + collision geoms)
python3 -u "$HERE/retarget/repair_collisions.py" --input "$OUT/${NAME}_merged.npz" --bvh "$BVH" --robot_xml "$XML" \
  --ik_config "$CFG" --mesh_dir "$K1/meshes" --out "$OUT/${NAME}_repaired.npz" | tee "$OUT/repair.log"

# 4) ground correction, mjlab npz + Booster CSV
python3 "$HERE/retarget/convert_to_mjlab_npz.py" --input "$OUT/${NAME}_repaired.npz" --robot_xml "$XML" \
  --output "$OUT/${NAME}_k1.npz" --csv "$OUT/${NAME}_k1.csv" | tee "$OUT/convert.log"

# 5) verification: exact mesh-level self-penetration + ground, and sim collision geoms
python3 "$HERE/tools/check_penetration.py" --motion "$OUT/${NAME}_k1.npz" --robot_xml "$XML" --mesh_dir "$K1/meshes" \
  --min_depth 0.0005 --json "$OUT/penetration.json" | tee "$OUT/penetration.log"
python3 "$HERE/tools/check_sim_collision_geoms.py" --motion "$OUT/${NAME}_k1.npz" --robot_xml "$XML" --mesh_dir "$K1/meshes" \
  --out "$OUT/sim_excludes.json" | tee "$OUT/sim_collision.log"
