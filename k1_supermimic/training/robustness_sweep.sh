#!/usr/bin/env bash
# Sim2sim robustness sweep of an exported policy: command delay x PD gain error.
#   bash robustness_sweep.sh <policy.onnx> <motion.npz> [extra sim2sim_mujoco.py args, e.g. --xml ... --friction 0.5]
# Deploy gate: NO FALL in every case, command delay 0-8 physics steps (0-40 ms) x
# kp/kd scale 0.9 / 1.0 / 1.1. A fall is trunk z < 0.25 m or a trunk tilt error
# against the reference beyond the training termination; trunk xy drift > 0.2 m from
# the reference (stepping / sliding away) also fails (see sim2sim_mujoco.py).
# Feet (fixed-feet dance): during the stance phase (until the reference first moves a
# foot) every foot within 3 cm of the reference foot and the left-right foot vector
# within 2 cm; afterwards (nailong's final step) foot error <= 10 cm.
# CSV_DIR=<dir>: also write one per-frame CSV per case (d<delay>_g<gain>.csv).
# Exit code 0 = PASS (deploy allowed), 1 = FAIL (do not deploy).
# kp/kd come from the ONNX metadata and must equal the robot's deploy config.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX="${1:?onnx}"; MOTION="${2:?motion npz}"; shift 2
PY="${PYTHON_BIN:-python}"
fails=0
[[ -n "${CSV_DIR:-}" ]] && mkdir -p "$CSV_DIR"
for d in 0 2 4 6 8; do
  for g in 0.9 1.0 1.1; do
    csv=()
    [[ -n "${CSV_DIR:-}" ]] && csv=(--csv "$CSV_DIR/d${d}_g${g}.csv")
    out="$("$PY" "$HERE/sim2sim_mujoco.py" --onnx "$ONNX" --motion "$MOTION" --delay_steps "$d" --gain_scale "$g" "${csv[@]}" "$@")"
    status=$?
    line="$(grep '^ran ' <<<"$out" | tail -1)"
    printf "delay=%d steps (%2d ms)  gain=%.1f : %s\n" "$d" "$((d * 5))" "$g" "$line"
    if [[ $status -ne 0 || "$line" != *"no fall"* ]]; then
      fails=$((fails + 1))
    fi
  done
done
if [[ $fails -eq 0 ]]; then
  echo "PASS: no fall, no trunk drift, feet fixed in the stance phase, final step within tolerance in all 15 cases (delay 0-8 steps x gain 0.9/1.0/1.1)"
  exit 0
fi
echo "FAIL: $fails / 15 cases fell, drifted or errored -> do not deploy"
exit 1
