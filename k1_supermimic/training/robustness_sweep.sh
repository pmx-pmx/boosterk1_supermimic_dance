#!/usr/bin/env bash
# Sim2sim robustness sweep of an exported policy: command delay x PD gain error.
#   bash robustness_sweep.sh <policy.onnx> <motion.npz>
# Pass criterion (suggested): no fall and mean joint err < 0.15 rad for delay <= 6 steps (30 ms)
# and gain scale 0.9..1.1. If it fails, enable SM_ACTUATOR_DELAY / SM_PD_GAIN_DR in
# supermimic_k1/k1_env_cfgs.py (re-run install.sh) and retrain.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX="${1:?onnx}"; MOTION="${2:?motion npz}"
for d in 0 2 4 6 8; do
  for g in 0.9 1.0 1.1; do
    printf "delay=%d steps  gain=%.1f : " "$d" "$g"
    python "$HERE/sim2sim_mujoco.py" --onnx "$ONNX" --motion "$MOTION" --delay_steps "$d" --gain_scale "$g" | tail -1
  done
done
