# Nailong laugh v8 training

This workspace uses the existing K1 SuperMimic environment in `/home/cx/k1_supermimic_ws/supermimic`.

Motion files:

- `motions/nailong_laugh_v8_k1_stand.npz`
- `motions/nailong_laugh_v8_k1_stand.csv`

From this directory:

```bash
bash train_nailong_laugh_v8.sh --check
GPU=1 NUM_ENVS=8192 RUN_NAME=k1_nailong_laugh_v8_01 bash train_nailong_laugh_v8.sh
```

The launcher defaults to `SuperMimic-GenCoord-K1`, uses the workspace NPZ, proprio observations and history length 10, and W&B offline. Check GPU availability before starting a new run.

Nailong launcher defaults: `NUM_ENVS=8192`, `MAX_ITERATIONS=10000` (`--runner.max-iterations 10000`). These defaults apply when starting a new run.

## v10 feet-flat + robustness run (current default)

- Motion: `motions/nailong_laugh_v10_k1_stand_feetflat.npz`, made from the unchanged
  `nailong_laugh_v10_k1_stand.npz` by `k1_supermimic/retarget/flatten_feet.py`
  (report: `motions/nailong_laugh_v10_k1_stand_feetflat.flatten_report.json`). Copy it to
  `/home/cx/k1_supermimic_ws/motions/` on the training host.
- Robot: feet collide with the original foot meshes (re-run `k1_supermimic/install.sh`).
- Training DR: command delay 2-8 steps, kp/kd x0.9-1.1, pushes, base COM x +-4 cm.
- Deploy gate: `bash k1_supermimic/training/robustness_sweep.sh <onnx> motions/nailong_laugh_v10_k1_stand_feetflat.npz`
  must print PASS (no fall at delay 0-8 steps x gain 0.9/1.0/1.1).
