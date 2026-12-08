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
