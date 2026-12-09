# Nailong laugh v8 data configuration

Data and launch entry only; no training was started and the existing training environment was not modified.

- Training NPZ: `/home/cx/k1_supermimic/motions/nailong_laugh_v8_k1_stand.npz`
- Booster CSV: `/home/cx/k1_supermimic/motions/nailong_laugh_v8_k1_stand.csv`
- Original archive: `data/nailong_laugh_v8_data.zip`
- Original extracted files: `data/nailong_laugh_v8/` (the included Python authoring file was not executed)
- Validation report: `data/nailong_laugh_v8/validation.json`
- Defaults: `training/nailong_laugh_v8.env`

Validated: archive SHA-256, all motion fields and finite values, 923 frames at 50 Hz (18.46 seconds), 22 joint names/order identical to the existing K1 reference, unit quaternions in NPZ wxyz order, CSV matches NPZ (CSV quaternions are xyzw). The supplied motion was preserved without retargeting or resampling. No physics, collision or policy quality validation was performed.

## Commands

```bash
cd /home/cx/k1_supermimic
# Print command only, without importing simulator or starting training:
bash training/train_nailong_laugh_v8.sh --dry-run
# Validate data and try task imports; never starts training:
bash training/train_nailong_laugh_v8.sh --check
# Only after the training environment is ready, manually start:
GPU=0 NUM_ENVS=8192 bash training/train_nailong_laugh_v8.sh
```

The launcher uses the existing Python runtime at `/home/cx/k1_supermimic_ws/supermimic/.venv/bin/python`, sets the motion path explicitly, uses proprio observations plus history length 10, and defaults to W&B offline. Variables may be overridden, for example `SUPERMIMIC_DIR=/path/to/supermimic` or `GPU=3 NUM_ENVS=2048`.

## Correct existing K1 training workspace

The launcher points to `/home/cx/k1_supermimic_ws/supermimic`, in the existing workspace symlinked to `/mnt/data/cx_supermimic_k1`. This workspace has K1 installed and an active `SuperMimic-GenCoord-K1` run with `dance1_subject2_k1_stand.npz`, 4096 environments, proprio observations and history length 10. Its checkpoints and ONNX exports were found. The existing dance process was not modified or stopped; no new training was started.

Earlier diagnostics about missing K1 tasks and a MuJoCo loader error applied to a different workspace, `/home/cx/supermimic_ws`; they do not describe this K1 workspace. No new motion simulation or policy-quality evaluation has been performed. Check current GPU usage before manually starting any additional training.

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

### Stance-keeping update (after run 20261209T004640Z)

That run stopped the forward steps (sim2sim 15/15 PASS, max trunk drift 0.14 m), but
the stance narrowed from 0.193 m to 0.082 m during 0-17 s (reference: constant 0.192 m)
and the left foot ended up 1-3 cm ahead of the right. Loaded feet slid at ~0.5 cm/s,
a speed the Gaussian `feet_lin_vel` kernel does not penalize. New reward terms, used by
both the env and the imagined WM reward:

| term | form | setting |
|---|---|---|
| `feet_pos` | feet position relative to the root, Gaussian kernel | weight 1.0, std 0.05 m |
| `feet_spacing` | left-minus-right foot xy vector vs reference, Gaussian | weight 1.0, std 0.03 m |
| `feet_slip` | smoothed norm of the feet xy velocity error (constant gradient) | weight -2.0 |
| `motion_global_root_pos` | std 0.15 -> 0.10 m | |

The sim2sim gate now also fails on `FOOT DRIFT` (any foot more than 0.05 m from the
reference foot) and on `SPACING` (foot-vector error more than 0.03 m). The width is
printed for each case. Default run name: `k1_nailong_laugh_v10_feetflat_stance`.

### Balanced reference + consistent training setup (after the 6-run review)

Root cause of forward creep, feet moving inward and the degenerate stance run: at the
bow peaks of the feet-flat reference the whole-body COM is beyond the toes (COM up to
108 % of foot length, dynamic ZMP up to 162 %, 185 frames ZMP beyond the toe). A full
bow and fixed feet cannot both happen. The policies chose to step forward
(feetflat_robust), slide the feet (antistep) or bow only 29 deg (stance).

1. `k1_supermimic/retarget/balance_reference.py` builds
   `motions/nailong_laugh_v10_k1_stand_feetflat_balanced.npz` from the feet-flat file
   (the original motion is untouched). It uses the hip strategy: the pelvis moves
   back by up to 11 cm in bows, while trunk orientation, head, arms and both planted
   feet stay unchanged (leg IK residual 0.01 mm).

   | | feet-flat | balanced |
   |---|---|---|
   | COM along the foot, max | 1.08 | 0.60 |
   | ZMP along the foot (0 = heel, 1 = toe) | -0.20 to 1.62 | 0.10 to 0.85 |
   | ZMP frames beyond the toe | 185 | 0 |
   | Required friction, max | 0.32 | 0.18 |
   | Ankle pitch torque, p99 | 13.9 Nm | 9.2 Nm |

   Report: `motions/nailong_laugh_v10_k1_stand_feetflat_balanced.balance_report.json`.
2. Episode start state for K1 training was mjlab's default for dynamic motions:
   pose +-5 cm / +-0.1 rad, velocity +-0.5 m/s, starting anywhere in the clip. That
   start state can only be recovered by stepping, which trains stepping. Now pose
   +-1 cm / +-0.03 rad, velocity +-0.1 m/s.
3. Pushes: linear +-0.3 -> +-0.15 m/s.
4. Rewards: `feet_pos` and `feet_slip` off, `feet_spacing` 0.5 / std 0.05 m (light
   guard), global root std back to 0.15 m. `feet_lin_vel` (1.0 / 0.1) is unchanged.
5. The run `2026-12-09_10-43-10_v10-feetflat-stance-failed` stopped on a full disk
   (ENOSPC), not on a code error. Free space on /mnt/data before training.

Defaults: `MOTION_FILE=.../nailong_laugh_v10_k1_stand_feetflat_balanced.npz`,
`RUN_NAME=k1_nailong_laugh_v10_balanced`. Copy the npz to
`/home/cx/k1_supermimic_ws/motions/`.

### Roll lean / left-right symmetry (sym_balanced)

The retargeted legs were not mirror images, while the arms are exact mirrors (error
< 0.01 rad). In the source, left hip yaw goes up to 0.49 rad and left hip roll to
0.30 rad, with the right side near 0. After feet-flat, the trunk still leaned
1.1-1.7 deg in roll and the pelvis sat 6-8 mm off the feet midline for the whole dance.
The orientation kernels (std 0.4 rad) cost only ~2 % for a 3 deg lean, so the policy
copied the lean and never corrected it.

- `retarget/symmetrize_reference.py` (run on the feet-flat file, before
  `balance_reference.py`). Up to the final step it sets trunk roll to 0, centres the
  pelvis on the feet midline, places the feet symmetrically and re-solves the legs
  from mirror-averaged joints, with mirrored IK bounds. Leg mirror error goes from
  up to 0.135 rad to 0, trunk roll from 1.7 deg to 0, foot IK residual 0.2 mm.
  It blends back to the input over 0.3 s before the final step.
- Result: `motions/nailong_laugh_v10_k1_stand_feetflat_sym_balanced.npz`. ZMP stays at
  10-85 % of the foot. This is the new default motion; run name
  `k1_nailong_laugh_v10_sym_balanced`.
- New reward `root_roll` (WM + env): weight 0.5, std 0.05. It compares the lateral
  gravity component in the trunk frame with the reference (std 0.05 is about 3 deg).
- Lateral trunk COM randomization: +-5 cm -> +-2 cm. The proprio policy cannot see
  it, and at +-5 cm it learns a per-episode side lean.
- sim2sim now prints the mean trunk roll against the reference, the max roll error and
  the leg mirror error for the stance phase. These are also columns in the CSV.

Rebuild the motion:
`python symmetrize_reference.py --input motions/nailong_laugh_v10_k1_stand_feetflat.npz --robot_xml <xml> --output /tmp/sym.npz`
then
`python balance_reference.py --input /tmp/sym.npz --robot_xml <xml> --output motions/nailong_laugh_v10_k1_stand_feetflat_sym_balanced.npz --passes 12`.
