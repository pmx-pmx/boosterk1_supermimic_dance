"""Retargeted K1 motion -> mjlab / SuperMimic motion npz (+ Booster-format CSV).

Input (either):
  * intermediate npz from numpy_ik_preview.py / retarget_bvh_to_k1_gmr.py
    {fps, root_pos, root_quat_wxyz, dof_pos, joint_names}
  * GMR pickle {fps, root_pos, root_rot (xyzw!), dof_pos}

Steps (numpy only, mirrors mjlab/scripts/csv_to_npz.py but local, no wandb):
  1. optional trim  [--start_s, --end_s]
  2. quaternion hemisphere continuity
  3. ground correction with K1 FK: one constant z-shift so that the feet's lowest
     collision point (foot-mesh hull vertex) sits on z=0 in stance (keeps flight phases)
  4. optional zero-phase low-pass (--lowpass_hz, off by default)
  5. resample to --output_fps (50 Hz = mjlab control rate) with lerp / slerp
  6. finite-difference velocities (world-frame root twist, joint velocities)
  7. checks: soft-limit violations, joint speeds, foot penetration/float, sliding
Output npz keys (mjlab MotionLoader): fps, joint_names, joint_pos, joint_vel,
root_pos_w, root_quat_w (wxyz), root_lin_vel_w, root_ang_vel_w.

Usage:
  python -I convert_to_mjlab_npz.py --input out_k1_raw.npz --robot_xml K1_22dof_mjlab.xml \
     --output motions/dance1_subject2.npz [--csv motions/dance1_subject2.csv]
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k1_kinematics import MjcfKinematics  # noqa: E402

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# Booster's CSV joint naming (booster_assets/src/booster_assets/motions.py): the
# shoulder-pitch joints drop the "aa" prefix used in the MJCF.
BOOSTER_CSV_NAME = {"aaleft_shoulder_pitch_joint": "left_shoulder_pitch_joint",
                    "aaright_shoulder_pitch_joint": "right_shoulder_pitch_joint"}


def load_input(path: str, kin_joint_names: list[str]):
  if path.endswith((".pkl", ".pickle")):
    with open(path, "rb") as f:
      d = pickle.load(f)
    quat = np.asarray(d["root_rot"])[:, [3, 0, 1, 2]]  # GMR saves xyzw
    names = list(d.get("joint_names") or kin_joint_names)
    return float(d["fps"]), np.asarray(d["root_pos"], float), quat, np.asarray(d["dof_pos"], float), names
  d = np.load(path, allow_pickle=False)
  return float(d["fps"]), d["root_pos"], d["root_quat_wxyz"], d["dof_pos"], [str(n) for n in d["joint_names"]]


def quat_continuity(q):
  q = q / np.linalg.norm(q, axis=1, keepdims=True)
  for i in range(1, len(q)):
    if np.dot(q[i], q[i - 1]) < 0:
      q[i] = -q[i]
  return q


def foot_lowest_z(kin, root_pos, quat, dof):
  poses = kin.fk(root_pos, quat, dof)
  per_foot = np.stack([kin.box_corners_world(poses, f)[..., 2].min(1) for f in FEET], 1)  # (T,2)
  return per_foot, poses


def lowpass(x, fps, hz):
  from scipy.signal import butter, filtfilt
  b, a = butter(2, hz / (fps / 2))
  return filtfilt(b, a, x, axis=0)


def resample(fps_in, fps_out, pos, quat, dof):
  T = pos.shape[0]
  duration = (T - 1) / fps_in
  n_out = math.floor(duration * fps_out + 1e-6) + 1
  t_in = np.arange(T) / fps_in
  t_out = np.arange(n_out) / fps_out
  lerp = lambda x: np.stack([np.interp(t_out, t_in, x[:, k]) for k in range(x.shape[1])], 1)
  rots = Slerp(t_in, R.from_quat(quat, scalar_first=True))(t_out)
  return lerp(pos), quat_continuity(rots.as_quat(scalar_first=True)), lerp(dof)


def so3_derivative_world(quat, dt):
  """Central-difference world angular velocity (same as mjlab csv_to_npz)."""
  r = R.from_quat(quat, scalar_first=True)
  w = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * dt)
  return np.concatenate([w[:1], w, w[-1:]], 0)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", required=True)
  ap.add_argument("--robot_xml", required=True, help="K1 MJCF used for training (joint order + FK)")
  ap.add_argument("--output", required=True)
  ap.add_argument("--csv", default=None, help="also write Booster-format CSV (root xyz, quat xyzw, joints)")
  ap.add_argument("--output_fps", type=float, default=50.0)
  ap.add_argument("--start_s", type=float, default=0.0)
  ap.add_argument("--end_s", type=float, default=None)
  ap.add_argument("--ground_percentile", type=float, default=5.0,
                  help="percentile of per-frame lowest foot point mapped to z=0")
  ap.add_argument("--lowpass_hz", type=float, default=0.0)
  ap.add_argument("--lift", type=int, default=1, help="1: lift frames whose collision shapes penetrate the floor")
  ap.add_argument("--soft_limit_factor", type=float, default=0.9)
  args = ap.parse_args()

  kin = MjcfKinematics(args.robot_xml)
  fps, pos, quat, dof, names = load_input(args.input, kin.joint_names)
  if names != kin.joint_names:  # reorder by name (handles Booster CSV naming too)
    inv = {v: k for k, v in BOOSTER_CSV_NAME.items()}
    names = [inv.get(n, n) for n in names]
    dof = dof[:, [names.index(n) for n in kin.joint_names]]
  a = int(round(args.start_s * fps))
  b = len(pos) if args.end_s is None else int(round(args.end_s * fps))
  pos, quat, dof = pos[a:b].copy(), quat_continuity(quat[a:b].copy()), dof[a:b].copy()
  print(f"input: {len(pos)} frames @ {fps:.1f} fps ({len(pos) / fps:.1f} s)")

  # --- ground correction (constant shift) ---
  low, _ = foot_lowest_z(kin, pos, quat, dof)
  lowest = low.min(1)
  shift = -np.percentile(lowest, args.ground_percentile)
  pos[:, 2] += shift
  lowest += shift
  print(f"ground shift: {shift:+.3f} m | lowest foot point after shift: "
        f"p1 {np.percentile(lowest, 1) * 100:+.1f} cm, median {np.median(lowest) * 100:+.1f} cm, "
        f"frames < -1 cm: {(lowest < -0.01).mean():.1%}, frames > 3 cm (flight/float): {(lowest > 0.03).mean():.1%}")

  # --- per-frame lift where a collision box still goes below the floor ---
  if args.lift:
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    poses = kin.fk(pos, quat, dof)
    boxed = [b.name for b in kin.bodies if b.boxes or b.hull_pts]
    low_all = np.min([kin.box_corners_world(poses, n)[..., 2].min(1) for n in boxed], axis=0)
    need = np.clip(-low_all, 0, None)
    w = max(1, int(round(0.1 * fps)))
    lift = gaussian_filter1d(maximum_filter1d(need, size=2 * w + 1), sigma=w / 2)
    lift = np.maximum(lift, need)
    pos[:, 2] += lift
    print(f"per-frame lift: {np.mean(need > 0.002):.1%} frames needed it, max {need.max() * 100:.1f} cm "
          f"(boxes: {', '.join(boxed)})")

  if args.lowpass_hz > 0:
    pos, dof = lowpass(pos, fps, args.lowpass_hz), lowpass(dof, fps, args.lowpass_hz)
    rv = np.unwrap(R.from_quat(quat, scalar_first=True).as_rotvec(), axis=0)
    quat = quat_continuity(R.from_rotvec(lowpass(rv, fps, args.lowpass_hz)).as_quat(scalar_first=True))

  pos, quat, dof = resample(fps, args.output_fps, pos, quat, dof)
  dt = 1.0 / args.output_fps
  lin_vel = np.gradient(pos, dt, axis=0)
  dof_vel = np.gradient(dof, dt, axis=0)
  ang_vel = so3_derivative_world(quat, dt)

  # --- diagnostics ---
  lo = np.array([kin.joint_limits[n][0] for n in kin.joint_names])
  hi = np.array([kin.joint_limits[n][1] for n in kin.joint_names])
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.soft_limit_factor
  viol = ((dof < mid - half - 1e-3) | (dof > mid + half + 1e-3)).mean(0)
  print(f"output: {len(pos)} frames @ {args.output_fps:.0f} fps")
  bad = [f"{n}={v:.1%}" for n, v in zip(kin.joint_names, viol) if v > 0.005]
  print("outside soft joint limits (x%.2f): %s" % (args.soft_limit_factor, ", ".join(bad) if bad else "none"))
  vmax = np.abs(dof_vel).max(0)
  print("max |joint vel| rad/s: " + ", ".join(f"{n.replace('_joint', '')}={v:.1f}" for n, v in zip(kin.joint_names, vmax)))
  print(f"root: max |v| {np.linalg.norm(lin_vel, axis=1).max():.2f} m/s, max |w| {np.linalg.norm(ang_vel, axis=1).max():.2f} rad/s, "
        f"trunk z range {pos[:, 2].min():.3f}..{pos[:, 2].max():.3f} m")
  low_out, poses = foot_lowest_z(kin, pos, quat, dof)
  for k, f in enumerate(FEET):
    p = poses[f][0]
    stance = low_out[:, k] < 0.03
    slide = np.linalg.norm(np.gradient(p[:, :2], dt, axis=0), axis=1)[stance]
    print(f"{f}: stance {stance.mean():.0%} of frames, stance xy speed median {np.median(slide):.2f} / p95 {np.percentile(slide, 95):.2f} m/s")

  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  np.savez(
    args.output,
    fps=np.array([args.output_fps]),
    joint_names=np.array(kin.joint_names),
    joint_pos=dof.astype(np.float32),
    joint_vel=dof_vel.astype(np.float32),
    root_pos_w=pos.astype(np.float32),
    root_quat_w=quat.astype(np.float32),
    root_lin_vel_w=lin_vel.astype(np.float32),
    root_ang_vel_w=ang_vel.astype(np.float32),
  )
  print(f"saved {args.output}")

  if args.csv:
    header = ["root_pos_x", "root_pos_y", "root_pos_z", "root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]
    header += [BOOSTER_CSV_NAME.get(n, n) for n in kin.joint_names]
    rows = np.concatenate([pos, quat[:, [1, 2, 3, 0]], dof], 1)
    np.savetxt(args.csv, rows, delimiter=",", header=",".join(header), comments="", fmt="%.8f")
    print(f"saved {args.csv} (Booster CSV layout, {args.output_fps:.0f} Hz)")


if __name__ == "__main__":
  main()
