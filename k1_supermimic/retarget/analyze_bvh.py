"""Analyze a LAFAN1-style BVH clip before retargeting it to Booster K1.

Usage:  python -I analyze_bvh.py <file.bvh> [--json out.json]
Reports skeleton, units, duration, root/foot statistics and a per-second
difficulty profile (helps choose segments / spot floor contacts and flights).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_utils import forward_kinematics, read_bvh  # noqa: E402


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("bvh")
  ap.add_argument("--json", default=None)
  args = ap.parse_args()

  m = read_bvh(args.bvh)
  grot, gpos = forward_kinematics(m)  # Z-up, meters
  T, J = gpos.shape[:2]
  fps = m.fps
  ix = m.index

  print(f"== {os.path.basename(args.bvh)} ==")
  print(f"joints: {J}, frames: {T}, fps: {fps:.2f}, duration: {T / fps:.1f} s")
  print("hierarchy:", " ".join(f"{n}<{m.names[p] if p >= 0 else '-'}" for n, p in zip(m.names, m.parents)))
  print("root channels:", m.channels[0])

  # --- segment lengths (rest offsets, cm) ---
  seg = {n: float(np.linalg.norm(m.offsets[k])) for k, n in enumerate(m.names)}
  print("rest bone lengths [cm]: " + ", ".join(f"{k}={v:.1f}" for k, v in seg.items() if v > 1))

  feet = [ix(n) for n in ("LeftFoot", "RightFoot", "LeftToe", "RightToe")]
  foot_z = gpos[:, feet, 2]
  ground = float(np.percentile(foot_z.min(1), 1))
  head_z = gpos[:, ix("Head"), 2]
  stand_h = float(np.percentile(head_z - foot_z.min(1), 95))
  hips = gpos[:, ix("Hips")]
  hips_h = hips[:, 2] - ground

  # torso tilt: angle between Spine2 -> Head direction and world up
  up = gpos[:, ix("Head")] - gpos[:, ix("Hips")]
  up /= np.linalg.norm(up, axis=1, keepdims=True)
  tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))

  dt = 1.0 / fps
  vel_xy = np.linalg.norm(np.gradient(hips[:, :2], dt, axis=0), axis=1)
  vel_z = np.gradient(hips[:, 2], dt, axis=0)
  fwd = gpos[:, ix("LeftUpLeg")] - gpos[:, ix("RightUpLeg")]
  yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
  yaw_rate = np.gradient(yaw, dt)
  airborne = (foot_z.min(1) - ground) > 0.05  # both feet > 5 cm above ground

  # local joint angular speed (rad/s) from consecutive global rotations
  rel = np.einsum("tjki,tjkl->tjil", grot[:-1], grot[1:])
  ang = np.arccos(np.clip((np.trace(rel, axis1=2, axis2=3) - 1) / 2, -1, 1)) * fps
  ang_max = ang.max(1)

  print("\n-- global stats --")
  print(f"ground estimate z = {ground:.3f} m, standing height ≈ {stand_h + 0.1:.2f} m (head joint + ~10 cm)")
  print(f"hips height: min {hips_h.min():.2f} / median {np.median(hips_h):.2f} / max {hips_h.max():.2f} m")
  print(f"root xy range: x {np.ptp(hips[:, 0]):.2f} m, y {np.ptp(hips[:, 1]):.2f} m; path length {vel_xy.sum() * dt:.1f} m")
  print(f"root speed xy: median {np.median(vel_xy):.2f}, p99 {np.percentile(vel_xy, 99):.2f}, max {vel_xy.max():.2f} m/s")
  print(f"root vz: min {vel_z.min():.2f}, max {vel_z.max():.2f} m/s")
  print(f"yaw rate: p99 |{np.percentile(np.abs(yaw_rate), 99):.2f}|, max |{np.abs(yaw_rate).max():.2f}| rad/s; total turn {np.degrees(yaw[-1] - yaw[0]):.0f} deg")
  print(f"torso tilt: median {np.median(tilt):.0f} deg, p99 {np.percentile(tilt, 99):.0f}, max {tilt.max():.0f} deg")
  print(f"airborne frames (both feet >5 cm): {airborne.sum()} ({airborne.mean() * 100:.1f}%), longest run {longest_run(airborne) / fps:.2f} s")
  print(f"max bone angular speed: p99 {np.percentile(ang_max, 99):.1f}, max {ang_max.max():.1f} rad/s")

  # --- per-second profile ---
  print("\n-- per-second profile (t[s] | hips_h min | tilt max | v_xy max | |yaw_rate| max | air% | flags) --")
  prof = []
  for s in range(int(np.ceil(T / fps))):
    a, b = int(s * fps), min(int((s + 1) * fps), T)
    if b - a < 2:
      continue
    row = dict(
      t=s,
      hips_min=float(hips_h[a:b].min()),
      tilt_max=float(tilt[a:b].max()),
      vxy_max=float(vel_xy[a:b].max()),
      yaw_max=float(np.abs(yaw_rate[a:b]).max()),
      air=float(airborne[a:b].mean()),
    )
    flags = []
    if row["hips_min"] < 0.55 * np.median(hips_h):
      flags.append("LOW/FLOOR")
    if row["tilt_max"] > 60:
      flags.append("TILT")
    if row["air"] > 0.2:
      flags.append("FLIGHT")
    if row["yaw_max"] > 6:
      flags.append("SPIN")
    if row["vxy_max"] > 2.5:
      flags.append("FAST")
    row["flags"] = flags
    prof.append(row)
    print(f"{s:4d} | {row['hips_min']:.2f} | {row['tilt_max']:5.0f} | {row['vxy_max']:.2f} | {row['yaw_max']:5.2f} | {row['air'] * 100:4.0f} | {' '.join(flags)}")

  if args.json:
    with open(args.json, "w") as f:
      json.dump(dict(fps=fps, frames=T, ground=ground, stand_height=stand_h, profile=prof), f, indent=1)


def longest_run(mask: np.ndarray) -> int:
  best = cur = 0
  for v in mask:
    cur = cur + 1 if v else 0
    best = max(best, cur)
  return best


if __name__ == "__main__":
  main()
