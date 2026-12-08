"""Derive / verify GMR rotation offsets and scale factors for LAFAN1 BVH -> Booster K1.

GMR target for a robot link = R_human_bone * R_offset (see GMR offset_human_data).
K1 (official booster_assets K1_22dof.xml) link frames are all aligned with the
trunk at the zero pose: x forward, y left, z up; arms extend along +-y (T-pose),
legs along -z. For every frame we build the K1 link frame implied by the human
joint positions, solve the best constant offset (chordal mean), snap it to the
nearest of the 24 axis-aligned rotations and report the residual.

Usage: python -I check_ik_offsets.py <file.bvh> <K1_22dof.xml> [--write-config out.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_utils import forward_kinematics, read_bvh  # noqa: E402
from k1_kinematics import MjcfKinematics  # noqa: E402

# robot link <- human bone, (frame builder), T1 reference offset (wxyz) if analogous
MAPPING = {
  "trunk": ("Hips", "torso", [0.5, 0.5, 0.5, 0.5]),
  "left_hip_yaw_link": ("LeftUpLeg", "thigh_L", [-0.5, 0.5, 0.5, -0.5]),
  "left_knee_pitch_link": ("LeftLeg", "shank_L", [-0.5, 0.5, 0.5, -0.5]),
  "left_ankle_roll_link": ("LeftFootMod", "foot_L", [-0.70710678, 0.70710678, 0.0, 0.0]),
  "right_hip_yaw_link": ("RightUpLeg", "thigh_R", [-0.5, 0.5, 0.5, -0.5]),
  "right_knee_pitch_link": ("RightLeg", "shank_R", [-0.5, 0.5, 0.5, -0.5]),
  "right_ankle_roll_link": ("RightFootMod", "foot_R", [-0.70710678, 0.70710678, 0.0, 0.0]),
  "left_elbow_pitch_link": ("LeftArm", "uarm_L", [0.70710678, 0.0, 0.0, -0.70710678]),
  "left_elbow_yaw_link": ("LeftForeArm", "farm_L", [0.70710678, 0.0, 0.0, -0.70710678]),
  "right_elbow_pitch_link": ("RightArm", "uarm_R", [0.0, -0.70710678, 0.70710678, 0.0]),
  "right_elbow_yaw_link": ("RightForeArm", "farm_R", [0.0, -0.70710678, 0.70710678, 0.0]),
  "aahead_pitch_link": ("Head", "head", None),
}


def nrm(v):
  return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_from_xz(x, z):
  z = nrm(z)
  x = nrm(x - np.sum(x * z, -1, keepdims=True) * z)
  return np.stack([x, np.cross(z, x), z], axis=-1)


def frame_from_yx(y, x):
  y = nrm(y)
  x = nrm(x - np.sum(x * y, -1, keepdims=True) * y)
  return np.stack([x, y, np.cross(x, y)], axis=-1)


def cube_rotations():
  mats = []
  for perm in itertools.permutations(range(3)):
    for signs in itertools.product((-1, 1), repeat=3):
      m = np.zeros((3, 3))
      for r, (c, s) in enumerate(zip(perm, signs)):
        m[r, c] = s
      if np.isclose(np.linalg.det(m), 1):
        mats.append(m)
  return mats


def angle(a, b):
  return np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(a, -1, -2) @ b, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("bvh")
  ap.add_argument("k1_xml")
  ap.add_argument("--write-config", default=None)
  args = ap.parse_args()

  m = read_bvh(args.bvh)
  grot, gpos = forward_kinematics(m)
  P = {n: gpos[:, i] for i, n in enumerate(m.names)}
  Rh = {n: grot[:, i] for i, n in enumerate(m.names)}
  Rh["LeftFootMod"], Rh["RightFootMod"] = Rh["LeftToe"], Rh["RightToe"]
  world_up = np.broadcast_to([0.0, 0.0, 1.0], P["Hips"].shape)

  up_t = P["Spine2"] - P["Hips"]
  left_t = P["LeftUpLeg"] - P["RightUpLeg"]
  fwd_t = np.cross(left_t, up_t)
  ground = np.percentile(np.minimum(P["LeftToe"][:, 2], P["RightToe"][:, 2]), 1)

  def foot_mask(side):
    z = P[f"{side}Toe"][:, 2] - ground
    v = np.linalg.norm(np.gradient(P[f"{side}Toe"], axis=0), axis=1) * m.fps
    return (z < 0.04) & (v < 0.15)

  def elbow_mask(side):
    u = nrm(P[f"{side}ForeArm"] - P[f"{side}Arm"])
    f = nrm(P[f"{side}Hand"] - P[f"{side}ForeArm"])
    return np.degrees(np.arccos(np.clip(np.sum(u * f, -1), -1, 1))) > 35

  def builder(kind):
    side = "Left" if kind.endswith("L") else "Right"
    s = 1.0 if side == "Left" else -1.0
    if kind == "torso":
      return frame_from_xz(fwd_t, up_t), np.ones(len(fwd_t), bool)
    if kind == "head":
      return frame_from_xz(fwd_t, P["Head"] - P["Neck"]), np.ones(len(fwd_t), bool)
    if kind.startswith("thigh"):
      return frame_from_xz(fwd_t, P[f"{side}UpLeg"] - P[f"{side}Leg"]), np.ones(len(fwd_t), bool)
    if kind.startswith("shank"):
      toe_fwd = P[f"{side}Toe"] - P[f"{side}Foot"]
      return frame_from_xz(toe_fwd, P[f"{side}Leg"] - P[f"{side}Foot"]), np.ones(len(fwd_t), bool)
    if kind.startswith("foot"):
      fwd = P[f"{side}Toe"] - P[f"{side}Foot"]
      fwd[:, 2] = 0
      return frame_from_xz(fwd, world_up), foot_mask(side)
    upper = s * (P[f"{side}ForeArm"] - P[f"{side}Arm"])   # link +y
    fore = s * (P[f"{side}Hand"] - P[f"{side}ForeArm"])
    fdir = s * fore  # actual forearm direction in world
    if kind.startswith("uarm"):
      # x: component of forearm direction normal to the upper arm (elbow flexes toward +x)
      return frame_from_yx(upper, fdir), elbow_mask(side)
    if kind.startswith("farm"):
      # forearm link keeps the elbow axis z of the upper arm frame
      ua = frame_from_yx(upper, fdir)
      z = ua[..., 2]
      y = nrm(fore)
      x = np.cross(y, z)
      return np.stack([nrm(x), y, np.cross(nrm(x), y)], -1), elbow_mask(side)
    raise ValueError(kind)

  cubes = cube_rotations()
  results = {}
  print(f"{'robot link':24s} {'human bone':13s} {'frames':>6s}  best offset (wxyz)            residual mean/p90 [deg]   T1-offset residual mean [deg]")
  for link, (bone, kind, t1) in MAPPING.items():
    D, mask = builder(kind)
    Roff = np.swapaxes(Rh[bone], -1, -2) @ D                  # per-frame offsets
    Mavg = Roff[mask].sum(0)
    U, _, Vt = np.linalg.svd(Mavg)
    Rmean = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    # the head frame has no axis-aligned human counterpart (neck leans forward):
    # keep the exact mean there instead of snapping to a 90-degree rotation
    snap = Rmean if kind == "head" else min(cubes, key=lambda c: angle(c, Rmean))
    res = angle(Rh[bone][mask] @ snap, D[mask])
    q = R.from_matrix(snap).as_quat(scalar_first=True)
    q = np.where(np.abs(q) < 1e-9, 0.0, q)
    t1_txt = "-"
    if t1 is not None:
      t1m = R.from_quat(t1, scalar_first=True).as_matrix()
      t1_txt = f"{angle(Rh[bone][mask] @ t1m, D[mask]).mean():6.1f}"
    results[link] = dict(bone=bone, quat=[round(float(v), 8) for v in q], res_mean=float(res.mean()), snap_err=float(angle(snap, Rmean)))
    print(f"{link:24s} {bone:13s} {mask.sum():6d}  {np.round(q, 4)!s:30s} {res.mean():6.1f} / {np.percentile(res, 90):6.1f} (snap {angle(snap, Rmean):4.1f})   {t1_txt}")

  # ---------------- scale factors ----------------
  k1 = MjcfKinematics(args.k1_xml)
  T0 = 1
  poses = k1.fk(np.zeros((T0, 3)), np.tile([1.0, 0, 0, 0], (T0, 1)), np.zeros((T0, len(k1.joint_names))))
  zp = {n: p[0] for n, (p, _) in poses.items()}
  sole = k1.box_corners_world(poses, "left_ankle_roll_link")[0][:, 2].min()
  hipc = 0.5 * (zp["left_hip_pitch_link"] + zp["left_hip_roll_link"])
  k1_leg = np.linalg.norm(hipc - zp["left_ankle_roll_link"])
  k1_uarm = np.linalg.norm(zp["left_shoulder_roll_link"] - zp["left_elbow_yaw_link"])
  k1_trunk_h = -sole
  k1_hip_h = hipc[2] - sole
  k1_shoulder_above_hip = zp["left_shoulder_roll_link"][2] - hipc[2]

  def blen(a, b):
    return float(np.median(np.linalg.norm(P[a] - P[b], axis=1)))

  h_leg = blen("LeftUpLeg", "LeftLeg") + blen("LeftLeg", "LeftFoot")
  h_uarm = blen("LeftArm", "LeftForeArm")
  hips_to_hipjoint = float(np.median(np.sum((0.5 * (P["LeftUpLeg"] + P["RightUpLeg"]) - P["Hips"]) * nrm(up_t), -1)))
  h_shoulder_above_hip = float(np.median(np.sum((P["LeftArm"] - 0.5 * (P["LeftUpLeg"] + P["RightUpLeg"])) * nrm(up_t), -1)))
  print("\n-- geometry (K1 zero pose vs human) --")
  print(f"K1: trunk origin height {k1_trunk_h:.3f} m, hip center height {k1_hip_h:.3f}, leg (hip c.->ankle) {k1_leg:.3f}, upper arm {k1_uarm:.3f}, shoulder above hip {k1_shoulder_above_hip:.3f}")
  print(f"human: leg {h_leg:.3f}, upper arm {h_uarm:.3f}, shoulder above hip {h_shoulder_above_hip:.3f}, Hips joint -> hip-joint midpoint along torso up {hips_to_hipjoint:+.3f}")
  s_leg, s_arm, s_torso = k1_leg / h_leg, k1_uarm / h_uarm, k1_shoulder_above_hip / h_shoulder_above_hip
  trunk_off = (k1_trunk_h - k1_hip_h) - hips_to_hipjoint * s_leg
  print(f"ratios: leg {s_leg:.3f}, upper arm {s_arm:.3f}, torso {s_torso:.3f}; trunk z-offset above scaled Hips ≈ {trunk_off:.3f} m")
  # K1 hips are much wider than a scaled human's: shift leg targets outward so the
  # robot keeps its own stance width (prevents foot/knee collisions), and drop the
  # hip target to the K1 hip-yaw origin.
  h_half = float(np.median(np.linalg.norm(P["LeftUpLeg"] - P["RightUpLeg"], axis=1))) / 2
  leg_lat = abs(zp["left_hip_yaw_link"][1]) - s_leg * h_half
  hip_dz = zp["left_hip_yaw_link"][2] + trunk_off
  print(f"hip half-width: K1 {abs(zp['left_hip_yaw_link'][1]):.3f} vs scaled human {s_leg * h_half:.3f} -> leg lateral offset {leg_lat:.3f} m; hip target dz {hip_dz:.3f} m")
  print("K1 joint order:", k1.joint_names)

  if args.write_config:
    write_config(args.write_config, results, s_leg, s_arm, trunk_off, leg_lat, hip_dz)


def write_config(path, results, s_leg, s_arm, trunk_off, leg_lat, hip_dz):
  sl, sa = round(s_leg, 2), round(s_arm, 2)
  scale = {b: sl for b in ("Hips", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFootMod", "RightFootMod", "Head")}
  scale.update({b: sa for b in ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm")})
  # weights follow GMR's T1/G1 LAFAN1 configs: table1 = orientation-first with feet
  # pinned, table2 = positions refined. Arms are orientation-only: K1's shoulders
  # are ~10 cm wider than a 0.5-scaled human's, so arm position targets pull the
  # arms inward (validated with numpy_ik_preview.py: forearm direction error p95
  # 22 -> 14 deg left, 12.5 -> 8 deg right).
  w1 = {"trunk": (0, 10), "foot": (100, 50), "leg": (0, 10), "uarm": (0, 10), "farm": (0, 10), "head": (0, 5)}
  w2 = {"trunk": (10, 10), "foot": (100, 50), "leg": (10, 5), "uarm": (0, 10), "farm": (0, 10), "head": (0, 2)}

  def group(link):
    if link == "trunk":
      return "trunk"
    if "ankle" in link:
      return "foot"
    if "hip" in link or "knee" in link:
      return "leg"
    if "elbow_pitch" in link:
      return "uarm"
    if "elbow_yaw" in link:
      return "farm"
    return "head"

  def table(w):
    t = {}
    for link, r in results.items():
      pw, rw = w[group(link)]
      sgn = 1.0 if link.startswith("left") else -1.0
      if link == "trunk":
        off = [0.0, 0.0, round(trunk_off, 3)]
      elif "hip_yaw" in link:
        off = [0.0, round(sgn * leg_lat, 3), round(hip_dz, 3)]
      elif "knee" in link or "ankle" in link:
        off = [0.0, round(sgn * leg_lat, 3), 0.0]
      else:
        off = [0.0, 0.0, 0.0]
      t[link] = [r["bone"], pw, rw, off, r["quat"]]
    return t

  cfg = {
    "robot_root_name": "trunk",
    "human_root_name": "Hips",
    "ground_height": 0.0,
    "human_height_assumption": 1.75,
    "use_ik_match_table1": True,
    "use_ik_match_table2": True,
    "human_scale_table": scale,
    "ik_match_table1": table(w1),
    "ik_match_table2": table(w2),
  }
  with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
  print(f"\nwrote {path}")


if __name__ == "__main__":
  main()
