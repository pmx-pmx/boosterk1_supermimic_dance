"""Which K1 collision-geom pairs would touch if self-collision is enabled in MuJoCo?

The simulator collides the *collision* geoms (boxes / cylinders / a few meshes of
the official model), not the visual meshes. MuJoCo skips only parent-child body
pairs, so two links sharing a joint housing (e.g. trunk / hip-roll) can be in
permanent contact. This tool reports, for every non parent-child body pair:
  * overlap in the default pose  -> must be excluded (<contact><exclude/>)
  * overlap anywhere in a reference motion -> excluded if the pair shares a joint
    housing (tree distance 2), otherwise a real collision in the reference
and writes an <exclude> list for make_k1_mjlab_xml.py (--excludes).

Usage:
  python -I tools/check_sim_collision_geoms.py --robot_xml assets/k1_22dof_mjlab.xml \
     --mesh_dir booster_assets/robots/K1/meshes --motion motions/x.npz [--out excludes.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retarget"))
sys.path.insert(0, HERE)
from check_penetration import pair_depth_fast, tree_dist  # noqa: E402
from k1_kinematics import MjcfKinematics  # noqa: E402
from render_retarget_mesh import load_stl  # noqa: E402

DEFAULT_Q = {"left_hip_pitch_joint": -0.2, "right_hip_pitch_joint": -0.2, "left_knee_pitch_joint": 0.4,
             "right_knee_pitch_joint": 0.4, "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
             "left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3}


def geom_points(g, files, mesh_dir):
  pos = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
  quat = np.array([float(v) for v in g.get("quat", "1 0 0 0").split()])
  rot = R.from_quat(quat, scalar_first=True).as_matrix()
  typ = g.get("type", "sphere")
  size = np.array([float(v) for v in g.get("size", "0").split()])
  if typ == "box":
    g_ = np.linspace(-1, 1, 7)
    face = np.array([[u, v] for u in g_ for v in g_])
    pts = []
    for ax in range(3):
      for sgn in (-1, 1):
        f3 = np.insert(face, ax, sgn, axis=1)
        pts.append(f3)
    pts = np.unique(np.concatenate(pts), axis=0) * size
  elif typ in ("cylinder", "capsule"):
    r, h = size[0], size[1]
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)], 1)
    rings = [ring + [0, 0, z] for z in np.linspace(-h, h, 7)]
    caps = [ring * f + [0, 0, z] for f in (0.33, 0.66) for z in (-h, h)] + [np.array([[0, 0, h], [0, 0, -h]])]
    pts = np.concatenate(rings + caps)
    if typ == "capsule":
      pts = np.concatenate([pts, [[0, 0, h + r], [0, 0, -h - r]]])
  elif typ == "sphere":
    r = size[0]
    pts = np.array([[sx, sy, sz] for sx in (-r, r) for sy in (-r, r) for sz in (-r, r)])
  elif typ == "mesh":
    pts = load_stl(os.path.join(mesh_dir, files[g.get("mesh")])).reshape(-1, 3)
  else:
    return None
  return pts @ rot.T + pos


def collision_hulls(xml_path, mesh_dir):
  root = ET.parse(xml_path).getroot()
  files = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
  out = {}
  for body in root.find("worldbody").iter("body"):
    pts = []
    for g in body.findall("geom"):
      if g.get("contype") == "0" and g.get("conaffinity") == "0":
        continue  # visual
      p = geom_points(g, files, mesh_dir)
      if p is not None:
        pts.append(p)
    if pts:
      allp = np.concatenate(pts)
      h = ConvexHull(allp)
      v = h.points[h.vertices]
      cell = 0.003
      while True:  # simplify like check_penetration.link_hulls
        _, keep = np.unique(np.round(v / cell), axis=0, return_index=True)
        h2 = ConvexHull(v[keep])
        if len(h2.equations) <= 400:
          break
        cell *= 1.3
      # probes: dense surface samples (primitives) + simplified mesh points
      _, keep2 = np.unique(np.round(allp / 0.004), axis=0, return_index=True)
      out[body.get("name")] = (allp[keep2], h2.equations)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--mesh_dir", required=True)
  ap.add_argument("--motion", required=True)
  ap.add_argument("--out", default=None)
  args = ap.parse_args()

  kin = MjcfKinematics(args.robot_xml)
  hulls = collision_hulls(args.robot_xml, args.mesh_dir)
  d = np.load(args.motion)
  poses = kin.fk(d["root_pos_w"].astype(float), d["root_quat_w"].astype(float), d["joint_pos"].astype(float))
  q0 = np.array([[DEFAULT_Q.get(n, 0.0) for n in kin.joint_names]])
  p0 = kin.fk(np.array([[0, 0, 0.545]]), np.array([[1.0, 0, 0, 0]]), q0)
  T = d["joint_pos"].shape[0]
  excludes, real = [], []
  from scipy.spatial import ConvexHull as _CH
  boxes = {}
  for n, (P_, E_) in hulls.items():
    hv = P_[_CH(P_).vertices]
    boxes[n] = (hv.min(0), hv.max(0))
  for a, b in itertools.combinations(sorted(hulls), 2):
    td = tree_dist(kin, a, b)
    if td <= 1:
      continue
    d0 = max(pair_depth_fast(p0[a][0], p0[a][1], hulls[a][0], p0[b][0], p0[b][1], hulls[b][1], boxes[b])[0],
             pair_depth_fast(p0[b][0], p0[b][1], hulls[b][0], p0[a][0], p0[a][1], hulls[a][1], boxes[a])[0])
    dm = np.zeros(T)
    ca = poses[a][0] + np.einsum("tij,j->ti", poses[a][1], hulls[a][0].mean(0))
    cb = poses[b][0] + np.einsum("tij,j->ti", poses[b][1], hulls[b][0].mean(0))
    ra = np.linalg.norm(hulls[a][0] - hulls[a][0].mean(0), axis=1).max()
    rb = np.linalg.norm(hulls[b][0] - hulls[b][0].mean(0), axis=1).max()
    near = np.where(np.linalg.norm(ca - cb, axis=1) < ra + rb)[0]
    for c in range(0, len(near), 256):
      k = near[c:c + 256]
      dm[k] = np.maximum(pair_depth_fast(poses[a][0][k], poses[a][1][k], hulls[a][0], poses[b][0][k], poses[b][1][k], hulls[b][1], boxes[b]),
                         pair_depth_fast(poses[b][0][k], poses[b][1][k], hulls[b][0], poses[a][0][k], poses[a][1][k], hulls[a][1], boxes[a]))
    if d0 > 1e-4:
      excludes.append((a, b, f"overlap {d0 * 1000:.1f} mm in the default pose"))
    elif td == 2 and dm.max() > 1e-4:
      excludes.append((a, b, f"joint housing, overlap up to {dm.max() * 1000:.1f} mm in the motion"))
    elif dm.max() > 1e-4:
      real.append((a, b, float(dm.max()), float((dm > 1e-4).mean())))
  print(f"collision-geom hulls: {len(hulls)} bodies")
  print("pairs to exclude when self-collision is enabled:")
  for a, b, why in excludes:
    print(f"  {a:26s} {b:26s} {why}")
  print("collision-geom contacts in the reference motion (would be real self-contacts in sim):")
  for a, b, mx, fr in sorted(real, key=lambda r: -r[2]):
    print(f"  {a:26s} {b:26s} max {mx * 1000:5.1f} mm, {fr:.1%} of frames")
  if not real:
    print("  none")
  if args.out:
    json.dump([[a, b] for a, b, _ in excludes], open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
