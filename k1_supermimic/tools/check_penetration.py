"""Check a K1 reference motion for self-penetration and ground penetration.

Geometry: convex hull of each link's official visual mesh (MuJoCo also collides
meshes as convex hulls). Per frame and per link pair:
  depth = max over hull vertices of A inside hull(B) of their distance to B's
          nearest face (and the symmetric B-in-A), i.e. a vertex-in-hull
          penetration estimate.
Pairs that are kinematically adjacent (parent/child) are skipped (MuJoCo skips
them too); pairs that already overlap in the default pose are reported as
"structural" and only counted when the overlap grows by > --struct_margin.
Ground: lowest hull vertex of every link.

Usage:
  python -I tools/check_penetration.py --motion motions/x.npz --robot_xml assets/k1_22dof_mjlab.xml \
     --mesh_dir booster_assets/robots/K1/meshes [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retarget"))
sys.path.insert(0, HERE)
from k1_kinematics import MjcfKinematics  # noqa: E402
from render_retarget_mesh import load_stl  # noqa: E402
from mesh_exact import body_meshes, exact_depth  # noqa: E402

DEFAULT_Q = {"left_hip_pitch_joint": -0.2, "right_hip_pitch_joint": -0.2, "left_knee_pitch_joint": 0.4,
             "right_knee_pitch_joint": 0.4, "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
             "left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3}


def link_hulls(xml_path, mesh_dir, max_faces=400):
  root = ET.parse(xml_path).getroot()
  files = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
  pts = {}
  for body in root.find("worldbody").iter("body"):
    for g in body.findall("geom"):
      if g.get("type") == "mesh" and g.get("contype") == "0":
        pts.setdefault(body.get("name"), []).append(load_stl(os.path.join(mesh_dir, files[g.get("mesh")])).reshape(-1, 3))
  hulls = {}
  for name, p in pts.items():
    h = ConvexHull(np.concatenate(p))
    v = h.points[h.vertices]
    cell = 0.003
    while True:  # simplify: cluster hull vertices, re-hull (error <= ~cell)
      _, keep = np.unique(np.round(v / cell), axis=0, return_index=True)
      h2 = ConvexHull(v[keep])
      if len(h2.equations) <= max_faces:
        break
      cell *= 1.3
    hulls[name] = (h2.points[h2.vertices], h2.equations)  # equations: n.x + d <= 0 inside
  return hulls


def tree_dist(kin, a, b):
  def chain(n):
    out, i = [], kin.body_names.index(n)
    while i >= 0:
      out.append(i); i = kin.bodies[i].parent
    return out
  ca, cb = chain(a), chain(b)
  common = set(ca) & set(cb)
  return min(ca.index(c) + cb.index(c) for c in common)


def pair_depth_fast(Pa, Ra, Va, Pb, Rb, Eb, box_b):
  """pair_depth with a box prefilter: only probes inside B's AABB meet the faces."""
  T = Pa.shape[0]
  W = Pa[:, None] + np.einsum("tij,vj->tvi", Ra, Va)
  L = np.einsum("tji,tvj->tvi", Rb, W - Pb[:, None])
  inbox = np.all((L >= box_b[0]) & (L <= box_b[1]), axis=-1)
  ti, vi = np.nonzero(inbox)
  out = np.zeros(T)
  if len(ti):
    sv = L[ti, vi] @ Eb[:, :3].T + Eb[:, 3]
    np.maximum.at(out, ti, np.clip(-sv.max(1), 0, None))
  return out


def pair_depth(Pa, Ra, Va, Pb, Rb, Eb):
  """Depth of hull-A vertices inside hull B for frames given (T,...) poses."""
  W = Pa[:, None] + np.einsum("tij,vj->tvi", Ra, Va)                 # world
  L = np.einsum("tji,tvj->tvi", Rb, W - Pb[:, None])                  # B-local
  s = np.einsum("tvi,fi->tvf", L, Eb[:, :3]) + Eb[:, 3]               # <=0 inside
  inner = -s.max(-1)                                                  # >0 inside, = distance to nearest face
  return np.clip(inner.max(-1), 0, None)


def events(mask_depth, fps, min_frames=2):
  out, t, T = [], 0, len(mask_depth)
  while t < T:
    if mask_depth[t] > 0:
      s = t
      while t < T and mask_depth[t] > 0:
        t += 1
      if t - s >= min_frames:
        out.append((s, t, float(mask_depth[s:t].max()), s + int(np.argmax(mask_depth[s:t]))))
    t += 1
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--motion", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--mesh_dir", required=True)
  ap.add_argument("--min_depth", type=float, default=0.005, help="report penetrations deeper than this [m]")
  ap.add_argument("--struct_margin", type=float, default=0.01)
  ap.add_argument("--json", default=None)
  ap.add_argument("--exact", type=int, default=1, help="1: confirm hull hits with an exact mesh test (final verdict)")
  args = ap.parse_args()

  d = np.load(args.motion)
  fps = float(d["fps"][0])
  kin = MjcfKinematics(args.robot_xml)
  poses = kin.fk(d["root_pos_w"].astype(float), d["root_quat_w"].astype(float), d["joint_pos"].astype(float))
  T = d["joint_pos"].shape[0]
  hulls = link_hulls(args.robot_xml, args.mesh_dir)
  names = list(hulls)
  # dense probes (hull vertices + decimated mesh vertices) for the broad phase: a
  # limb crossing another link like a skewer can keep all hull vertices outside
  from mesh_exact import body_meshes as _bm
  _pm = _bm(args.robot_xml, args.mesh_dir, test_faces=200, probe_faces=1500)
  probes = {n: np.concatenate([hulls[n][0], _pm[n][0]]) for n in names}
  boxes = {n: (hulls[n][0].min(0), hulls[n][0].max(0)) for n in names}

  # default pose (structural overlaps)
  q0 = np.array([[DEFAULT_Q.get(n, 0.0) for n in kin.joint_names]])
  p0 = kin.fk(np.array([[0, 0, 0.545]]), np.array([[1.0, 0, 0, 0]]), q0)

  # broad phase: bounding spheres
  cen = {n: hulls[n][0].mean(0) for n in names}
  rad = {n: np.linalg.norm(hulls[n][0] - cen[n], axis=1).max() for n in names}
  wc = {n: poses[n][0] + np.einsum("tij,j->ti", poses[n][1], cen[n]) for n in names}

  self_events, structural, hull_only = [], {}, {}
  meshes = body_meshes(args.robot_xml, args.mesh_dir) if args.exact else None
  per_frame = np.zeros(T)
  for i, a in enumerate(names):
    for b in names[i + 1:]:
      if tree_dist(kin, a, b) <= 1:
        continue
      near = np.linalg.norm(wc[a] - wc[b], axis=1) < rad[a] + rad[b]
      if not near.any():
        continue
      base = max(pair_depth(p0[a][0], p0[a][1], hulls[a][0], p0[b][0], p0[b][1], hulls[b][1])[0],
                 pair_depth(p0[b][0], p0[b][1], hulls[b][0], p0[a][0], p0[a][1], hulls[a][1])[0])
      idx = np.where(near)[0]
      dep = np.zeros(T)
      for c in range(0, len(idx), 256):
        k = idx[c:c + 256]
        da = pair_depth_fast(poses[a][0][k], poses[a][1][k], probes[a], poses[b][0][k], poses[b][1][k], hulls[b][1], boxes[b])
        db = pair_depth_fast(poses[b][0][k], poses[b][1][k], probes[b], poses[a][0][k], poses[a][1][k], hulls[a][1], boxes[a])
        dep[k] = np.maximum(da, db)
      if args.exact:
        ex0 = exact_depth(meshes, a, p0[a][0][0], p0[a][1][0], b, p0[b][0][0], p0[b][1][0], hulls)
        if ex0 > 1e-4:  # meshes already overlap in the default pose: joint nesting in the CAD
          structural[f"{a} | {b}"] = round(ex0 * 1000, 1)
        flagged = np.where(dep > 0)[0]
        ex = np.zeros(T)
        for t in flagged:
          ex[t] = exact_depth(meshes, a, poses[a][0][t], poses[a][1][t], b, poses[b][0][t], poses[b][1][t], hulls)
        if ex0 > 1e-4:
          ex = np.where(ex > ex0 + args.struct_margin, ex - ex0, 0.0)
        hull_only[f"{a} | {b}"] = int(((dep > args.min_depth) & (ex <= args.min_depth)).sum())
        dep = ex
      elif base > 1e-4:
        structural[f"{a} | {b}"] = round(base * 1000, 1)
        dep = np.where(dep > base + args.struct_margin, dep - base, 0.0)
      dep = np.where(dep > args.min_depth, dep, 0.0)
      per_frame = np.maximum(per_frame, dep)
      for s, e, mx, at in events(dep, fps):
        self_events.append(dict(pair=f"{a} | {b}", start_s=round(s / fps, 2), end_s=round(e / fps, 2),
                                max_depth_mm=round(mx * 1000, 1), worst_s=round(at / fps, 2)))

  # ground
  ground_events, low_by_link = [], {}
  ground_frame = np.zeros(T)
  for n in names:
    z = (poses[n][0][:, None] + np.einsum("tij,vj->tvi", poses[n][1], hulls[n][0]))[..., 2].min(1)
    pen = np.clip(-z, 0, None)
    low_by_link[n] = float(z.min())
    pen = np.where(pen > args.min_depth, pen, 0.0)
    ground_frame = np.maximum(ground_frame, pen)
    for s, e, mx, at in events(pen, fps):
      ground_events.append(dict(link=n, start_s=round(s / fps, 2), end_s=round(e / fps, 2),
                                max_depth_mm=round(mx * 1000, 1), worst_s=round(at / fps, 2)))

  self_events.sort(key=lambda e: -e["max_depth_mm"])
  ground_events.sort(key=lambda e: -e["max_depth_mm"])
  print(f"motion: {T} frames @ {fps:.0f} Hz ({T / fps:.1f} s)")
  print(f"{'exact mesh' if args.exact else 'hull'} overlaps already in the default pose (joint nesting; ignored unless they grow > {args.struct_margin * 1000:.0f} mm): {structural or 'none'}")
  if args.exact:
    fp = {k: v for k, v in hull_only.items() if v}
    print(f"hull-only hits rejected by the exact mesh test (frames): {fp or 'none'}")
  print(f"\nSELF-PENETRATION (> {args.min_depth * 1000:.0f} mm): {(per_frame > 0).mean():.1%} of frames, {len(self_events)} events")
  by_pair = {}
  for e in self_events:
    s = by_pair.setdefault(e["pair"], [0, 0.0, 0.0])
    s[0] += 1; s[1] = max(s[1], e["max_depth_mm"]); s[2] += e["end_s"] - e["start_s"]
  for p, (n, mx, dur) in sorted(by_pair.items(), key=lambda kv: -kv[1][2]):
    print(f"  {p:52s} events {n:3d}  total {dur:5.1f} s  max {mx:5.1f} mm")
  print("  worst events:")
  for e in self_events[:12]:
    print(f"    {e['start_s']:6.2f}-{e['end_s']:6.2f}s  {e['pair']:52s} {e['max_depth_mm']:5.1f} mm (worst at {e['worst_s']}s)")
  print(f"\nGROUND PENETRATION (> {args.min_depth * 1000:.0f} mm): {(ground_frame > 0).mean():.1%} of frames, {len(ground_events)} events")
  by_link = {}
  for e in ground_events:
    s = by_link.setdefault(e["link"], [0, 0.0, 0.0])
    s[0] += 1; s[1] = max(s[1], e["max_depth_mm"]); s[2] += e["end_s"] - e["start_s"]
  for n, (k, mx, dur) in sorted(by_link.items(), key=lambda kv: -kv[1][2]):
    print(f"  {n:28s} events {k:3d}  total {dur:5.1f} s  max {mx:5.1f} mm")
  for e in ground_events[:6]:
    print(f"    {e['start_s']:6.2f}-{e['end_s']:6.2f}s  {e['link']:28s} {e['max_depth_mm']:5.1f} mm (worst at {e['worst_s']}s)")

  if args.json:
    json.dump(dict(self=self_events, ground=ground_events, structural=structural, hull_only=hull_only,
                   self_frac=float((per_frame > 0).mean()), ground_frac=float((ground_frame > 0).mean())),
              open(args.json, "w"), indent=1)


if __name__ == "__main__":
  main()
