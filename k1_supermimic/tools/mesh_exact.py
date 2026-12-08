"""Exact (mesh-level) penetration test between two posed K1 links.

Convex hulls are conservative: they can touch through mesh concavities (e.g. the
trunk underside around the hip joint) while the meshes do not. This test checks
whether vertices of mesh A lie inside the closed mesh B (ray-parity, Moller-
Trumbore) and vice versa; the depth estimate is the distance from the deepest
inside vertex to B's surface (nearest of B's triangle centroids / vertices).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

from render_retarget_mesh import decimate, load_stl

_DIR = np.array([0.5773, 0.5774, 0.5775])


def body_meshes(xml_path, mesh_dir, test_faces=4000, probe_faces=3000):
  """name -> (probe vertices (n,3), test triangles (m,3,3), surface samples (k,3)) in the body frame."""
  root = ET.parse(xml_path).getroot()
  files = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
  out = {}
  for body in root.find("worldbody").iter("body"):
    tris = [load_stl(os.path.join(mesh_dir, files[g.get("mesh")])) for g in body.findall("geom")
            if g.get("type") == "mesh" and g.get("contype") == "0"]
    if not tris:
      continue
    tris = np.concatenate(tris)
    Vp, _ = decimate(tris, probe_faces)
    Vt, Ft = decimate(tris, test_faces)
    T = Vt[Ft]
    surf = np.concatenate([Vt, T.mean(1)])
    out[body.get("name")] = (Vp, T, surf)
  return out


def _inside(points, tris):
  v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
  h = np.cross(_DIR, e2)
  a = (e1 * h).sum(1)
  ok = np.abs(a) > 1e-12
  f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
  cnt = np.zeros(len(points), int)
  for i in range(0, len(points), 128):
    s = points[i:i + 128, None, :] - v0[None]
    u = f * (s * h).sum(-1)
    qv = np.cross(s, e1[None])
    v = f * (qv * _DIR).sum(-1)
    t = f * (qv * e2[None]).sum(-1)
    cnt[i:i + 128] = (ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-9)).sum(1)
  return cnt % 2 == 1


def exact_depth(meshes, a, pa, Ra, b, pb, Rb, hulls=None):
  """Penetration depth estimate [m] between posed links a and b (0 if none).
  hulls (name -> (verts, equations) in the body frame) prefilter the probe points:
  a point can only be inside mesh B if it is inside B's convex hull."""
  best = 0.0
  for (n1, p1, R1), (n2, p2, R2) in (((a, pa, Ra), (b, pb, Rb)), ((b, pb, Rb), (a, pa, Ra))):
    V = meshes[n1][0] @ R1.T + p1
    L = (V - p2) @ R2                                   # probe points in B's frame
    if hulls is not None and n2 in hulls:
      E = hulls[n2][1]
      cand = (L @ E[:, :3].T + E[:, 3]).max(1) <= 0
    else:
      T2l = meshes[n2][1]
      lo, hi = T2l.reshape(-1, 3).min(0), T2l.reshape(-1, 3).max(0)
      cand = np.all((L >= lo) & (L <= hi), axis=1)
    if not cand.any():
      continue
    Vc = L[cand]
    T2 = meshes[n2][1]
    ins = _inside(Vc, T2)
    if ins.any():
      S = meshes[n2][2]
      dmin = np.sqrt(((Vc[ins][:, None, :] - S[None]) ** 2).sum(-1)).min(1)
      best = max(best, float(dmin.max()))
  return best
