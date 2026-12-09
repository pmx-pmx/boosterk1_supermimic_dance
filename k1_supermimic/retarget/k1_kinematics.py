"""Pure-numpy forward kinematics for an MJCF tree (used for Booster K1).

No mujoco dependency: parses <body pos/quat>, hinge <joint axis/pos> and the
root free joint. Good enough for kinematic checks (link poses, foot-sole
heights, segment lengths). Quaternions are wxyz.

Collision shapes used for ground checks: boxes (8 corners) and collision meshes
(the convex-hull vertices of the STL, as MuJoCo collides them). The K1 feet are
the original foot meshes; their STL files are looked up in mesh_dir, the MJCF's
<compiler meshdir>, $K1_MESH_DIR and booster_assets/robots/K1/meshes.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def _vec(s: str | None, default) -> np.ndarray:
  return np.array([float(x) for x in s.split()]) if s else np.array(default, float)


@dataclass
class Body:
  name: str
  parent: int
  pos: np.ndarray
  rot: np.ndarray                  # 3x3 fixed rotation relative to parent
  joint: str | None = None         # hinge joint name (at most one per K1 body)
  axis: np.ndarray | None = None
  jpos: np.ndarray | None = None
  boxes: list = field(default_factory=list)  # (pos, rot, half_size) collision boxes
  hull_pts: list = field(default_factory=list)  # (N,3) collision-mesh hull vertices, body frame

  @property
  def outline_boxes(self) -> list:
    """Boxes, plus the body-frame bounding box of every collision mesh (drawing, sole geometry)."""
    out = list(self.boxes)
    for v in self.hull_pts:
      lo, hi = v.min(0), v.max(0)
      out.append(((lo + hi) / 2, np.eye(3), (hi - lo) / 2))
    return out


def _read_stl(path: Path) -> np.ndarray:
  """Vertices (N,3) of a binary or ASCII STL."""
  data = path.read_bytes()
  if data[:5] == b"solid" and b"facet" in data[:400]:
    v = [line.split()[1:4] for line in data.decode(errors="ignore").splitlines() if line.strip().startswith("vertex")]
    return np.asarray(v, float)
  n = int(np.frombuffer(data, "<u4", 1, 80)[0])
  rec = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
  return rec["v"].reshape(-1, 3).astype(float)


def _hull(v: np.ndarray) -> np.ndarray:
  from scipy.spatial import ConvexHull
  v = np.unique(np.round(v, 6), axis=0)
  return v[ConvexHull(v).vertices]


class MjcfKinematics:
  def __init__(self, xml_path: str, mesh_dir: str | None = None):
    root = ET.parse(xml_path).getroot()
    xml_dir = Path(xml_path).resolve().parent
    comp = root.find("compiler")
    dirs = [mesh_dir, comp.get("meshdir") if comp is not None else None, os.environ.get("K1_MESH_DIR")]
    self._mesh_dirs = [xml_dir / d for d in dirs if d] + [
      xml_dir.parents[i] / "booster_assets/robots/K1/meshes" for i in range(min(3, len(xml_dir.parents)))
    ]
    self._mesh_files = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    self.bodies: list[Body] = []
    self.joint_limits: dict[str, tuple[float, float]] = {}
    wb = root.find("worldbody")
    for b in wb.findall("body"):
      self._parse(b, -1)
    self.joint_names = [b.joint for b in self.bodies if b.joint]
    self.body_names = [b.name for b in self.bodies]

  def _parse(self, el, parent: int) -> None:
    quat = _vec(el.get("quat"), [1, 0, 0, 0])
    body = Body(
      name=el.get("name"),
      parent=parent,
      pos=_vec(el.get("pos"), [0, 0, 0]),
      rot=R.from_quat(quat, scalar_first=True).as_matrix(),
    )
    for j in el.findall("joint"):
      if j.get("type", "hinge") == "hinge":
        assert body.joint is None, f"{body.name}: more than one hinge"
        body.joint = j.get("name")
        body.axis = _vec(j.get("axis"), [0, 0, 1])
        body.jpos = _vec(j.get("pos"), [0, 0, 0])
        rng = j.get("range")
        if rng:
          lo, hi = (float(x) for x in rng.split())
          self.joint_limits[body.joint] = (lo, hi)
    for g in el.findall("geom"):
      if g.get("type") == "box" and g.get("contype", "1") != "0":
        gq = _vec(g.get("quat"), [1, 0, 0, 0])
        body.boxes.append(
          (_vec(g.get("pos"), [0, 0, 0]), R.from_quat(gq, scalar_first=True).as_matrix(), _vec(g.get("size"), [0, 0, 0]))
        )
      elif g.get("type") == "mesh" and g.get("contype", "1") != "0" and g.get("conaffinity", "1") != "0":
        body.hull_pts.append(self._mesh_hull_body_frame(g))
    self.bodies.append(body)
    idx = len(self.bodies) - 1
    for c in el.findall("body"):
      self._parse(c, idx)

  def _mesh_hull_body_frame(self, g) -> np.ndarray:
    fname = self._mesh_files[g.get("mesh")]
    path = next((d / fname for d in self._mesh_dirs if (d / fname).exists()), None)
    if path is None:
      raise FileNotFoundError(f"{fname} not found in {[str(d) for d in self._mesh_dirs]}; pass mesh_dir or set K1_MESH_DIR")
    v = _hull(_read_stl(path))
    # MuJoCo recenters a mesh at its inertial frame (mesh pos/quat) and the geom
    # frame is placed there; the vertices are in the STL frame = body frame when
    # the geom has no pos/quat of its own, which holds for the K1 foot geoms.
    assert g.get("pos") is None and g.get("quat") is None, "collision mesh with geom pos/quat not supported"
    return v

  def fk(self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, qpos: np.ndarray):
    """Batched FK. root_pos (T,3), root_quat (T,4) wxyz, qpos (T,nq) in
    ``self.joint_names`` order. Returns dict name -> (pos (T,3), rot (T,3,3))."""
    T = root_pos.shape[0]
    jidx = {n: i for i, n in enumerate(self.joint_names)}
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for b in self.bodies:
      if b.parent < 0:
        rot = R.from_quat(root_quat_wxyz, scalar_first=True).as_matrix()
        pos = root_pos.copy()
      else:
        ppos, prot = out[self.bodies[b.parent].name]
        pos = ppos + np.einsum("tij,j->ti", prot, b.pos)
        rot = prot @ b.rot
      if b.joint is not None:
        q = qpos[:, jidx[b.joint]]
        jrot = R.from_rotvec(q[:, None] * b.axis[None]).as_matrix()
        # rotation about an axis through jpos (zero for K1)
        pos = pos + np.einsum("tij,j->ti", rot, b.jpos) - np.einsum("tij,tj->ti", rot @ jrot, np.broadcast_to(b.jpos, (T, 3)))
        rot = rot @ jrot
      out[b.name] = (pos, rot)
    return out

  def box_corners_world(self, poses, body_name: str) -> np.ndarray:
    """World coordinates of the collision-shape points of a body: box corners and
    collision-mesh hull vertices, (T, K, 3). Their lowest z is the body's lowest
    collision point (the name is kept for the existing callers)."""
    b = self.bodies[self.body_names.index(body_name)]
    pos, rot = poses[body_name]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    local = [gpos + (signs * half) @ grot.T for gpos, grot, half in b.boxes] + list(b.hull_pts)
    local = np.concatenate(local, axis=0)
    return pos[:, None] + np.einsum("tij,kj->tki", rot, local)

  def outline_corners_world(self, poses, body_name: str) -> np.ndarray:
    """8 corners per outline box (see Body.outline_boxes), (T, 8*nbox, 3), for drawing."""
    b = self.bodies[self.body_names.index(body_name)]
    pos, rot = poses[body_name]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    local = np.concatenate([gpos + (signs * half) @ grot.T for gpos, grot, half in b.outline_boxes], axis=0)
    return pos[:, None] + np.einsum("tij,kj->tki", rot, local)
