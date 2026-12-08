"""Pure-numpy forward kinematics for an MJCF tree (used for Booster K1).

No mujoco dependency: parses <body pos/quat>, hinge <joint axis/pos> and the
root free joint. Good enough for kinematic checks (link poses, foot-sole
heights, segment lengths). Quaternions are wxyz.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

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


class MjcfKinematics:
  def __init__(self, xml_path: str):
    root = ET.parse(xml_path).getroot()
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
    self.bodies.append(body)
    idx = len(self.bodies) - 1
    for c in el.findall("body"):
      self._parse(c, idx)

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
    """World coordinates of all collision-box corners of a body, (T, 8*nbox, 3)."""
    b = self.bodies[self.body_names.index(body_name)]
    pos, rot = poses[body_name]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    pts = []
    for gpos, grot, half in b.boxes:
      local = gpos + (signs * half) @ grot.T          # (8,3) in body frame
      pts.append(pos[:, None] + np.einsum("tij,kj->tki", rot, local))
    return np.concatenate(pts, axis=1)
