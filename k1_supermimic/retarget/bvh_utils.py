"""Minimal, dependency-light BVH reader + forward kinematics (numpy / scipy only).

Used for analysis and validation; the actual retargeting goes through GMR, whose
LAFAN1 loader applies the same conventions:
  * BVH is Y-up, centimeters  ->  converted to Z-up, meters with
    R_yup2zup = [[1,0,0],[0,0,-1],[0,1,0]]  (x stays, y_new = -z_old, z_new = y_old)
  * quaternions are wxyz (scalar first)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

R_YUP2ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


@dataclass
class BvhMotion:
  names: list[str]
  parents: np.ndarray            # (J,) parent index, -1 for root
  offsets: np.ndarray            # (J, 3) rest offsets (BVH units)
  channels: list[list[str]]      # per joint channel names
  frames: np.ndarray             # (T, C) raw channel values
  frame_time: float

  @property
  def fps(self) -> float:
    return 1.0 / self.frame_time

  @property
  def num_frames(self) -> int:
    return self.frames.shape[0]

  def index(self, name: str) -> int:
    return self.names.index(name)


def read_bvh(path: str) -> BvhMotion:
  with open(path) as f:
    tokens_by_line = [ln.strip().split() for ln in f]

  names, parents, offsets, channels = [], [], [], []
  stack: list[int] = []
  i = 0
  # --- HIERARCHY ---
  while i < len(tokens_by_line):
    tok = tokens_by_line[i]
    i += 1
    if not tok:
      continue
    head = tok[0]
    if head in ("ROOT", "JOINT"):
      names.append(tok[1])
      parents.append(stack[-1] if stack else -1)
      offsets.append(np.zeros(3))
      channels.append([])
      pending = len(names) - 1
    elif head == "End":  # End Site: keep stack balance, ignore geometry
      names.append(None)  # placeholder, removed later
      parents.append(stack[-1])
      offsets.append(np.zeros(3))
      channels.append([])
      pending = len(names) - 1
    elif head == "{":
      stack.append(pending)
    elif head == "}":
      stack.pop()
    elif head == "OFFSET":
      offsets[stack[-1]] = np.array([float(x) for x in tok[1:4]])
    elif head == "CHANNELS":
      channels[stack[-1]] = tok[2:]
    elif head == "MOTION":
      break

  num_frames = int(tokens_by_line[i][1])
  frame_time = float(tokens_by_line[i + 1][2])
  data = np.array(
    [[float(x) for x in t] for t in tokens_by_line[i + 2 : i + 2 + num_frames] if t]
  )

  # drop End Sites (no channels) and remap parents
  keep = [k for k, n in enumerate(names) if n is not None]
  remap = {old: new for new, old in enumerate(keep)}
  motion = BvhMotion(
    names=[names[k] for k in keep],
    parents=np.array([remap.get(parents[k], -1) for k in keep]),
    offsets=np.stack([offsets[k] for k in keep]),
    channels=[channels[k] for k in keep],
    frames=data,
    frame_time=frame_time,
  )
  assert data.shape == (num_frames, sum(len(c) for c in motion.channels)), data.shape
  return motion


def local_transforms(m: BvhMotion) -> tuple[np.ndarray, np.ndarray]:
  """Per-joint local rotations (T, J, 3, 3) and translations (T, J, 3), BVH units."""
  T, J = m.num_frames, len(m.names)
  rot = np.zeros((T, J, 3, 3))
  pos = np.broadcast_to(m.offsets, (T, J, 3)).copy()
  col = 0
  for j, chans in enumerate(m.channels):
    rot_axes, rot_cols = "", []
    for c in chans:
      if c.endswith("position"):
        pos[:, j, "XYZ".index(c[0])] = m.frames[:, col]
      else:
        rot_axes += c[0]
        rot_cols.append(col)
      col += 1
    if rot_axes:
      # BVH: rotations applied in listed order as intrinsic rotations -> uppercase
      rot[:, j] = R.from_euler(rot_axes, m.frames[:, rot_cols], degrees=True).as_matrix()
    else:
      rot[:, j] = np.eye(3)
  return rot, pos


def forward_kinematics(m: BvhMotion, to_zup_meters: bool = True):
  """Global joint rotations (T, J, 3, 3) and positions (T, J, 3)."""
  lrot, lpos = local_transforms(m)
  T, J = lrot.shape[:2]
  grot = np.zeros_like(lrot)
  gpos = np.zeros_like(lpos)
  for j in range(J):
    p = m.parents[j]
    if p < 0:
      grot[:, j], gpos[:, j] = lrot[:, j], lpos[:, j]
    else:
      grot[:, j] = grot[:, p] @ lrot[:, j]
      gpos[:, j] = gpos[:, p] + np.einsum("tij,tj->ti", grot[:, p], lpos[:, j])
  if to_zup_meters:
    grot = R_YUP2ZUP @ grot          # world-frame change only (left multiply)
    gpos = gpos @ R_YUP2ZUP.T / 100.0
  return grot, gpos
