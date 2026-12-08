"""Batched numpy IK that mirrors GMR's objective (same JSON config) — preview/validation.

Why: GMR (mink + MuJoCo) is the production retargeter. This script needs only
numpy/scipy, solves all frames in parallel with damped Gauss-Newton and joint
limit projection, and is used to (1) validate an IK config (scale table, offsets,
weights) on a clip and (2) produce a quick preview motion. Same target
construction as GMR: scale_human_data -> offset_human_data, two task tables.

Output: intermediate npz {fps, root_pos, root_quat_wxyz, dof_pos, joint_names},
consumed by convert_to_mjlab_npz.py.

Usage:
  python -I numpy_ik_preview.py --bvh in.bvh --robot_xml K1_22dof.xml \
      --ik_config bvh_lafan1_to_k1.json --out out_k1_raw.npz [--start_s 0 --end_s 20]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh_utils import forward_kinematics, read_bvh  # noqa: E402
from k1_kinematics import MjcfKinematics  # noqa: E402

DEFAULT_Q = {  # K1 knees-bent stance, arms down (also the mjlab default pose)
  "left_hip_pitch_joint": -0.2, "right_hip_pitch_joint": -0.2,
  "left_knee_pitch_joint": 0.4, "right_knee_pitch_joint": 0.4,
  "left_ankle_pitch_joint": -0.2, "right_ankle_pitch_joint": -0.2,
  "left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3,
}


# ---------------------------------------------------------------- math helpers
def skew(v):
  z = np.zeros(v.shape[:-1])
  return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                   np.stack([v[..., 2], z, -v[..., 0]], -1),
                   np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def exp_so3(w):
  th = np.linalg.norm(w, axis=-1)[..., None, None]
  K = skew(w)
  th_safe = np.where(th < 1e-9, 1.0, th)
  A = np.where(th < 1e-9, 1.0, np.sin(th_safe) / th_safe)
  B = np.where(th < 1e-9, 0.5, (1 - np.cos(th_safe)) / th_safe**2)
  return np.eye(3) + A * K + B * (K @ K)


def log_so3(Rm):
  cos = np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
  th = np.arccos(cos)
  v = np.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]], -1)
  s = np.sin(th)
  scale = np.where(th < 1e-6, 0.5, th / (2 * np.where(np.abs(s) < 1e-9, 1e-9, s)))
  out = scale[..., None] * v
  near_pi = th > np.pi - 1e-3  # rare: fall back to scipy for robustness
  if np.any(near_pi):
    out[near_pi] = R.from_matrix(Rm[near_pi]).as_rotvec()
  return out


class FastFK:
  """Vectorized FK specialised to hinge chains (Rodrigues with fixed axes)."""

  def __init__(self, kin: MjcfKinematics, bodies: list[str]):
    self.kin = kin
    self.order = kin.bodies
    self.jidx = {n: i for i, n in enumerate(kin.joint_names)}
    self.want = set(bodies)
    # keep only ancestors of wanted bodies
    need = set()
    for b in bodies:
      i = kin.body_names.index(b)
      while i >= 0:
        need.add(i)
        i = kin.bodies[i].parent
    self.need = sorted(need)
    for b in kin.bodies:
      if b.joint is not None:
        assert np.allclose(b.jpos, 0), "FastFK assumes joint pos at body origin"

  def __call__(self, root_pos, root_rot, q):
    out = {}
    for i in self.need:
      b = self.order[i]
      if b.parent < 0:
        pos, rot = root_pos, root_rot
      else:
        ppos, prot = out[self.order[b.parent].name]
        pos = ppos + prot @ b.pos
        rot = prot @ b.rot
      if b.joint is not None:
        th = q[..., self.jidx[b.joint]][..., None, None]
        K = skew(b.axis)
        rot = rot @ (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K))
      out[b.name] = (pos, rot)
    return out


# ---------------------------------------------------------------- GMR targets
def human_frames(bvh_path, start_s, end_s):
  m = read_bvh(bvh_path)
  grot, gpos = forward_kinematics(m)  # same convention as GMR's LAFAN1 loader
  a = int(round(start_s * m.fps))
  b = m.num_frames if end_s is None else int(round(end_s * m.fps))
  H = {n: (gpos[a:b, i], grot[a:b, i]) for i, n in enumerate(m.names)}
  H["LeftFootMod"] = (H["LeftFoot"][0], H["LeftToe"][1])
  H["RightFootMod"] = (H["RightFoot"][0], H["RightToe"][1])
  return H, m.fps


def resample_human(H, fps_in, fps_out):
  """Lerp positions / slerp rotations of every bone to fps_out (IK at control rate)."""
  from scipy.spatial.transform import Slerp
  T = next(iter(H.values()))[0].shape[0]
  t_in = np.arange(T) / fps_in
  t_out = np.arange(int(np.floor((T - 1) / fps_in * fps_out + 1e-6)) + 1) / fps_out
  out = {}
  for name, (p, r) in H.items():
    pp = np.stack([np.interp(t_out, t_in, p[:, k]) for k in range(3)], 1)
    rr = Slerp(t_in, R.from_matrix(r))(t_out).as_matrix()
    out[name] = (pp, rr)
  return out


def gmr_targets(H, cfg):
  """Replicates GMR scale_human_data + offset_human_data (table1 offsets)."""
  scale = cfg["human_scale_table"]
  root = cfg["human_root_name"]
  rp, rr = H[root]
  srp = scale[root] * rp
  out = {root: (srp, rr)}
  for name, s in scale.items():
    if name != root:
      out[name] = ((H[name][0] - rp) * s + srp, H[name][1])
  tgt = {}
  for link, (bone, pw, rw, poff, qoff) in cfg["ik_match_table1"].items():
    if bone not in out:
      continue
    pos, rot = out[bone]
    rot = rot @ R.from_quat(qoff, scalar_first=True).as_matrix()
    pos = pos + rot @ (np.array(poff) - np.array([0, 0, cfg["ground_height"]]))
    tgt[bone] = (pos, rot)
  return tgt


def tasks_from_table(table):
  return [(link, bone, float(pw), float(rw)) for link, (bone, pw, rw, _, _) in table.items() if pw or rw]


# ---------------------------------------------------------------- solver
def jr_inv(e):
  """Inverse right Jacobian of SO(3) at rotation vector e (..., 3)."""
  th = np.linalg.norm(e, axis=-1)[..., None, None]
  K = skew(e)
  ths = np.where(th < 1e-6, 1.0, th)
  c = np.where(th < 1e-6, 1.0 / 12.0, 1.0 / ths**2 - (1 + np.cos(ths)) / (2 * ths * np.sin(np.clip(ths, 1e-6, np.pi - 1e-6))))
  return np.eye(3) + 0.5 * K + c * (K @ K)


def joint_chain(fk, link):
  kin = fk.kin
  i, js = kin.body_names.index(link), []
  while i >= 0:
    b = kin.bodies[i]
    if b.joint is not None:
      js.append((fk.jidx[b.joint], b.name, b.axis))
    i = b.parent
  return js


def point_jacobian(fk, chain, poses, root_pos, root_rot, v):
  """(T,3,6+nq) Jacobian of world points v (T,3) rigidly attached to a body."""
  T = v.shape[0]
  J = np.zeros((T, 3, 6 + len(fk.kin.joint_names)))
  J[:, :, :3] = np.eye(3)
  for k in range(3):
    J[:, :, 3 + k] = np.cross(root_rot[:, :, k], v - root_pos)
  for j, bname, axis in chain:
    oj, Rj = poses[bname]
    J[:, :, 6 + j] = np.cross(Rj @ axis, v - oj)
  return J


# Pairs checked for self-collision (non-adjacent links of the official K1 mesh).
_LEG = ("hip_yaw_link", "knee_pitch_link", "ankle_pitch_link", "ankle_roll_link")
_BODY_FOR_ARMS = ("trunk", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_pitch_link",
                  "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_pitch_link")
DEFAULT_COLLISION_PAIRS = (
  [(f"left_{a}", f"right_{b}") for a in _LEG for b in _LEG]
  + [(f"{s}_{arm}", body) for s in ("left", "right") for arm in ("elbow_yaw_link", "elbow_pitch_link")
     for body in _BODY_FOR_ARMS if not (arm == "elbow_pitch_link" and "knee" in body)]
  + [("left_elbow_yaw_link", "right_elbow_yaw_link"), ("left_elbow_yaw_link", "right_elbow_pitch_link"),
     ("right_elbow_yaw_link", "left_elbow_pitch_link")]
  + [(f"{s}_{arm}", h) for s in ("left", "right") for arm in ("elbow_yaw_link", "elbow_pitch_link")
     for h in ("aahead_yaw_link", "aahead_pitch_link")]
  + [("trunk", f"{s}_{leg}") for s in ("left", "right") for leg in ("hip_roll_link", "hip_yaw_link", "knee_pitch_link", "ankle_roll_link")]
)


class Collision:
  """Self-collision residuals on convex hulls of the visual meshes.

  For each pair and direction the deepest hull vertex of A inside hull(B)
  (vertex-in-hull depth, positive inside) gives r = w * max(0, depth + margin),
  with Jacobian -w n^T (J_A(v) - J_B(v)), n the world normal of B's nearest face.
  """

  def __init__(self, fk, hulls, pairs, margin=0.01, weight=100.0):
    self.fk, self.margin, self.w = fk, margin, weight
    self.hulls = hulls
    self.pairs = [(a, b) for a, b in pairs if a in hulls and b in hulls]
    self.chain = {n: joint_chain(fk, n) for pr in self.pairs for n in pr}
    self.cen = {n: h[0].mean(0) for n, h in hulls.items()}
    self.rad = {n: np.linalg.norm(h[0] - self.cen[n], axis=1).max() for n, h in hulls.items()}
    # axis-aligned box of each hull (body frame): cheap probe prefilter
    self.box = {}
    for n, (V, E) in hulls.items():
      pts = V
      self.box[n] = (pts.min(0), pts.max(0))

  def bodies(self):
    return sorted({n for pr in self.pairs for n in pr})

  def __call__(self, poses, root_pos, root_rot, jac=True):
    T = root_pos.shape[0]
    res, Js = [], []
    nvar = 6 + len(self.fk.kin.joint_names)
    for a, b in self.pairs:
      ca = poses[a][0] + np.einsum("tij,j->ti", poses[a][1], self.cen[a])
      cb = poses[b][0] + np.einsum("tij,j->ti", poses[b][1], self.cen[b])
      near = np.linalg.norm(ca - cb, axis=1) < self.rad[a] + self.rad[b] + self.margin
      for A, B in ((a, b), (b, a)):
        r = np.zeros(T)
        J = np.zeros((T, nvar))
        if near.any() and not jac:
          # detection path: only probes inside B's (margin-grown) box hit the faces
          V, E = self.hulls[A][0], self.hulls[B][1]
          ti_near = np.where(near)[0]
          pa, Ra = poses[A][0][ti_near], poses[A][1][ti_near]
          pb, Rb = poses[B][0][ti_near], poses[B][1][ti_near]
          W = pa[:, None] + np.einsum("tij,vj->tvi", Ra, V)
          L = np.einsum("tji,tvj->tvi", Rb, W - pb[:, None])
          lo_b, hi_b = self.box[B]
          inbox = np.all((L >= lo_b - self.margin) & (L <= hi_b + self.margin), axis=-1)
          ti, vi = np.nonzero(inbox)
          if len(ti):
            sv = L[ti, vi] @ E[:, :3].T + E[:, 3]
            depth = -sv.max(1)
            dmax = np.full(len(ti_near), -np.inf)
            np.maximum.at(dmax, ti, depth)
            ok = dmax + self.margin > 0
            r[ti_near[ok]] = self.w * (dmax[ok] + self.margin)
        elif near.any():
          V, E = self.hulls[A][0], self.hulls[B][1]
          pa, Ra = poses[A]
          pb, Rb = poses[B]
          W = pa[:, None] + np.einsum("tij,vj->tvi", Ra, V)
          L = np.einsum("tji,tvj->tvi", Rb, W - pb[:, None])
          sv = L @ E[:, :3].T + E[:, 3]                       # (T,n,f), <= 0 inside
          smax, fidx = sv.max(-1), sv.argmax(-1)
          k = (-smax).argmax(-1)
          t_ = np.arange(T)
          depth = -smax[t_, k]
          act = near & (depth + self.margin > 0)
          r = np.where(act, self.w * (depth + self.margin), 0.0)
          if jac and act.any():
            v = W[t_, k]
            n_w = np.einsum("tij,tj->ti", Rb, E[fidx[t_, k], :3])
            JA = point_jacobian(self.fk, self.chain[A], poses, root_pos, root_rot, v)
            JB = point_jacobian(self.fk, self.chain[B], poses, root_pos, root_rot, v)
            J = np.where(act[:, None], -self.w * np.einsum("ti,tik->tk", n_w, JA - JB), 0.0)
        res.append(r[:, None])
        Js.append(J[:, None, :])
    if not res:
      return (np.zeros((T, 0)), np.zeros((T, 0, nvar))) if jac else np.zeros((T, 0))
    return (np.concatenate(res, -1), np.concatenate(Js, -2)) if jac else np.concatenate(res, -1)


class Problem:
  """Weighted GMR-style residuals and their analytic Jacobian for one task table
  (+ optional self-collision residuals)."""

  def __init__(self, fk: "FastFK", tasks, collision: "Collision | None" = None):
    self.fk, self.tasks, self.collision = fk, tasks, collision
    kin = fk.kin
    self.nq = len(kin.joint_names)
    self.chain = {link: joint_chain(fk, link) for link, *_ in tasks}

  def __call__(self, x, tgt, jac=True):
    root_pos, root_rot, q = x
    poses = self.fk(root_pos, root_rot, q)
    T = q.shape[0]
    res, J = [], []
    for link, bone, pw, rw in self.tasks:
      p, Rb = poses[link]
      tp, tR = tgt[bone]
      e = log_so3(np.swapaxes(tR, -1, -2) @ Rb)
      res += [pw * (p - tp), rw * e]
      if not jac:
        continue
      Jp = np.zeros((T, 3, 6 + self.nq))
      Jw = np.zeros((T, 3, 6 + self.nq))      # world angular velocity per variable
      Jp[:, :, :3] = np.eye(3)
      d = p - root_pos
      for k in range(3):
        a = root_rot[:, :, k]
        Jp[:, :, 3 + k] = np.cross(a, d)
        Jw[:, :, 3 + k] = a
      for j, bname, axis in self.chain[link]:
        oj, Rj = poses[bname]
        a = Rj @ axis
        Jp[:, :, 6 + j] = np.cross(a, p - oj)
        Jw[:, :, 6 + j] = a
      Jr = jr_inv(e) @ np.swapaxes(Rb, -1, -2) @ Jw
      J += [pw * Jp, rw * Jr]
    if self.collision is not None:
      out = self.collision(poses, root_pos, root_rot, jac)
      if jac:
        res.append(out[0]); J.append(out[1])
      else:
        res.append(out)
    r = np.concatenate(res, -1)
    return (r, np.concatenate(J, -2)) if jac else r


def step(prob, x, tgt, lo, hi, damping):
  root_pos, root_rot, q = x
  r, J = prob(x, tgt)
  JtJ = np.swapaxes(J, -1, -2) @ J + damping * np.eye(J.shape[-1])
  dx = -np.linalg.solve(JtJ, np.einsum("tmk,tm->tk", J, r)[..., None])[..., 0]
  return (root_pos + dx[:, :3], root_rot @ exp_so3(dx[:, 3:6]), np.clip(q + dx[:, 6:], lo, hi))


def err(prob, x, tgt):
  return np.linalg.norm(prob(x, tgt, jac=False), axis=-1)


def solve_gmr_like(prob, x, tgt, lo, hi, damping, max_iter=10, tol=1e-3):
  """GMR's per-frame loop: one step, then repeat while the error drops > tol."""
  cur = err(prob, x, tgt)
  x = step(prob, x, tgt, lo, hi, damping)
  nxt = err(prob, x, tgt)
  it = 0
  while np.all(cur - nxt > tol) and it < max_iter:
    cur = nxt
    x = step(prob, x, tgt, lo, hi, damping)
    nxt = err(prob, x, tgt)
    it += 1
  return x, nxt


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--bvh", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--ik_config", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--start_s", type=float, default=0.0)
  ap.add_argument("--end_s", type=float, default=None)
  ap.add_argument("--iters1", type=int, default=25, help="batched mode only")
  ap.add_argument("--iters2", type=int, default=25, help="batched mode only")
  ap.add_argument("--damping", type=float, default=0.5, help="LM damping (GMR uses 0.5)")
  ap.add_argument("--reverse", action="store_true", help="solve backwards in time (see merge_tracks.py)")
  ap.add_argument("--ik_fps", type=float, default=50.0, help="solve at this rate (50 = mjlab control rate)")
  ap.add_argument("--mesh_dir", default=None, help="K1 STL meshes; enables self-collision avoidance")
  ap.add_argument("--coll_margin", type=float, default=0.015)
  ap.add_argument("--coll_weight", type=float, default=100.0)
  ap.add_argument("--mode", choices=["sequential", "batched"], default="sequential",
                  help="sequential = GMR-like warm start (temporally consistent); batched = fast check")
  ap.add_argument("--vel_limit_arm", type=float, default=30.0,
                  help="rad/s for head/arm joints (K1 shoulder gimbal lock near T-pose causes spikes; GMR default 3*pi); <=0 disables")
  ap.add_argument("--vel_limit_leg", type=float, default=20.0, help="rad/s for leg joints")
  ap.add_argument("--limit_factor", type=float, default=0.9,
                  help="shrink joint ranges about their center; 0.9 = mjlab soft_joint_pos_limit_factor")
  args = ap.parse_args()

  cfg = json.load(open(args.ik_config))
  kin = MjcfKinematics(args.robot_xml)
  names = kin.joint_names
  lo = np.array([kin.joint_limits[n][0] for n in names])
  hi = np.array([kin.joint_limits[n][1] for n in names])
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.limit_factor
  lo, hi = mid - half, mid + half
  t1 = tasks_from_table(cfg["ik_match_table1"])
  t2 = tasks_from_table(cfg["ik_match_table2"])
  coll = None
  if args.mesh_dir:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from check_penetration import link_hulls
    hulls = link_hulls(args.robot_xml, args.mesh_dir, max_faces=250)
    coll_bodies = sorted({n for pr in DEFAULT_COLLISION_PAIRS for n in pr})
    fk = FastFK(kin, sorted({t[0] for t in t1 + t2} | set(coll_bodies)))
    coll = Collision(fk, hulls, DEFAULT_COLLISION_PAIRS, args.coll_margin, args.coll_weight)
    print(f"self-collision avoidance: {len(coll.pairs)} link pairs, margin {args.coll_margin} m")
  else:
    fk = FastFK(kin, sorted({t[0] for t in t1 + t2}))

  H, fps = human_frames(args.bvh, args.start_s, args.end_s)
  if args.ik_fps and abs(args.ik_fps - fps) > 1e-6:
    H, fps = resample_human(H, fps, args.ik_fps), args.ik_fps
  if args.reverse:
    H = {k: (v[0][::-1].copy(), v[1][::-1].copy()) for k, v in H.items()}
  tgt_all = gmr_targets(H, cfg)
  T = next(iter(tgt_all.values()))[0].shape[0]
  q0 = np.array([DEFAULT_Q.get(n, 0.0) for n in names])

  p1, p2 = Problem(fk, t1), Problem(fk, t2)          # pass-1 seeds (no collision term)
  c1, c2 = Problem(fk, t1, coll), Problem(fk, t2, coll)  # pass 2
  trunk_bone = cfg["ik_match_table1"][cfg["robot_root_name"]][0]
  sl = lambda a, b: {k: (v[0][a:b], v[1][a:b]) for k, v in tgt_all.items()}
  tic = time.time()
  def batched(a, b):
    tgt = sl(a, b)
    x = (tgt[trunk_bone][0].copy(), tgt[trunk_bone][1].copy(), np.tile(q0, (b - a, 1)))
    for _ in range(args.iters1):
      x = step(p1, x, tgt, lo, hi, args.damping)
    for _ in range(args.iters2):
      x = step(p2, x, tgt, lo, hi, args.damping)
    return x

  # pass 1: every frame solved independently from the default pose
  xb = [np.zeros((T, 3)), np.zeros((T, 3, 3)), np.zeros((T, len(names)))]
  for a in range(0, T, 1000):
    b = min(a + 1000, T)
    for k, v in enumerate(batched(a, b)):
      xb[k][a:b] = v
  if args.mode == "batched":
    root_pos, root_rot, q = xb
  else:
    # pass 2 (GMR-like): warm start from the previous frame + per-frame joint
    # velocity bounds; multi-start with the pass-1 solution so the solver can
    # leave a wrong IK branch (K1 shoulder gimbal lock, hip-yaw/ankle limits)
    root_pos = np.zeros((T, 3)); root_rot = np.zeros((T, 3, 3)); q = np.zeros((T, len(names)))
    is_leg = np.array([("hip" in n or "knee" in n or "ankle" in n) for n in names])
    vmax = np.where(is_leg, args.vel_limit_leg, args.vel_limit_arm) / fps
    x = (xb[0][:1].copy(), xb[1][:1].copy(), xb[2][:1].copy())
    n_switch = 0
    frame_err = np.zeros(T)
    for t in range(T):
      tgt = sl(t, t + 1)
      if t == 0 or vmax.max() <= 0:
        lo_t, hi_t = lo, hi
      else:  # GMR: use_velocity_limit / mink.VelocityLimit
        lo_t = np.maximum(lo, x[2][0] - vmax)
        hi_t = np.minimum(hi, x[2][0] + vmax)
      cands = [x, (xb[0][t:t + 1], xb[1][t:t + 1], np.clip(xb[2][t:t + 1], lo_t, hi_t))]
      best, best_e = None, np.inf
      for c, x0 in enumerate(cands):
        xc, _ = solve_gmr_like(c1, x0, tgt, lo_t, hi_t, args.damping)
        xc, e = solve_gmr_like(c2, xc, tgt, lo_t, hi_t, args.damping)
        if coll is not None:
          for _ in range(30):  # keep iterating while any pair is still penetrating
            P = fk(*xc)
            if coll(P, xc[0], xc[1], jac=False).max() <= coll.w * coll.margin:
              break
            xc = step(c2, xc, tgt, lo_t, hi_t, args.damping)
          e = err(c2, xc, tgt)
        if e[0] < best_e - 1e-6:
          best, best_e, which = xc, e[0], c
      n_switch += which
      frame_err[t] = best_e
      x = best
      root_pos[t], root_rot[t], q[t] = x[0][0], x[1][0], x[2][0]
      if t % 1000 == 999:
        print(f"  frame {t + 1}/{T} ({time.time() - tic:.0f}s)")
    print(f"multi-start picked the pass-1 seed on {n_switch}/{T} frames")
  print(f"solved {T} frames in {time.time() - tic:.0f}s ({args.mode})")

  # per-task unweighted errors (diagnostics)
  poses = fk(root_pos, root_rot, q)
  print("\nper-link tracking error vs. GMR targets (table2 tasks): pos [cm] median/p95, rot [deg] median/p95")
  for link, bone, pw, rw in t2:
    p, Rb = poses[link]
    tp, tR = tgt_all[bone]
    pe = np.linalg.norm(p - tp, axis=-1) * 100
    re = np.degrees(np.linalg.norm(log_so3(np.swapaxes(tR, -1, -2) @ Rb), axis=-1))
    print(f"  {link:24s} <- {bone:13s} w=({pw:>5.0f},{rw:>4.0f})  pos {np.median(pe):5.1f}/{np.percentile(pe, 95):5.1f}   rot {np.median(re):5.1f}/{np.percentile(re, 95):5.1f}")
  sat = (np.isclose(q, lo, atol=1e-3) | np.isclose(q, hi, atol=1e-3)).mean(0)
  print("joint-limit saturation (fraction of frames at a limit):")
  print("  " + ", ".join(f"{n}={s:.0%}" for n, s in zip(names, sat) if s > 0.02) or "  none > 2%")

  quat = R.from_matrix(root_rot).as_quat(scalar_first=True)
  if args.mode == "batched":
    frame_err = np.zeros(T)
  if args.reverse:
    root_pos, quat, q, frame_err = root_pos[::-1], quat[::-1], q[::-1], frame_err[::-1]
  np.savez(args.out, fps=fps, root_pos=root_pos, root_quat_wxyz=quat, dof_pos=q, frame_err=frame_err,
           joint_names=np.array(names), source=os.path.basename(args.bvh))
  print(f"\nsaved {args.out}: {T} frames @ {fps:.1f} fps")


if __name__ == "__main__":
  main()
