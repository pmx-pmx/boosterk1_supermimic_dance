"""Make a retargeted K1 motion strictly collision-free by windowed trajectory repair.

Why: in the frame-by-frame IK, self-collision is a soft penalty and the solver has
no look-ahead. When a human limb sweeps through the space K1's (wider, shorter)
body occupies faster than K1's joint velocity limits allow it to go around, or
when strong foot targets compete with the penalty, a few frames still penetrate.

What: every frame whose clearance is below --detect_clearance (convex hulls of
the official meshes; same hulls and pairs as tools/check_penetration.py) is
grown into a window of +-window_s; all frames of a window are optimised jointly:
  min  sum_t ||tracking_t||^2  (same GMR task weights)
     + w_vel ||x_{t+1}-x_t||^2 + w_acc ||x_{t+1}-2x_t+x_{t-1}||^2  (smooth, anticipates)
     + w_lim ||max(0,|dq|-vmax)||^2                                 (joint velocity limits)
     + w_prox ||q_t - q_t^0||^2                                       (stay close to the input)
     + w_col ||max(0, depth + clearance)||^2                          (escalated until zero)
with the window's two outer frames on each side fixed (continuity). Repeats
detect -> repair until no frame penetrates. Convex hulls contain the meshes, so
zero hull penetration implies zero mesh penetration.

Usage:
  python -I repair_collisions.py --input out/merged_raw.npz --bvh data/x.bvh --robot_xml assets/k1_22dof_mjlab.xml \
     --ik_config retarget/bvh_lafan1_to_k1.json --mesh_dir booster_assets/robots/K1/meshes --out out/repaired_raw.npz
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from check_penetration import link_hulls, tree_dist  # noqa: E402
from check_sim_collision_geoms import collision_hulls  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402


def densify(hulls, xml_path, mesh_dir, n_faces=1500):
  """Replace each hull's probe points by hull vertices + vertices of the decimated
  visual mesh: a limb crossing another link like a skewer can have all hull
  vertices outside the other hull while its mesh vertices are inside."""
  sys.path.insert(0, os.path.join(HERE, "..", "tools"))
  from mesh_exact import body_meshes
  meshes = body_meshes(xml_path, mesh_dir, test_faces=200, probe_faces=n_faces)
  out = {}
  for n, (V, E) in hulls.items():
    P = np.concatenate([V, meshes[n][0]]) if n in meshes else V
    out[n] = (P, E)
  return out


def union_hulls(xml_path, mesh_dir, max_faces):
  """Per-link hull of visual mesh + collision geoms: clearing it clears both the
  rendered robot and the geometry MuJoCo collides."""
  vis = link_hulls(xml_path, mesh_dir, max_faces=max_faces)
  col = collision_hulls(xml_path, mesh_dir)  # [0] = dense surface samples of the collision geoms
  out = {}
  for n in set(vis) | set(col):
    pts = np.concatenate([h[0] for h in (vis.get(n), col.get(n)) if h is not None])
    hv = ConvexHull(pts)
    v = hv.points[hv.vertices]
    cell = 0.003
    while True:
      _, keep = np.unique(np.round(v / cell), axis=0, return_index=True)
      h2 = ConvexHull(v[keep])
      if len(h2.equations) <= max_faces:
        break
      cell *= 1.3
    probes = h2.points[h2.vertices]
    if n in col:  # keep the collision geoms' surface samples as probes too
      probes = np.concatenate([probes, col[n][0]])
    out[n] = (probes, h2.equations)
  return out
from k1_kinematics import MjcfKinematics  # noqa: E402
from numpy_ik_preview import (  # noqa: E402
  DEFAULT_Q, Collision, FastFK, Problem, exp_so3, gmr_targets, human_frames, log_so3, resample_human, tasks_from_table,
)

NV = 28  # 3 root pos + 3 root rot + 22 joints


def all_pairs(kin, hulls):
  """Non-adjacent link pairs, minus pairs whose hulls already overlap in the default pose."""
  names = sorted(hulls)
  q0 = np.array([[DEFAULT_Q.get(n, 0.0) for n in kin.joint_names]])
  p0 = kin.fk(np.array([[0, 0, 0.545]]), np.array([[1.0, 0, 0, 0]]), q0)
  pairs, structural = [], []
  fk0 = FastFK(kin, names)
  for a, b in itertools.combinations(names, 2):
    if tree_dist(kin, a, b) <= 2:
      # parent/child, or two links sharing a joint housing (e.g. trunk / hip-roll):
      # their convex hulls touch through mesh concavities without the meshes
      # touching (verified with an exact mesh test); checked exactly afterwards
      continue
    c = Collision(fk0, hulls, [(a, b)], margin=0.0, weight=1.0)
    r = c({n: (p0[n][0], p0[n][1]) for n in names}, np.array([[0, 0, 0.545]]), np.eye(3)[None], jac=False)
    (structural if r.max() > 1e-4 else pairs).append((a, b))
  return pairs, structural


def depth_per_frame(fk, coll, x, chunk=150, horizon=0.02):
  """Max hull penetration depth per frame (m; > 0 penetrating, < 0 clearance),
  saturated at -horizon for frames whose pairs are all farther than horizon.
  With dense probes (coll.sparse set), a cheap hull-vertex pass picks the frames
  within 2*horizon first and only those are probed densely."""
  T = x[0].shape[0]
  sparse = getattr(coll, "sparse", None)
  if sparse is not None:
    pre = depth_per_frame(fk, sparse, x, chunk, 2 * horizon)
    idx = np.where(pre > -2 * horizon)[0]
    out = np.full(T, -horizon)
    if len(idx):
      sub = [v[idx] for v in x]
      dense = Collision(fk, coll.hulls, coll.pairs, coll.margin, coll.w)
      out[idx] = depth_per_frame(fk, dense, sub, chunk, horizon)
    return out
  out = np.full(T, -horizon)
  w, m = coll.w, coll.margin
  coll.w, coll.margin = 1.0, horizon  # residual = depth + horizon where depth > -horizon
  for a in range(0, T, chunk):
    b = min(a + chunk, T)
    xs = (x[0][a:b], x[1][a:b], x[2][a:b])
    r = coll(fk(*xs), xs[0], xs[1], jac=False)
    if r.shape[1]:
      rm = r.max(1)
      out[a:b] = np.where(rm > 0, rm - horizon, -horizon)
  coll.w, coll.margin = w, m
  return out


def diff_ops(Tw):
  """Sparse velocity/acceleration operators on window variables with 2 fixed frames
  on each side. Rows: velocity for pairs (t,t+1), t=-1..Tw-1 ; acceleration centred
  at t=-1..Tw. Columns: window frames 0..Tw-1."""
  rows_v = []
  for t in range(-1, Tw):
    rows_v.append({t: -1.0, t + 1: 1.0})
  rows_a = []
  for t in range(-1, Tw + 1):
    rows_a.append({t - 1: 1.0, t: -2.0, t + 1: 1.0})

  def build(rows):
    data, ri, ci = [], [], []
    for r, row in enumerate(rows):
      for c, v in row.items():
        if 0 <= c < Tw:
          ri.append(r); ci.append(c); data.append(v)
    D1 = sp.csr_matrix((data, (ri, ci)), shape=(len(rows), Tw))
    return sp.kron(D1, sp.identity(NV), format="csr")

  return build(rows_v), build(rows_a), rows_v, rows_a


def window_state_diffs(ext, rows):
  """Residual values of difference rows on the extended window (2 fixed frames each side)."""
  pos, rot, q = ext
  off = 2
  out = []
  for row in rows:
    items = sorted(row.items())
    if len(items) == 2:  # velocity: x_{t+1} - x_t
      (t0, _), (t1, _) = items
      i0, i1 = t0 + off, t1 + off
      out.append(np.concatenate([pos[i1] - pos[i0], log_so3(rot[i0].T @ rot[i1]), q[i1] - q[i0]]))
    else:  # acceleration: (x_{t+1}-x_t) - (x_t-x_{t-1})
      (tm, _), (t0, _), (tp, _) = items
      im, i0, ip = tm + off, t0 + off, tp + off
      v1 = np.concatenate([pos[ip] - pos[i0], log_so3(rot[i0].T @ rot[ip]), q[ip] - q[i0]])
      v0 = np.concatenate([pos[i0] - pos[im], log_so3(rot[im].T @ rot[i0]), q[i0] - q[im]])
      out.append(v1 - v0)
  return np.concatenate(out)


def near_pairs(fk, hulls, pairs, xs, pad=0.05):
  """Pairs whose bounding spheres come within pad of each other in frames xs."""
  P = fk(*xs)
  cen = {n: h[0].mean(0) for n, h in hulls.items()}
  rad = {n: np.linalg.norm(h[0] - cen[n], axis=1).max() for n, h in hulls.items()}
  out = []
  for a_, b_ in pairs:
    ca = P[a_][0] + np.einsum("tij,j->ti", P[a_][1], cen[a_])
    cb = P[b_][0] + np.einsum("tij,j->ti", P[b_][1], cen[b_])
    if (np.linalg.norm(ca - cb, axis=1) < rad[a_] + rad[b_] + pad).any():
      out.append((a_, b_))
  return out


LIMB_JOINTS = {  # joint name -> (delta options) used to build escape seeds
  "left": {"aaleft_shoulder_pitch_joint": 0, "left_shoulder_roll_joint": 1, "left_elbow_pitch_joint": 2, "left_elbow_yaw_joint": 3},
  "right": {"aaright_shoulder_pitch_joint": 0, "right_shoulder_roll_joint": 1, "right_elbow_pitch_joint": 2, "right_elbow_yaw_joint": 3},
}
# (shoulder pitch, shoulder roll "away from body", elbow pitch, elbow "flex") deltas in rad
ARM_SEEDS = [(-0.5, 0, 0, 0), (0.5, 0, 0, 0), (0, 0.3, 0, 0), (0, 0, 0, 0.6), (-0.5, 0.3, 0, 0), (0.5, 0.3, 0, 0),
             (-0.8, 0.2, 0, 0.4), (0, 0, 0.6, 0), (0, 0, -0.6, 0)]
LEG_SEEDS = [(0.12, 0.0), (0.12, 0.25), (0.12, -0.25), (0.2, 0.0)]  # (hip roll outward, hip yaw)


def escape_seeds(names, colliding_links, Tw):
  """Smooth (sin^2-tapered over the window) joint offsets for the limbs involved."""
  taper = np.sin(np.linspace(0, np.pi, Tw)) ** 2
  seeds = []
  for side in ("left", "right"):
    sg = 1.0 if side == "left" else -1.0
    if any(l.startswith(side) and "elbow" in l for l in colliding_links):
      for sp_, sr, ep, ef in ARM_SEEDS:
        dq = np.zeros(len(names))
        dq[names.index(f"aa{side}_shoulder_pitch_joint")] = sp_
        dq[names.index(f"{side}_shoulder_roll_joint")] = sg * sr
        dq[names.index(f"{side}_elbow_pitch_joint")] = ep
        dq[names.index(f"{side}_elbow_yaw_joint")] = -sg * ef
        seeds.append(dq)
    if any(l.startswith(side) and ("ankle" in l or "knee" in l) for l in colliding_links):
      for hr, hy in LEG_SEEDS:
        dq = np.zeros(len(names))
        dq[names.index(f"{side}_hip_roll_joint")] = sg * hr
        dq[names.index(f"{side}_hip_yaw_joint")] = sg * hy
        seeds.append(dq)
  return [taper[:, None] * s_[None] for s_ in seeds]


def repair_window(tasks, fk, hulls_opt, hulls_chk, pairs, x, tgt_all, a, b, q_ref, lo, hi, vmax, args):
  """Optimise the window; if it stays penetrating, retry from escape seeds."""
  T = x[0].shape[0]
  a, b = max(a, 2), min(b, T - 2)
  base = [v.copy() for v in x]
  res, it = _repair_window(tasks, fk, hulls_opt, hulls_chk, pairs, x, tgt_all, a, b, q_ref, lo, hi, vmax, args)
  if res <= 0.0 or not args.seeds:  # no penetration left (clearance may be < target)
    return res, it
  # which links collide in the best attempt so far
  xs = (x[0][a:b], x[1][a:b], x[2][a:b])
  P = fk(*xs)
  links = set()
  for pr in near_pairs(fk, hulls_chk, pairs, xs):
    c = Collision(fk, hulls_chk, [pr], margin=0.0, weight=1.0)
    if c(P, xs[0], xs[1], jac=False).max() > 0:
      links |= set(pr)
  best = (res, [v[a:b].copy() for v in x])
  names = list(fk.kin.joint_names)
  seeds = escape_seeds(names, links, b - a)
  screened = []
  full_iter = args.max_iter
  for k, dq in enumerate(seeds):  # quick screening: a few iterations per seed
    trial = [v.copy() for v in base]
    trial[2][a:b] = np.clip(trial[2][a:b] + dq, lo, hi)
    args.max_iter = args.seed_screen_iter
    r_k, _ = _repair_window(tasks, fk, hulls_opt, hulls_chk, pairs, trial, tgt_all, a, b, q_ref, lo, hi, vmax, args)
    args.max_iter = full_iter
    screened.append((r_k, k, trial))
    if r_k < best[0]:
      best = (r_k, [v[a:b].copy() for v in trial])
    if r_k <= -args.target_clearance:
      break
  k = len(screened)
  if best[0] > -args.target_clearance and screened:
    r0, k0, trial = min(screened, key=lambda z: z[0])  # continue the most promising seed
    r_k, _ = _repair_window(tasks, fk, hulls_opt, hulls_chk, pairs, trial, tgt_all, a, b, q_ref, lo, hi, vmax, args)
    if r_k < best[0]:
      best = (r_k, [v[a:b].copy() for v in trial])
  for v, w_ in zip(x, best[1]):
    v[a:b] = w_
  return best[0], f"{it} + seeds({k + 1})"


def _repair_window(tasks, fk, hulls_opt, hulls_chk, pairs, x, tgt_all, a, b, q_ref, lo, hi, vmax, args):
  """Jointly optimise frames [a, b) with frames a-2, a-1, b, b+1 fixed."""
  T = x[0].shape[0]
  a, b = max(a, 2), min(b, T - 2)
  Tw = b - a
  xs = (x[0][a:b], x[1][a:b], x[2][a:b])
  npairs = near_pairs(fk, hulls_chk, pairs, xs)
  coll = Collision(fk, hulls_opt, npairs, margin=args.margin, weight=args.w_col)
  chk = Collision(fk, hulls_chk, npairs, margin=0.0, weight=1.0)
  prob = Problem(fk, tasks, coll)
  ext_idx = np.arange(a - 2, b + 2)
  pos, rot, q = x[0][ext_idx].copy(), x[1][ext_idx].copy(), x[2][ext_idx].copy()
  tgt = {k: (v[0][a:b], v[1][a:b]) for k, v in tgt_all.items()}
  Dv, Da, rows_v, rows_a = diff_ops(Tw)
  joint_mask_v = np.tile(np.r_[np.zeros(6), np.ones(22)], Tw + 1).astype(bool)  # joints: per-axis limits
  w_lim_rows = np.tile(np.r_[np.full(6, args.w_lim_root), np.full(22, args.w_lim)], Tw + 1)
  vmax_rows = np.tile(np.r_[np.full(6, np.inf), vmax], Tw + 1)
  nrow = Tw + 1
  root_lin_lim, root_ang_lim = args.root_lin_max / args.fps_, args.root_ang_max / args.fps_

  def root_norm_terms(rv_):
    """Residuals / unit directions of the root speed-norm limits per velocity row."""
    V = rv_.reshape(nrow, NV)
    out = []
    for sl, lim in ((slice(0, 3), root_lin_lim), (slice(3, 6), root_ang_lim)):
      n = np.linalg.norm(V[:, sl], axis=1)
      over = np.clip(n - lim, 0, None)
      u = V[:, sl] / np.maximum(n, 1e-12)[:, None]
      out.append((sl, over, u))
    return out
  qref = q_ref[a:b]
  root_p_ref, root_R_ref = pos[2:-2].copy(), rot[2:-2].copy()  # anchor the root to its input path
  lam = args.damping

  def root_prox(pos_, rot_):
    rp = pos_[2:-2] - root_p_ref
    rr = log_so3(np.swapaxes(root_R_ref, -1, -2) @ rot_[2:-2])
    return rp, rr

  def total_cost(pos_, rot_, q_):
    xw_ = (pos_[2:-2], rot_[2:-2], q_[2:-2])
    r_ = prob(xw_, tgt, jac=False)
    c = float((r_ ** 2).sum()) + args.w_prox ** 2 * float(((xw_[2] - qref) ** 2).sum())
    rp_, rr_ = root_prox(pos_, rot_)
    c += args.w_root_pos ** 2 * float((rp_ ** 2).sum()) + args.w_root_rot ** 2 * float((rr_ ** 2).sum())
    ext_ = (pos_, rot_, q_)
    rv_ = window_state_diffs(ext_, rows_v)
    ra_ = window_state_diffs(ext_, rows_a)
    c += args.w_vel ** 2 * float((rv_ ** 2).sum()) + args.w_acc ** 2 * float((ra_ ** 2).sum())
    ov = np.where(joint_mask_v, np.clip(np.abs(rv_) - vmax_rows, 0, None), 0.0)
    c += float(((w_lim_rows * ov) ** 2).sum())
    for _, over, _u in root_norm_terms(rv_):
      c += args.w_lim_root ** 2 * float((over ** 2).sum())
    return c

  cur = total_cost(pos, rot, q)
  for it in range(args.max_iter):
    xw = (pos[2:-2], rot[2:-2], q[2:-2])
    r_t, J_t = prob(xw, tgt)                                  # tracking + collision, per frame
    blocks = [J_t[i].T @ J_t[i] for i in range(Tw)]
    H = sp.block_diag([sp.csr_matrix(b_) for b_ in blocks], format="csr")
    g = np.concatenate([J_t[i].T @ r_t[i] for i in range(Tw)])
    # prox on joints
    P = np.tile(np.r_[np.zeros(6), np.full(22, args.w_prox ** 2)], Tw)
    H = H + sp.diags(P)
    g = g + np.concatenate([np.r_[np.zeros(6), args.w_prox ** 2 * (xw[2][i] - qref[i])] for i in range(Tw)])
    # root anchored to its input path
    rp, rr = root_prox(pos, rot)
    H = H + sp.diags(np.tile(np.r_[np.full(3, args.w_root_pos ** 2), np.full(3, args.w_root_rot ** 2), np.zeros(22)], Tw))
    g = g + np.concatenate([np.r_[args.w_root_pos ** 2 * rp[i], args.w_root_rot ** 2 * rr[i], np.zeros(22)] for i in range(Tw)])
    # smoothness
    ext = (pos, rot, q)
    rv = window_state_diffs(ext, rows_v)
    ra = window_state_diffs(ext, rows_a)
    H = H + args.w_vel ** 2 * (Dv.T @ Dv) + args.w_acc ** 2 * (Da.T @ Da)
    g = g + args.w_vel ** 2 * (Dv.T @ rv) + args.w_acc ** 2 * (Da.T @ ra)
    # joint velocity limits (soft, one-sided)
    over = np.abs(rv) - vmax_rows
    act = joint_mask_v & (over > 0)
    if act.any():
      wv = np.where(act, w_lim_rows ** 2, 0.0)
      H = H + Dv.T @ sp.diags(wv) @ Dv
      g = g + Dv.T @ (wv * np.sign(rv) * np.clip(over, 0, None))
    # root speed-norm limits (Gauss-Newton on r = w (|v| - lim), dr/dv = w u^T)
    blocks_r, grad_r = [], np.zeros_like(rv)
    rows_i, cols_i, vals = [], [], []
    for sl, over_n, u in root_norm_terms(rv):
      for k in np.where(over_n > 0)[0]:
        idx = k * NV + np.arange(sl.start, sl.stop)
        M = args.w_lim_root ** 2 * np.outer(u[k], u[k])
        for i_ in range(3):
          for j_ in range(3):
            rows_i.append(idx[i_]); cols_i.append(idx[j_]); vals.append(M[i_, j_])
        grad_r[idx] += args.w_lim_root ** 2 * over_n[k] * u[k]
    if vals:
      Mr = sp.csr_matrix((vals, (rows_i, cols_i)), shape=(rv.size, rv.size))
      H = H + Dv.T @ Mr @ Dv
      g = g + Dv.T @ grad_r
    for _ in range(8):  # Levenberg-Marquardt: accept only steps that lower the cost
      dx = -spsolve((H + lam * sp.identity(H.shape[0])).tocsc(), g).reshape(Tw, NV)
      pos_n, rot_n, q_n = pos.copy(), rot.copy(), q.copy()
      pos_n[2:-2] += dx[:, :3]
      rot_n[2:-2] = rot[2:-2] @ exp_so3(dx[:, 3:6])
      q_n[2:-2] = np.clip(q[2:-2] + dx[:, 6:], lo, hi)
      new = total_cost(pos_n, rot_n, q_n)
      if new < cur:
        pos, rot, q, cur = pos_n, rot_n, q_n, new
        lam = max(lam * 0.3, 1e-3)
        break
      lam *= 10.0
    if it % 5 == 4 or it == args.max_iter - 1:
      dep = depth_per_frame(fk, chk, (pos[2:-2], rot[2:-2], q[2:-2]))
      rv_c = window_state_diffs((pos, rot, q), rows_v)
      over_v = np.where(joint_mask_v, np.abs(rv_c) - vmax_rows, -1.0).max()
      over_root = max(t_[1].max() for t_ in root_norm_terms(rv_c))
      if dep.max() <= -args.target_clearance and over_v <= 0.004 and over_root <= 0.001:
        break
      if it % 10 == 9 and coll.w < args.w_col_max:
        coll.w = min(coll.w * 3.0, args.w_col_max)  # escalate (capped) until collision-free
        cur = total_cost(pos, rot, q)
  x[0][a:b], x[1][a:b], x[2][a:b] = pos[2:-2], rot[2:-2], q[2:-2]
  dep = depth_per_frame(fk, chk, (pos[2:-2], rot[2:-2], q[2:-2]))
  return float(dep.max()), it + 1


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", required=True)
  ap.add_argument("--bvh", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--ik_config", required=True)
  ap.add_argument("--mesh_dir", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--detect_clearance", type=float, default=0.003, help="repair frames closer than this [m]")
  ap.add_argument("--target_clearance", type=float, default=0.004)
  ap.add_argument("--margin", type=float, default=0.008, help="clearance requested in the objective [m]")
  ap.add_argument("--window_s", type=float, default=0.4)
  ap.add_argument("--w_col", type=float, default=300.0)
  ap.add_argument("--w_col_max", type=float, default=3000.0)
  ap.add_argument("--w_vel", type=float, default=2.0)
  ap.add_argument("--w_acc", type=float, default=8.0)
  ap.add_argument("--w_lim", type=float, default=50.0)
  ap.add_argument("--w_lim_root", type=float, default=500.0)
  ap.add_argument("--w_root_pos", type=float, default=60.0, help="keep the root near its input path [1/m]")
  ap.add_argument("--w_root_rot", type=float, default=20.0)
  ap.add_argument("--w_prox", type=float, default=1.0)
  ap.add_argument("--damping", type=float, default=0.5)
  ap.add_argument("--max_iter", type=int, default=40)
  ap.add_argument("--rounds", type=int, default=6)
  ap.add_argument("--max_window_s", type=float, default=1.2)
  ap.add_argument("--dense_probes", type=int, default=1, help="probe with mesh vertices too (catches skewer crossings)")
  ap.add_argument("--root_lin_max", type=float, default=3.0, help="root speed limit in the repair [m/s]")
  ap.add_argument("--root_ang_max", type=float, default=16.0, help="root angular speed limit [rad/s]")
  ap.add_argument("--seed_screen_iter", type=int, default=10)
  ap.add_argument("--win_range", type=float, nargs=2, default=None, help="only repair windows centred in [a, b) s")
  ap.add_argument("--hulls", choices=["visual", "union"], default="union",
                  help="union = visual mesh + collision geoms (clears render and physics)")
  ap.add_argument("--seeds", type=int, default=1, help="1: retry stubborn windows from escape seeds")
  ap.add_argument("--vel_limit_arm", type=float, default=30.0)
  ap.add_argument("--vel_limit_leg", type=float, default=20.0)
  ap.add_argument("--limit_factor", type=float, default=0.9)
  args = ap.parse_args()

  d = np.load(args.input)
  fps = float(d["fps"])
  names = [str(n) for n in d["joint_names"]]
  kin = MjcfKinematics(args.robot_xml)
  assert names == kin.joint_names
  cfg = json.load(open(args.ik_config))
  build = union_hulls if args.hulls == "union" else link_hulls
  hulls = build(args.robot_xml, args.mesh_dir, max_faces=400)  # identical to the checker
  pairs, structural = all_pairs(kin, hulls)
  print(f"{len(pairs)} link pairs checked; skipped (overlap already in the default pose): {structural}")
  fk = FastFK(kin, sorted(set(hulls) | {t[0] for t in tasks_from_table(cfg["ik_match_table2"])}))
  coll = Collision(fk, hulls, pairs, margin=args.margin, weight=args.w_col)  # detection / verification
  hulls_opt = build(args.robot_xml, args.mesh_dir, max_faces=200)
  if args.dense_probes:
    sparse_coll = Collision(fk, hulls, pairs, margin=args.margin, weight=args.w_col)
    hulls = densify(hulls, args.robot_xml, args.mesh_dir)
    hulls_opt = densify(hulls_opt, args.robot_xml, args.mesh_dir, n_faces=800)
    coll = Collision(fk, hulls, pairs, margin=args.margin, weight=args.w_col)
    coll.sparse = sparse_coll
  tasks = tasks_from_table(cfg["ik_match_table2"])

  H, f_in = human_frames(args.bvh, 0.0, None)
  if abs(f_in - fps) > 1e-6:
    H = resample_human(H, f_in, fps)
  tgt_all = gmr_targets(H, cfg)
  T = d["dof_pos"].shape[0]
  assert next(iter(tgt_all.values()))[0].shape[0] == T, "motion and BVH lengths differ"

  lo = np.array([kin.joint_limits[n][0] for n in names]); hi = np.array([kin.joint_limits[n][1] for n in names])
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.limit_factor
  lo, hi = mid - half, mid + half
  is_leg = np.array([("hip" in n or "knee" in n or "ankle" in n) for n in names])
  vmax = np.where(is_leg, args.vel_limit_leg, args.vel_limit_arm) / fps

  x = [d["root_pos"].copy(), R.from_quat(d["root_quat_wxyz"], scalar_first=True).as_matrix(), d["dof_pos"].copy()]

  def save(path):
    np.savez(path, fps=fps, root_pos=x[0], root_quat_wxyz=R.from_matrix(x[1]).as_quat(scalar_first=True),
             dof_pos=x[2], joint_names=np.array(names), source=str(d["source"]),
             frame_err=d["frame_err"] if "frame_err" in d.files else np.zeros(T))
  q_ref = d["dof_pos"].copy()
  w = int(round(args.window_s * fps))
  tic = time.time()
  args.fps_ = fps

  def root_speed_bad():
    v = np.linalg.norm(np.diff(x[0], axis=0), axis=1) * fps
    w_ = np.linalg.norm(R.from_matrix(x[1][1:] @ np.swapaxes(x[1][:-1], 1, 2)).as_rotvec(), axis=1) * fps
    bad_ = np.zeros(T, bool)
    bad_[1:] |= (v > args.root_lin_max * 1.02) | (w_ > args.root_ang_max * 1.02)
    return bad_

  dep = depth_per_frame(fk, coll, x)
  for rnd in range(args.rounds):
    rs = root_speed_bad()
    bad = np.where((dep > -args.detect_clearance) | rs)[0]
    if rs.any():
      print(f"   root speed above limit on {rs.sum()} frames")
    print(f"round {rnd}: {len(bad)} frames with clearance < {args.detect_clearance * 1000:.0f} mm "
          f"(penetrating: {(dep > 0).sum()}, max depth {max(dep.max(), 0) * 1000:.1f} mm)  [{time.time() - tic:.0f}s]")
    if len(bad) == 0:
      break
    # windows
    wins, s, e = [], bad[0] - w, bad[0] + w + 1
    for t in bad[1:]:
      if t - w <= e:
        e = t + w + 1
      else:
        wins.append((s, e)); s, e = t - w, t + w + 1
    wins.append((s, e))
    split = []
    mw = int(round(args.max_window_s * fps))
    for a, b in wins:  # long windows -> consecutive pieces (each uses the repaired previous one as boundary)
      while b - a > mw:
        split.append((a, a + mw)); a += mw
      split.append((a, b))
    if args.win_range:
      r0_, r1_ = int(args.win_range[0] * fps), int(args.win_range[1] * fps)
      split = [(a, b) for a, b in split if r0_ <= (a + b) // 2 < r1_]
    for a, b in split:
      a, b = max(2, a), min(T - 2, b)
      res, iters = repair_window(tasks, fk, hulls_opt, hulls, pairs, x, tgt_all, a, b, q_ref, lo, hi, vmax, args)
      print(f"   window {a / fps:6.2f}-{b / fps:6.2f}s: worst clearance {-res * 1000:+.1f} mm after {iters} it")
      dep[a:b] = depth_per_frame(fk, coll, [v[a:b] for v in x])  # only these frames changed
      save(args.out + ".partial.npz")
    if args.win_range:
      lo_, hi_ = int(args.win_range[0] * fps), int(args.win_range[1] * fps)
      if not ((dep[lo_:hi_] > -args.detect_clearance) | root_speed_bad()[lo_:hi_]).any():
        break
  dep = depth_per_frame(fk, coll, x)  # full re-check
  dq = np.abs(np.diff(x[2], axis=0)) * fps
  v_root = np.linalg.norm(np.diff(x[0], axis=0), axis=1) * fps
  print(f"final: root speed max {v_root.max():.2f} m/s; penetrating frames {(dep > 0).sum()}, min clearance {-dep.max() * 1000:+.1f} mm; "
        f"max joint speed arm {dq[:, ~is_leg].max():.1f} / leg {dq[:, is_leg].max():.1f} rad/s; "
        f"mean |q - q_in| {np.abs(x[2] - q_ref).mean():.4f} rad, frames changed {(np.abs(x[2] - q_ref).max(1) > 1e-4).mean():.1%}")
  save(args.out)
  print(f"saved {args.out}")


if __name__ == "__main__":
  main()
