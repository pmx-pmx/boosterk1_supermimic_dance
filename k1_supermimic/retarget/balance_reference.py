"""Make a feet-planted K1 motion statically/dynamically balanceable on fixed feet.

Input: a feet-flat npz (``flatten_feet.py`` output; the original motion is never
touched). The deep bows of nailong_laugh_v10 put the whole-body COM beyond the toes
(COM at 100-108 % of the foot length at the bow peaks, ZMP up to 160 %): no policy
can hold that pose with the feet fixed, so the trained policies either stepped /
slid the feet (forward creep, feet inward) or refused to bow.

This script applies the human "hip strategy": during a bow the pelvis moves
backwards (and down where the legs need it) so that the COM and the ZMP stay inside
the support area, while
  * trunk orientation, head and arm joints are unchanged (the upper body looks the
    same; the bow angle is kept),
  * both feet keep exactly their planted poses (leg joints re-solved by IK).
The backward shift is per-frame minimal, then smoothed in time; ZMP is recomputed
with inverse dynamics and the shift is increased where it is still outside the
limit (a few global passes).

Usage:
  python -I balance_reference.py --input motions/x_feetflat.npz --robot_xml <k1_22dof_mjlab.xml> \
     --output motions/x_feetflat_balanced.npz [--csv motions/x_feetflat_balanced.csv]
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from flatten_feet import BOOSTER_CSV_NAME, LEG, SIDES, W_TASK, rot_err

FOOT_AXIS_BAND = 0.003  # sole points: within 3 mm of the lowest mesh point


def gauss_smooth(x: np.ndarray, w: int) -> np.ndarray:
  g = np.exp(-0.5 * (np.arange(-2 * w, 2 * w + 1) / (w / 2)) ** 2)
  return np.convolve(np.pad(x, 2 * w, mode="edge"), g / g.sum(), "valid")


def smooth_cover(x: np.ndarray, w: int) -> np.ndarray:
  """Smooth curve >= x (running max over +-w, Gaussian, then max with x)."""
  pad = np.pad(x, w, mode="edge")
  mx = np.array([pad[i:i + 2 * w + 1].max() for i in range(len(x))])
  g = np.exp(-0.5 * (np.arange(-2 * w, 2 * w + 1) / (w / 2)) ** 2)
  sm = np.convolve(np.pad(mx, 2 * w, mode="edge"), g / g.sum(), "valid")
  return np.maximum(sm, x)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--input", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--output", required=True)
  ap.add_argument("--csv", default=None)
  ap.add_argument("--report", default=None)
  ap.add_argument("--com_max", type=float, default=0.60, help="max COM position along the foot (0 heel, 1 toe)")
  ap.add_argument("--zmp_max", type=float, default=0.85, help="max ZMP position along the foot (0 heel, 1 toe)")
  ap.add_argument("--zmp_min", type=float, default=0.10, help="min ZMP position (do not push it behind the heel)")
  ap.add_argument("--smooth_s", type=float, default=0.3, help="time scale of the shift smoothing [s]")
  ap.add_argument("--passes", type=int, default=6, help="global ZMP passes")
  ap.add_argument("--iters", type=int, default=100)
  ap.add_argument("--soft_limit_factor", type=float, default=0.9)
  args = ap.parse_args()

  src = np.load(args.input, allow_pickle=False)
  fps = float(np.asarray(src["fps"]).ravel()[0])
  dt = 1.0 / fps
  names = [str(n) for n in src["joint_names"]]
  root_pos0 = src["root_pos_w"].astype(float)
  root_quat = src["root_quat_w"].astype(float)
  dof_src = src["joint_pos"].astype(float)
  T = len(dof_src)

  m = mujoco.MjModel.from_xml_path(args.robot_xml)
  d = mujoco.MjData(m)
  jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
  assert jnames == names, "joint order of the npz differs from the MJCF"
  jid = {n: i for i, n in enumerate(names)}
  lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
  s_mid, s_half = (lo + hi) / 2, (hi - lo) / 2 * args.soft_limit_factor
  ik_lo = np.minimum(s_mid - s_half, dof_src)
  ik_hi = np.maximum(s_mid + s_half, dof_src)
  trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")

  feet = {}
  for s in SIDES:
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
    geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_collision")
    mid = m.geom_dataid[geom]
    verts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    gr = np.zeros(9)
    mujoco.mju_quat2Mat(gr, m.geom_quat[geom])
    vb = verts @ gr.reshape(3, 3).T + m.geom_pos[geom]
    cols = [jid[f"{s}_{j}_joint"] for j in LEG]
    feet[s] = dict(body=body, verts=vb, cols=cols, dofs=[6 + c for c in cols])

  def set_frame(rp, rq, q):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rp, rq, q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)

  # planted foot poses (targets) and the support interval along the heading
  tgt = {s: [None] * T for s in SIDES}
  fwd = np.zeros((T, 2))
  sup = np.zeros((T, 2))  # [heel, toe] along fwd
  for k in range(T):
    set_frame(root_pos0[k], root_quat[k], dof_src[k])
    x = d.xmat[trunk].reshape(3, 3)[:2, 0]
    fwd[k] = x / np.linalg.norm(x)
    pts = []
    for s in SIDES:
      b = feet[s]["body"]
      p, r = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
      tgt[s][k] = (p, r)
      w = feet[s]["verts"] @ r.T + p
      w = w[w[:, 2] < w[:, 2].min() + FOOT_AXIS_BAND]
      pts.append(w[:, :2] @ fwd[k])
    pts = np.concatenate(pts)
    sup[k] = pts.min(), pts.max()
  L = sup[:, 1] - sup[:, 0]
  # double support with both feet planted: feet still (the ZMP limits only apply there)
  fsp = np.max([np.linalg.norm(np.gradient(np.array([tgt[s][k][0] for k in range(T)]), dt, axis=0), axis=1)
                for s in SIDES], axis=0)
  fz = np.max([np.array([tgt[s][k][0][2] for k in range(T)]) for s in SIDES], axis=0)
  planted = (fsp < 1e-3) & (fz < fz.min() + 0.002)
  planted = np.convolve(planted.astype(float), np.ones(5) / 5, "same") > 0.999  # away from phase edges
  mg = float(np.sum(m.body_mass) * -m.opt.gravity[2])

  jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

  def solve_frame(k, rp, q):
    """Leg IK: both feet at their planted poses for root position rp."""
    q = q.copy()
    for _ in range(args.iters):
      set_frame(rp, root_quat[k], q)
      done = True
      for s in SIDES:
        f = feet[s]
        b = f["body"]
        p_t, r_t = tgt[s][k]
        e = np.concatenate([p_t - d.xpos[b], rot_err(r_t, d.xmat[b].reshape(3, 3))])
        if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
          continue
        done = False
        mujoco.mj_jacBody(m, d, jacp, jacr, b)
        J = np.vstack([jacp[:, f["dofs"]], jacr[:, f["dofs"]]])
        Jw, ew = W_TASK[:, None] * J, W_TASK * e
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(6), ew)
        dq *= min(1.0, 0.1 / max(np.abs(dq).max(), 1e-12))
        c = f["cols"]
        q[c] = np.clip(q[c] + dq, ik_lo[k, c], ik_hi[k, c])
      if done:
        break
    set_frame(rp, root_quat[k], q)
    res = max(np.linalg.norm(tgt[s][k][0] - d.xpos[feet[s]["body"]]) for s in SIDES)
    above = max(d.xpos[feet[s]["body"]][2] - tgt[s][k][0][2] for s in SIDES)
    com = d.subtree_com[1][:2] @ fwd[k]
    return q, res, above, (com - sup[k, 0]) / L[k]

  def root_of(k, shift, dz):
    rp = root_pos0[k].copy()
    rp[:2] -= shift * fwd[k]
    rp[2] -= dz
    return rp

  def solve_all(shift, dz):
    dof = dof_src.copy()
    res, above, com = np.zeros(T), np.zeros(T), np.zeros(T)
    for k in range(T):
      dof[k], res[k], above[k], com[k] = solve_frame(k, root_of(k, shift[k], dz[k]), dof_src[k])
    return dof, res, above, com

  def zmp_ratio(shift, dz, dof):
    qs = np.zeros((T, m.nq))
    for k in range(T):
      qs[k, :3], qs[k, 3:7], qs[k, 7:] = root_of(k, shift[k], dz[k]), root_quat[k], dof[k]
    V = np.zeros((T, m.nv))
    for k in range(T - 1):
      mujoco.mj_differentiatePos(m, V[k], dt, qs[k], qs[k + 1])
    V[-1] = V[-2]
    box = lambda x: np.apply_along_axis(lambda c: np.convolve(np.pad(c, 2, mode="edge"), np.ones(5) / 5, "valid"), 0, x)  # noqa: E731
    V = box(V)
    A = box(np.gradient(V, dt, axis=0))
    z = np.full(T, np.nan)
    for k in range(T):
      d.qpos[:], d.qvel[:], d.qacc[:] = qs[k], V[k], A[k]
      mujoco.mj_inverse(m, d)
      F = d.qfrc_inverse[:3]
      if F[2] < 0.5 * mg or not planted[k]:
        continue
      Tq = d.xmat[1].reshape(3, 3) @ d.qfrc_inverse[3:6]
      p = d.xpos[1]
      c = np.array([p[0] - (Tq[1] + p[2] * F[0]) / F[2], p[1] + (Tq[0] - p[2] * F[1]) / F[2]])
      z[k] = (c @ fwd[k] - sup[k, 0]) / L[k]
    return z

  def zmp_stats(z):
    v = z[~np.isnan(z)]
    return dict(frames=int(len(v)), min=round(float(v.min()), 3), p1=round(float(np.percentile(v, 1)), 3),
                p99=round(float(np.percentile(v, 99)), 3), max=round(float(v.max()), 3),
                frames_beyond_toe=int((v > 1).sum()), frames_behind_heel=int((v < 0).sum()))

  w = max(1, int(round(args.smooth_s * fps)))
  shift, dz = np.zeros(T), np.zeros(T)

  # 1) static: per-frame minimal backward shift for COM <= com_max
  need = np.zeros(T)
  _, _, _, com0 = solve_all(shift, dz)
  for k in np.nonzero((com0 > args.com_max) & planted)[0]:
    s_k, q = 0.0, dof_src[k]
    for _ in range(12):
      q, _, _, c = solve_frame(k, root_of(k, s_k, 0.0), q)
      if c <= args.com_max:
        break
      s_k += (c - args.com_max) * L[k] / 0.8  # root shift moves the COM by ~0.8x
    need[k] = s_k
  shift = smooth_cover(need, w)

  # 2) reach (lower root where a leg cannot reach) + 3) dynamic ZMP passes
  hist = []
  for it in range(args.passes):
    for _ in range(3):
      dof, res, above, com = solve_all(shift, dz)
      miss = np.where(above > 0.001, above, 0.0)
      if miss.max() <= 0:
        break
      dz = dz + smooth_cover(miss, w) + (miss > 0) * 1e-4
    z = zmp_ratio(shift, dz, dof)
    ok = ~np.isnan(z)
    over = np.where(ok & (z > args.zmp_max), (z - args.zmp_max) * L, 0.0)
    under = np.where(ok & (z < args.zmp_min), (args.zmp_min - z) * L, 0.0)
    hist.append(dict(pass_=it, zmp_max=round(float(np.nanmax(z)), 3), zmp_min=round(float(np.nanmin(z)), 3),
                     frames_over=int((over > 0).sum()), frames_under=int((under > 0).sum()),
                     com_max=round(float(com.max()), 3), shift_max_m=round(float(shift.max()), 4),
                     root_dz_max_m=round(float(dz.max()), 4), ik_res_max_m=round(float(res.max()), 5)))
    print(hist[-1])
    if over.max() <= 0 and under.max() <= 0:
      break
    # ZMP ahead: more backward shift there; ZMP behind the heel: less shift
    # signed: ZMP ahead of zmp_max -> pelvis further back; behind zmp_min -> forward
    shift = shift + 0.6 * gauss_smooth(over - under, max(1, w // 3))

  root_pos = np.stack([root_of(k, shift[k], dz[k]) for k in range(T)])
  root_lin_vel = np.gradient(root_pos, dt, axis=0)
  dof_vel = np.gradient(dof, dt, axis=0)

  rep = dict(input=args.input, output=args.output, frames=T, fps=fps,
             settings=dict(com_max=args.com_max, zmp_max=args.zmp_max, zmp_min=args.zmp_min, smooth_s=args.smooth_s),
             planted_double_support_frames=int(planted.sum()),
             source=dict(com_ratio_max=round(float(com0[planted].max()), 3), frames_com_over_1=int((com0[planted] > 1).sum()),
                         zmp=zmp_stats(zmp_ratio(np.zeros(T), np.zeros(T), dof_src))),
             passes=hist,
             output_stats=dict(com_ratio_max=round(float(com.max()), 3),
                               zmp=zmp_stats(z),
                               root_backward_shift_max_m=round(float(shift.max()), 4),
                               root_lowered_max_m=round(float(dz.max()), 4),
                               foot_ik_residual_max_m=round(float(res.max()), 5)),
             leg_joint_change_max_rad={n: round(float(v), 4) for n, v in zip(names, np.abs(dof - dof_src).max(0)) if v > 1e-6})
  print(json.dumps(rep["output_stats"], indent=2))
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  np.savez(args.output, fps=np.array([fps]), joint_names=np.array(names), joint_pos=dof.astype(np.float32),
           joint_vel=dof_vel.astype(np.float32), root_pos_w=root_pos.astype(np.float32), root_quat_w=src["root_quat_w"],
           root_lin_vel_w=root_lin_vel.astype(np.float32), root_ang_vel_w=src["root_ang_vel_w"])
  rep_path = args.report or os.path.splitext(args.output)[0] + ".balance_report.json"
  with open(rep_path, "w") as fh:
    json.dump(rep, fh, indent=2)
  print(f"saved {args.output}\nsaved {rep_path}")
  if args.csv:
    header = ["root_pos_x", "root_pos_y", "root_pos_z", "root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]
    header += [BOOSTER_CSV_NAME.get(n, n) for n in names]
    rows = np.concatenate([root_pos, root_quat[:, [1, 2, 3, 0]], dof], 1)
    np.savetxt(args.csv, rows, delimiter=",", header=",".join(header), comments="", fmt="%.8f")
    print(f"saved {args.csv}")


if __name__ == "__main__":
  main()
