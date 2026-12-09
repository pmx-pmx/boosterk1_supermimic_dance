"""Post-process a K1 mjlab motion npz: feet flat and planted during stance.

The source npz is NOT modified; a new npz (+ optional Booster CSV) is written.

For every stance phase of each foot (detected from the source motion):
  * foot pitch = roll = 0 (sole parallel to the floor),
  * lowest point of the foot collision mesh at z = 0 (sole on the floor),
  * foot pose held constant over the whole phase: no sliding and no pivoting
    (xy and yaw = those of the first frame of the phase).
Root (trunk) orientation and xy, head and arm joints are kept as they are; only the
6 leg joints per side are re-solved with damped least-squares IK (MuJoCo Jacobians), warm
started from the source pose. Where a nearly straight leg cannot reach the floor,
the root is lowered by the missing height (smoothed, reported). Flight phases keep the source foot trajectory, with
a short blend into and out of each stance phase. Joint velocities are
recomputed; the root angular velocity is copied, the vertical root velocity is
recomputed.

Usage:
  python -I flatten_feet.py --input motions/x.npz --robot_xml <k1_22dof_mjlab.xml> \
     --output motions/x_feetflat.npz [--csv motions/x_feetflat.csv]
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
W_TASK = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])  # IK weights: position [m] vs orientation [rad]
BOOSTER_CSV_NAME = {"aaleft_shoulder_pitch_joint": "left_shoulder_pitch_joint",
                    "aaright_shoulder_pitch_joint": "right_shoulder_pitch_joint"}


def yaw_only(rot: np.ndarray) -> np.ndarray:
  """Rotation about world z with the same heading as rot's x axis."""
  x = rot[:, 0].copy()
  x[2] = 0.0
  x /= np.linalg.norm(x)
  return np.array([[x[0], -x[1], 0.0], [x[1], x[0], 0.0], [0.0, 0.0, 1.0]])


def rot_err(r_target: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
  """World-frame rotation vector taking r_cur to r_target."""
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, (r_target @ r_cur.T).ravel())
  v = np.zeros(3)
  mujoco.mju_quat2Vel(v, q, 1.0)
  return v


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
  """[start, end) runs of True."""
  out, start = [], None
  for i, m in enumerate(np.append(mask, False)):
    if m and start is None:
      start = i
    elif not m and start is not None:
      out.append((start, i))
      start = None
  return out


def clean_mask(mask: np.ndarray, min_gap: int, min_len: int) -> np.ndarray:
  mask = mask.copy()
  for a, b in segments(~mask):  # close short flight gaps
    if b - a < min_gap and a > 0 and b < len(mask):
      mask[a:b] = True
  for a, b in segments(mask):  # drop short stance blips
    if b - a < min_len:
      mask[a:b] = False
  return mask


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--input", required=True)
  ap.add_argument("--robot_xml", required=True, help="mjlab K1 MJCF (foot collision = original foot mesh)")
  ap.add_argument("--output", required=True)
  ap.add_argument("--csv", default=None, help="also write Booster-format CSV (root xyz, quat xyzw, joints)")
  ap.add_argument("--report", default=None, help="JSON report path (default: <output>.flatten_report.json)")
  ap.add_argument("--stance_z", type=float, default=0.03, help="stance if the foot's lowest point is below this [m]")
  ap.add_argument("--stance_speed", type=float, default=0.15, help="... and foot xy speed below this [m/s]")
  ap.add_argument("--settle_speed", type=float, default=0.02, help="foot xy speed below which a landed foot is settled [m/s]")
  ap.add_argument("--blend_s", type=float, default=0.1, help="blend time between flight and planted stance [s]")
  ap.add_argument("--iters", type=int, default=200)
  ap.add_argument("--reach_tol", type=float, default=0.001, help="foot above target by more than this -> lower root [m]")
  ap.add_argument("--soft_limit_factor", type=float, default=0.9, help="mjlab soft joint limit factor: IK bounds and report")
  args = ap.parse_args()

  src = np.load(args.input, allow_pickle=False)
  fps = float(np.asarray(src["fps"]).ravel()[0])
  dt = 1.0 / fps
  names = [str(n) for n in src["joint_names"]]
  root_pos, root_quat = src["root_pos_w"].astype(float).copy(), src["root_quat_w"].astype(float)
  dof_src = src["joint_pos"].astype(float)
  T = len(dof_src)

  m = mujoco.MjModel.from_xml_path(args.robot_xml)
  d = mujoco.MjData(m)
  jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
  assert jnames == names, "joint order of the npz differs from the MJCF"
  jid = {n: i for i, n in enumerate(names)}
  lo, hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
  # IK bounds: mjlab soft limits, widened per frame to the source value where the
  # source itself is outside them (e.g. straight knee at 0 while standing)
  s_mid, s_half = (lo + hi) / 2, (hi - lo) / 2 * args.soft_limit_factor
  ik_lo = np.minimum(s_mid - s_half, dof_src)
  ik_hi = np.maximum(s_mid + s_half, dof_src)

  feet = {}
  for s in SIDES:
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
    geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_collision")
    assert body >= 0 and geom >= 0, s
    if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
      mid = m.geom_dataid[geom]
      verts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
    else:  # box fallback
      sx, sy, sz = m.geom_size[geom]
      verts = np.array([[a * sx, b * sy, c * sz] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    gr = np.zeros(9)
    mujoco.mju_quat2Mat(gr, m.geom_quat[geom])
    verts_body = verts @ gr.reshape(3, 3).T + m.geom_pos[geom]  # foot points in the ankle-roll body frame
    cols = [jid[f"{s}_{j}_joint"] for j in LEG]
    feet[s] = dict(body=body, verts=verts_body, cols=cols, dofs=[6 + c for c in cols],
                   sole_offset=-verts_body[:, 2].min())  # body z above floor when the foot is flat

  def set_frame(k: int, q: np.ndarray) -> None:
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[k], root_quat[k], q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)  # cdof, needed by mj_jacBody

  # --- source foot poses, stance detection ---
  src_pos = {s: np.zeros((T, 3)) for s in SIDES}
  src_rot = {s: np.zeros((T, 3, 3)) for s in SIDES}
  src_low = {s: np.zeros(T) for s in SIDES}
  for k in range(T):
    set_frame(k, dof_src[k])
    for s in SIDES:
      b = feet[s]["body"]
      p, r = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
      src_pos[s][k], src_rot[s][k] = p, r
      src_low[s][k] = (feet[s]["verts"] @ r.T + p)[:, 2].min()
  blend_n = max(1, int(round(args.blend_s * fps)))
  stance, seg_of = {}, {}
  for s in SIDES:
    speed = np.linalg.norm(np.gradient(src_pos[s][:, :2], dt, axis=0), axis=1)
    mask = clean_mask((src_low[s] < args.stance_z) & (speed < args.stance_speed), min_gap=3, min_len=5)
    stance[s] = mask
    seg_of[s] = segments(mask)

  # --- per-frame target foot poses ---
  # stance: the planted pose itself; flight frames next to a stance phase: the source
  # pose shifted by the planted-vs-source offset at the phase edge, fading out over
  # blend_s (offsets of the phases before and after a short flight add up), so the
  # flight keeps its source shape and joins the planted poses without a jump.
  tgt_pos = {s: src_pos[s].copy() for s in SIDES}
  tgt_rot = {s: src_rot[s].copy() for s in SIDES}
  for s in SIDES:
    speed = np.linalg.norm(np.gradient(src_pos[s][:, :2], dt, axis=0), axis=1)
    off_p, off_r = np.zeros((T, 3)), np.zeros((T, 3))  # flight offsets (position, rotation vector)
    for a, b in seg_of[s]:
      # planted pose = source pose once the foot has settled (first frame of the
      # phase slower than settle_speed; the motion's first phase uses frame 0, so the
      # feet stay where the robot stands at the start)
      settled = np.nonzero(speed[a:b] < args.settle_speed)[0]
      k0 = a if (a == 0 or len(settled) == 0) else a + int(settled[0])
      r_flat = yaw_only(src_rot[s][k0])
      p_flat = np.array([src_pos[s][k0, 0], src_pos[s][k0, 1], feet[s]["sole_offset"]])
      tgt_pos[s][a:b] = p_flat
      tgt_rot[s][a:b] = r_flat
      for edge, ks in ((a, range(max(0, a - blend_n), a)), (b - 1, range(b, min(T, b + blend_n)))):
        dp = p_flat - src_pos[s][edge]
        dr = rot_err(r_flat, src_rot[s][edge])
        for k in ks:
          u = 1.0 - abs(k - edge) / (blend_n + 1)
          w = 0.5 - 0.5 * np.cos(np.pi * u)  # smooth step, 1 at the edge
          off_p[k] += w * dp
          off_r[k] += w * dr
    for k in np.nonzero(~stance[s])[0]:
      tgt_pos[s][k] = src_pos[s][k] + off_p[k]
      qd, qr = np.zeros(4), np.zeros(4)
      mujoco.mju_axisAngle2Quat(qd, off_r[k] / max(np.linalg.norm(off_r[k]), 1e-12), np.linalg.norm(off_r[k]))
      rd = np.zeros(9)
      mujoco.mju_quat2Mat(rd, qd)
      tgt_rot[s][k] = rd.reshape(3, 3) @ src_rot[s][k]

  # --- leg IK, trunk pose fixed ---
  jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

  def solve_legs():
    dof = dof_src.copy()
    res_p = {s: np.zeros(T) for s in SIDES}
    res_r = {s: np.zeros(T) for s in SIDES}
    dz_up = np.zeros(T)  # how far a foot stays above its target (leg too short)
    q = dof_src[0].copy()
    for k in range(T):
      q[:] = dof_src[k]  # start from the source pose (close to the target; no error carry-over)
      for _ in range(args.iters):
        set_frame(k, q)
        done = True
        for s in SIDES:
          f = feet[s]
          b = f["body"]
          e = np.concatenate([tgt_pos[s][k] - d.xpos[b], rot_err(tgt_rot[s][k], d.xmat[b].reshape(3, 3))])
          if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
            continue
          done = False
          mujoco.mj_jacBody(m, d, jacp, jacr, b)
          J = np.vstack([jacp[:, f["dofs"]], jacr[:, f["dofs"]]])
          # weighted damped least squares (straight knee = singular) with a step cap.
          # Position outweighs orientation: where joint limits make an exactly flat
          # foot impossible, keep the foot planted and leave a small tilt.
          Jw, ew = W_TASK[:, None] * J, W_TASK * e
          dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(6), ew)
          dq *= min(1.0, 0.1 / max(np.abs(dq).max(), 1e-12))
          c = f["cols"]
          q[c] = np.clip(q[c] + dq, ik_lo[k, c], ik_hi[k, c])
        if done:
          break
      set_frame(k, q)
      for s in SIDES:
        b = feet[s]["body"]
        res_p[s][k] = np.linalg.norm(tgt_pos[s][k] - d.xpos[b])
        res_r[s][k] = np.linalg.norm(rot_err(tgt_rot[s][k], d.xmat[b].reshape(3, 3)))
        dz_up[k] = max(dz_up[k], d.xpos[b][2] - tgt_pos[s][k][2])
      dof[k] = q
    return dof, res_p, res_r, dz_up

  def smooth_cover(x: np.ndarray, w: int) -> np.ndarray:
    """Smooth curve >= x (running max, then Gaussian, then max with x)."""
    pad = np.pad(x, w, mode="edge")
    mx = np.array([pad[i:i + 2 * w + 1].max() for i in range(len(x))])
    g = np.exp(-0.5 * (np.arange(-2 * w, 2 * w + 1) / (w / 2)) ** 2)
    sm = np.convolve(np.pad(mx, 2 * w, mode="edge"), g / g.sum(), "valid")
    return np.maximum(sm, x)

  # Where a nearly straight leg cannot put its sole on the floor, lower the root
  # by the missing height (smoothed). Only the root height changes, never its
  # xy or orientation; the amount is in the report.
  root_dz = np.zeros(T)
  for it in range(4):
    dof, res_p, res_r, dz_up = solve_legs()
    need = np.where(dz_up > args.reach_tol, dz_up, 0.0)
    if need.max() <= 0:
      break
    root_dz += smooth_cover(need, max(1, int(round(0.1 * fps)))) + (need > 0) * 1e-4
    root_pos[:, 2] = src["root_pos_w"][:, 2].astype(float) - root_dz
    print(f"pass {it + 1}: {int((need > 0).sum())} frames out of leg reach (max {need.max() * 1000:.1f} mm), "
          f"root lowered by up to {root_dz.max() * 1000:.1f} mm")
  root_lin_vel = src["root_lin_vel_w"].astype(float).copy()
  root_lin_vel[:, 2] = np.gradient(root_pos[:, 2], dt)

  dof_vel = np.gradient(dof, dt, axis=0)

  # --- report ---
  out_low, out_pos, out_rot = {s: np.zeros(T) for s in SIDES}, {s: np.zeros((T, 3)) for s in SIDES}, {}
  for s in SIDES:
    out_rot[s] = np.zeros((T, 3, 3))
  for k in range(T):
    set_frame(k, dof[k])
    for s in SIDES:
      b = feet[s]["body"]
      p, r = d.xpos[b].copy(), d.xmat[b].reshape(3, 3)
      out_pos[s][k], out_rot[s][k] = p, r
      out_low[s][k] = (feet[s]["verts"] @ r.T + p)[:, 2].min()

  def tilt_deg(r):  # angle between the sole normal and world z
    return np.degrees(np.arccos(np.clip(r[:, 2, 2], -1, 1)))

  mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.soft_limit_factor
  soft_viol = lambda x: {n: round(float(v), 4) for n, v in zip(names, ((x < mid - half - 1e-3) | (x > mid + half + 1e-3)).mean(0)) if v > 0.005}  # noqa: E731
  rep = dict(input=args.input, output=args.output, frames=T, fps=fps, feet={},
             soft_limit_violation_fraction=dict(source=soft_viol(dof_src), output=soft_viol(dof)),
             root_z_lowered_max_m=round(float(root_dz.max()), 5),
             root_z_lowered_frames=int((root_dz > 1e-5).sum()),
             leg_joint_change_max_rad={n: round(float(v), 4) for n, v in zip(names, np.abs(dof - dof_src).max(0)) if v > 1e-6})
  for s in SIDES:
    st = stance[s].copy()
    for a, b in seg_of[s]:  # finite differences at a phase edge include a flight frame
      st[a], st[b - 1] = False, False
    sp_src = np.linalg.norm(np.gradient(src_pos[s][:, :2], dt, axis=0), axis=1)[st]
    sp_out = np.linalg.norm(np.gradient(out_pos[s][:, :2], dt, axis=0), axis=1)[st]
    yaw_rate_out = np.abs(np.gradient(np.unwrap(np.arctan2(out_rot[s][:, 1, 0], out_rot[s][:, 0, 0])), dt))[st]
    rep["feet"][s] = dict(
      stance_segments_s=[(round(a * dt, 2), round(b * dt, 2)) for a, b in seg_of[s]],
      stance_fraction=round(float(st.mean()), 4),
      sole_tilt_deg_stance=dict(source_max=round(float(tilt_deg(src_rot[s])[st].max()), 3), output_max=round(float(tilt_deg(out_rot[s])[st].max()), 3)),
      lowest_point_z_stance_m=dict(source=[round(float(src_low[s][st].min()), 4), round(float(src_low[s][st].max()), 4)],
                                   output=[round(float(out_low[s][st].min()), 4), round(float(out_low[s][st].max()), 4)]),
      stance_xy_speed_max_m_s=dict(source=round(float(sp_src.max()), 4), output=round(float(sp_out.max()), 4)),
      stance_yaw_rate_max_deg_s_output=round(float(np.degrees(yaw_rate_out.max())), 3),
      ik_residual_max=dict(pos_m=round(float(res_p[s].max()), 5), rot_deg=round(float(np.degrees(res_r[s].max())), 3)),
      ik_residual_over_2mm_or_1deg_s=[(round(a * dt, 2), round(b * dt, 2)) for a, b in
                                      segments((res_p[s] > 0.002) | (res_r[s] > np.radians(1.0)))],
    )
  rep_path = args.report or os.path.splitext(args.output)[0] + ".flatten_report.json"
  print(json.dumps(rep, indent=2))

  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  np.savez(
    args.output,
    fps=np.array([fps]),
    joint_names=np.array(names),
    joint_pos=dof.astype(np.float32),
    joint_vel=dof_vel.astype(np.float32),
    root_pos_w=root_pos.astype(np.float32),
    root_quat_w=src["root_quat_w"],
    root_lin_vel_w=root_lin_vel.astype(np.float32),
    root_ang_vel_w=src["root_ang_vel_w"],
  )
  with open(rep_path, "w") as fh:
    json.dump(rep, fh, indent=2)
  print(f"saved {args.output}\nsaved {rep_path}")
  if args.csv:
    header = ["root_pos_x", "root_pos_y", "root_pos_z", "root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]
    header += [BOOSTER_CSV_NAME.get(n, n) for n in names]
    rows = np.concatenate([root_pos, root_quat[:, [1, 2, 3, 0]], dof], 1)
    np.savetxt(args.csv, rows, delimiter=",", header=",".join(header), comments="", fmt="%.8f")
    print(f"saved {args.csv} (Booster CSV layout, {fps:.0f} Hz)")


if __name__ == "__main__":
  main()
