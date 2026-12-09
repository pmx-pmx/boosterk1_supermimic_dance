"""Make the double-support part of a feet-planted K1 motion left/right symmetric.

nailong_laugh_v10's retargeted legs are not mirror images (source: left hip yaw up to
0.49 rad, left hip roll 0.30 rad, right ~0) and its trunk leans 1.1-1.7 deg in roll
with the pelvis 6-8 mm off the feet midline for the whole dance, although the arms
are exact mirrors. The policy copies that lean; the tracking kernels (orientation std
0.4 rad) barely notice a few degrees, so it is never corrected.

For the frames where both reference feet stay planted at their start pose (until the
reference first moves a foot, minus a blend), this script
  * removes the trunk roll (pitch kept, yaw = feet heading),
  * puts the pelvis on the feet midline,
  * plants the feet symmetrically about the sagittal plane (mean of left and mirrored
    right stance pose),
  * re-solves both legs by IK from the mirror-averaged leg joints,
and blends back to the input over ``--blend_s`` before the first foot motion (the final
step of nailong is kept as it is). Arms / head are not touched (already symmetric).
The original motion is never modified; run it on the feet-flat file, then run
balance_reference.py on the result.

Usage:
  python -I symmetrize_reference.py --input motions/x_feetflat.npz --robot_xml <xml> \
     --output motions/x_feetflat_sym.npz
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from flatten_feet import LEG, SIDES, W_TASK, rot_err

MIRROR_SIGN = {"hip_pitch": 1, "hip_roll": -1, "hip_yaw": -1, "knee_pitch": 1, "ankle_pitch": 1, "ankle_roll": -1}


def yaw_pitch_roll(R: np.ndarray) -> tuple[float, float, float]:
  """ZYX Euler angles of a rotation matrix."""
  return (float(np.arctan2(R[1, 0], R[0, 0])), float(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))),
          float(np.arctan2(R[2, 1], R[2, 2])))


def quat_from_ypr(y: float, p: float, r: float) -> np.ndarray:
  cy, sy, cp, sp, cr, sr = np.cos(y / 2), np.sin(y / 2), np.cos(p / 2), np.sin(p / 2), np.cos(r / 2), np.sin(r / 2)
  return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                   cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--input", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--output", required=True)
  ap.add_argument("--report", default=None)
  ap.add_argument("--blend_s", type=float, default=0.3, help="blend back to the input before the first foot motion")
  ap.add_argument("--iters", type=int, default=200)
  ap.add_argument("--soft_limit_factor", type=float, default=0.9)
  args = ap.parse_args()

  src = np.load(args.input, allow_pickle=False)
  fps = float(np.asarray(src["fps"]).ravel()[0])
  dt = 1.0 / fps
  names = [str(n) for n in src["joint_names"]]
  rp0, rq0, q0 = src["root_pos_w"].astype(float), src["root_quat_w"].astype(float), src["joint_pos"].astype(float)
  T = len(q0)

  m = mujoco.MjModel.from_xml_path(args.robot_xml)
  d = mujoco.MjData(m)
  assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)] == names
  jid = {n: i for i, n in enumerate(names)}
  lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.soft_limit_factor
  trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
  feet = {s: dict(body=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link"),
                  cols=[jid[f"{s}_{j}_joint"] for j in LEG]) for s in SIDES}
  for s in SIDES:
    feet[s]["dofs"] = [6 + c for c in feet[s]["cols"]]

  def fk(rp, rq, q):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rp, rq, q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)

  src_feet = {s: np.zeros((T, 3)) for s in SIDES}
  src_frot = {s: np.zeros((T, 3, 3)) for s in SIDES}
  for k in range(T):
    fk(rp0[k], rq0[k], q0[k])
    for s in SIDES:
      src_feet[s][k] = d.xpos[feet[s]["body"]]
      src_frot[s][k] = d.xmat[feet[s]["body"]].reshape(3, 3)

  # stance: until a reference foot leaves its frame-0 pose
  moved = np.nonzero(np.max([np.linalg.norm(src_feet[s][:, :2] - src_feet[s][:1, :2], axis=1) for s in SIDES], 0) > 0.005)[0]
  t_move = T if len(moved) == 0 else int(moved[0])
  nb = max(1, int(round(args.blend_s * fps)))
  w = np.zeros(T)
  w[:max(0, t_move - nb)] = 1.0
  for k in range(max(0, t_move - nb), t_move):
    u = (t_move - k) / nb
    w[k] = 0.5 - 0.5 * np.cos(np.pi * u)

  # symmetric feet (frame 0 poses) in the feet-heading frame
  pl, pr = src_feet["left"][0], src_feet["right"][0]
  lat = (pl - pr)[:2]
  lat /= np.linalg.norm(lat)
  heading = np.arctan2(-lat[0], lat[1])  # forward axis is lat rotated by -90 deg
  fwd = np.array([np.cos(heading), np.sin(heading)])
  c = (pl + pr) / 2
  to_local = lambda p: np.array([(p[:2] - c[:2]) @ fwd, (p[:2] - c[:2]) @ lat, p[2]])  # noqa: E731
  ll, lr = to_local(pl), to_local(pr)
  sym = np.array([(ll[0] + lr[0]) / 2, (ll[1] - lr[1]) / 2, (ll[2] + lr[2]) / 2])
  yl = yaw_pitch_roll(src_frot["left"][0])[0] - heading
  yr = yaw_pitch_roll(src_frot["right"][0])[0] - heading
  ysym = (yl - yr) / 2
  tgt = {}
  for s, sg in (("left", 1), ("right", -1)):
    p = c + np.array([*(sym[0] * fwd + sg * sym[1] * lat), 0.0])
    p[2] = sym[2]
    Rz = np.zeros(9)
    mujoco.mju_quat2Mat(Rz, quat_from_ypr(heading + sg * ysym, 0.0, 0.0))
    tgt[s] = (p, Rz.reshape(3, 3))

  jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
  rp, rq, q = rp0.copy(), rq0.copy(), q0.copy()
  res_max = 0.0
  for k in range(T):
    if w[k] <= 0:
      continue
    y, p_, r = yaw_pitch_roll(quat_to_mat(rq0[k]))
    rq[k] = quat_from_ypr(y + w[k] * (heading - y), p_, (1 - w[k]) * r)
    off = (rp0[k][:2] - c[:2]) @ lat
    rp[k][:2] = rp0[k][:2] - w[k] * off * lat
    # targets: symmetric stance poses blended with the input's (identical within ~1 mm)
    qk = q0[k].copy()
    for s in SIDES:  # mirror-average start
      o = "right" if s == "left" else "left"
      for j, ja in enumerate(LEG):
        a, b = feet[s]["cols"][j], feet[o]["cols"][j]
        qk[a] = w[k] * 0.5 * (q0[k][a] + MIRROR_SIGN[ja] * q0[k][b]) + (1 - w[k]) * q0[k][a]
    # bounds: soft limits widened to the input AND its mirror image, so both legs get
    # the same room (else one straight knee is clamped at the soft limit, the other not)
    qm = q0[k].copy()
    for j, ja in enumerate(LEG):
      a_, b_ = feet["left"]["cols"][j], feet["right"]["cols"][j]
      qm[a_], qm[b_] = MIRROR_SIGN[ja] * q0[k][b_], MIRROR_SIGN[ja] * q0[k][a_]
    ik_lo = np.minimum(mid - half, np.minimum(q0[k], qm))
    ik_hi = np.maximum(mid + half, np.maximum(q0[k], qm))
    for _ in range(args.iters):
      fk(rp[k], rq[k], qk)
      done = True
      for s in SIDES:
        f = feet[s]
        pt = w[k] * tgt[s][0] + (1 - w[k]) * src_feet[s][k]
        Rt = tgt[s][1] if w[k] >= 0.5 else src_frot[s][k]
        e = np.concatenate([pt - d.xpos[f["body"]], rot_err(Rt, d.xmat[f["body"]].reshape(3, 3))])
        if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
          continue
        done = False
        mujoco.mj_jacBody(m, d, jacp, jacr, f["body"])
        J = np.vstack([jacp[:, f["dofs"]], jacr[:, f["dofs"]]])
        Jw, ew = W_TASK[:, None] * J, W_TASK * e
        dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(6), ew)
        dq *= min(1.0, 0.1 / max(np.abs(dq).max(), 1e-12))
        cc = f["cols"]
        qk[cc] = np.clip(qk[cc] + dq, ik_lo[cc], ik_hi[cc])
      if done:
        break
    fk(rp[k], rq[k], qk)
    for s in SIDES:
      pt = w[k] * tgt[s][0] + (1 - w[k]) * src_feet[s][k]
      res_max = max(res_max, float(np.linalg.norm(pt - d.xpos[feet[s]["body"]])))
    q[k] = qk

  def stats(rq_, q_):
    st = slice(0, max(1, t_move - nb))
    rolls = np.degrees([yaw_pitch_roll(quat_to_mat(x))[2] for x in rq_[st]])
    mir = {}
    for j, ja in enumerate(LEG):
      a, b = feet["left"]["cols"][j], feet["right"]["cols"][j]
      mir[ja] = round(float(np.abs(q_[st, a] - MIRROR_SIGN[ja] * q_[st, b]).max()), 4)
    return dict(trunk_roll_deg=dict(mean=round(float(rolls.mean()), 3), max_abs=round(float(np.abs(rolls).max()), 3)),
                leg_mirror_err_max_rad=mir)

  rep = dict(input=args.input, output=args.output, symmetric_frames_s=[0.0, round(max(0, t_move - nb) * dt, 2)],
             blend_end_s=round(t_move * dt, 2), source=stats(rq0, q0), output_stats=stats(rq, q),
             foot_ik_residual_max_m=round(res_max, 5),
             feet_moved_by_symmetrization_m=round(float(max(np.linalg.norm(tgt[s][0] - src_feet[s][0]) for s in SIDES)), 5))
  print(json.dumps(rep, indent=2))
  root_lin_vel = np.gradient(rp, dt, axis=0)
  np.savez(args.output, fps=np.array([fps]), joint_names=np.array(names), joint_pos=q.astype(np.float32),
           joint_vel=np.gradient(q, dt, axis=0).astype(np.float32), root_pos_w=rp.astype(np.float32),
           root_quat_w=rq.astype(np.float32), root_lin_vel_w=root_lin_vel.astype(np.float32),
           root_ang_vel_w=root_ang_vel_from_quat(rq, dt).astype(np.float32))
  rep_path = args.report or os.path.splitext(args.output)[0] + ".symmetry_report.json"
  with open(rep_path, "w") as fh:
    json.dump(rep, fh, indent=2)
  print(f"saved {args.output}\nsaved {rep_path}")


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, q)
  return R.reshape(3, 3)


def root_ang_vel_from_quat(rq: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity by finite differences of the root quaternions."""
  w = np.zeros((len(rq), 3))
  for k in range(len(rq) - 1):
    dq = np.zeros(4)
    qi = np.zeros(4)
    mujoco.mju_negQuat(qi, rq[k])
    mujoco.mju_mulQuat(dq, rq[k + 1], qi)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, dq, dt)
    w[k] = v
  w[-1] = w[-2]
  return w


if __name__ == "__main__":
  main()
