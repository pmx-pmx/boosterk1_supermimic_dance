"""Inverse-dynamics feasibility check of a K1 reference motion against actuator limits.

  python tools/torque_check.py motions/dance1_subject2_k1_stand.npz [--profile deploy|rated]

Pure numpy (no MuJoCo). For each hinge joint the torque is the axis component of
the wrench the parent must apply to the distal subtree:
    M_j = sum_i [(c_i - p_j) x m_i (a_i - g) + dL_i/dt] - sum_feet (moment of GRF about p_j)
Ground reaction: total wrench = whole-body Newton-Euler; given to the foot in
contact (single support) or split between feet by inverse CoM distance (double
support). Armature (rotor inertia) torque armature*qdd is added. Joint friction is ignored,
so the result is a lower bound of what the motors must deliver.
Limits: deploy = booster_deploy K1_CFG effort_limit; rated = motor rating with the
booster_train torque-speed curve (flat up to knee-point speed, linear to 0 at v_max).
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retarget"))
from k1_kinematics import MjcfKinematics  # noqa: E402

XML = Path(__file__).resolve().parents[1] / "assets/k1_22dof_mjlab.xml"
G = np.array([0, 0, -9.81])
# (regex-free) group -> (deploy limit, rated limit, v_max, v_knee, armature)
MOTOR = {
  "head": (6, 6, 7.85, 10.47, 0.001),
  "arm": (14, 14, 33.51, 5.24, 0.001),
  "hip_pitch": (30, 68, 14.66, 1.88, 0.0478125),
  "hip_roll": (35, 43, 12.15, 8.38, 0.0339552),
  "hip_yaw": (20, 38.3, 17.59, 7.85, 0.0282528),
  "knee": (40, 112, 12.57, 2.09, 0.095625),
  "ankle_pitch": (20, 38.3, 17.59, 7.85, 0.0282528 * 1.4),
  "ankle_roll": (20, 38.3, 17.59, 7.85, 0.0282528 * 0.4),
}


def group(j: str) -> str:
  for k in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"):
    if k in j:
      return k
  return "head" if "head" in j else "arm"


def inertials(xml: Path) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
  out = {}
  for b in ET.parse(xml).getroot().iter("body"):
    i = b.find("inertial")
    if i is None:
      continue
    pos = np.array([float(x) for x in i.get("pos").split()])
    q = np.array([float(x) for x in i.get("quat", "1 0 0 0").split()])
    Rq = R.from_quat(q, scalar_first=True).as_matrix()
    I = Rq @ np.diag([float(x) for x in i.get("diaginertia").split()]) @ Rq.T
    out[b.get("name")] = (float(i.get("mass")), pos, I)
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("motion")
  ap.add_argument("--smooth", type=float, default=1.5, help="gaussian sigma (frames) before differentiation")
  ap.add_argument("--contact_z", type=float, default=0.015)
  args = ap.parse_args()

  d = np.load(args.motion)
  fps = float(d["fps"][0]); dt = 1 / fps
  kin = MjcfKinematics(str(XML))
  names = [str(s) for s in d["joint_names"]]
  qm = d["joint_pos"][:, [names.index(n) for n in kin.joint_names]]
  rp, rq = d["root_pos_w"], d["root_quat_w"]
  T = len(qm)
  poses = kin.fk(rp, rq, qm)
  inert = inertials(XML)
  sm = lambda x: gaussian_filter1d(x, args.smooth, axis=0, mode="nearest")
  diff = lambda x: np.gradient(x, dt, axis=0)

  # per-body COM, its acceleration, and d(angular momentum about COM)/dt (world)
  com, acc, dL, mass = {}, {}, {}, {}
  for b in kin.bodies:
    if b.name not in inert:
      continue
    m, cl, Il = inert[b.name]
    p, Rb = poses[b.name]
    c = p + np.einsum("tij,j->ti", Rb, cl)
    Rs = R.from_matrix(Rb)
    rel = (Rs[:-1].inv() * Rs[1:]).as_rotvec() / dt                 # body-frame omega
    w = np.einsum("tij,tj->ti", Rb[:-1], rel); w = np.vstack([w, w[-1:]])
    L = np.einsum("tij,jk,tlk,tl->ti", Rb, Il, Rb, sm(w))
    com[b.name], mass[b.name] = c, m
    acc[b.name] = diff(diff(sm(c)))
    dL[b.name] = diff(L)
  M_tot = sum(mass.values())

  # whole-body required ground wrench (about world origin)
  F_tot = sum(mass[n] * (acc[n] - G) for n in com)
  Mo_tot = sum(np.cross(com[n], mass[n] * (acc[n] - G)) + dL[n] for n in com)
  cg = sum(mass[n] * com[n] for n in com) / M_tot

  # contacts: the lower foot is on the ground, the other one too if within contact_z of it;
  # flight when the required vertical ground force is < 10% body weight
  feet = {}
  for side in ("left", "right"):
    b = kin.bodies[kin.body_names.index(f"{side}_ankle_roll_link")]
    corners = kin.box_corners_world(poses, b.name)
    gpos, _, half = b.outline_boxes[0]  # foot mesh bounding box (sole at its bottom face)
    p, Rb = poses[b.name]
    sole = p + np.einsum("tij,j->ti", Rb, gpos - np.array([0, 0, half[2]]))
    feet[side] = (corners[..., 2].min(1), sole, Rb, half)
  zl, zr = feet["left"][0], feet["right"][0]
  zmin = np.minimum(zl, zr)
  flight = F_tot[:, 2] < 0.1 * M_tot * 9.81
  cl_ = (zl <= zmin + args.contact_z) & ~flight
  cr_ = (zr <= zmin + args.contact_z) & ~flight
  both = cl_ & cr_
  dl = np.linalg.norm(cg[:, :2] - feet["left"][1][:, :2], axis=1)
  dr = np.linalg.norm(cg[:, :2] - feet["right"][1][:, :2], axis=1)
  wl = np.where(both, dr / (dl + dr + 1e-9), cl_.astype(float))
  wr = np.where(both, 1 - wl, cr_.astype(float))

  # per-foot wrench at the sole centre, CoP / yaw-friction clamped to the sole (physical)
  foot_F, foot_M, infeasible = {}, {}, np.zeros(T, bool)
  for side, w in (("left", wl), ("right", wr)):
    _, sc, Rf, half = feet[side]
    Fk = w[:, None] * F_tot
    Mk = w[:, None] * (Mo_tot - np.cross(sc, F_tot))                # about sole centre
    Ml = np.einsum("tji,tj->ti", Rf, Mk)                            # foot frame
    fz = np.maximum(np.einsum("tji,tj->ti", Rf, Fk)[:, 2], 0)
    lim = np.stack([fz * half[1], fz * half[0], 0.5 * fz * 0.05], 1)
    Mc = np.clip(Ml, -lim, lim)
    infeasible |= (np.abs(Ml[:, :2] - Mc[:, :2]).max(1) > 1.0) & (w > 0)
    foot_F[side], foot_M[side] = Fk, np.einsum("tij,tj->ti", Rf, Mc)
    foot_M[side + "_c"] = sc

  # subtree membership
  children = {i: [] for i in range(len(kin.bodies))}
  for i, b in enumerate(kin.bodies):
    if b.parent >= 0:
      children[b.parent].append(i)

  def subtree(i):
    out = [i]
    for c in children[i]:
      out += subtree(c)
    return out

  qs = sm(qm); qd = diff(qs); qdd = diff(qd)
  tau = np.zeros((T, len(kin.joint_names)))
  for i, b in enumerate(kin.bodies):
    if b.joint is None:
      continue
    j = kin.joint_names.index(b.joint)
    p, Rb = poses[b.name]
    axis = np.einsum("tij,j->ti", Rb, b.axis)
    sub = [kin.bodies[k].name for k in subtree(i)]
    M = sum(np.cross(com[n] - p, mass[n] * (acc[n] - G)) + dL[n] for n in sub if n in com)
    for side, w in (("left", wl), ("right", wr)):
      if f"{side}_ankle_roll_link" in sub:
        M = M - (foot_M[side] + np.cross(foot_M[side + "_c"] - p, foot_F[side]))
    tau[:, j] = np.einsum("ti,ti->t", M, axis) + MOTOR[group(b.joint)][4] * qdd[:, j]

  # report
  ok = ~flight
  print(f"{args.motion}: {T / fps:.1f}s, mass {M_tot:.1f} kg, flight frames {flight.sum()} (excluded), "
        f"double support {both.mean() * 100:.0f}%, reference ZMP outside the sole {infeasible[ok].mean() * 100:.1f}% of frames")
  print(f"{'joint':28s} {'p99|tau|':>8s} {'max|tau|':>8s} {'deploy':>6s} {'>deploy%':>8s} "
        f"{'rated(v)':>8s} {'>rated%':>7s} {'max|qd|':>7s} {'vmax':>5s}")
  worst = []
  for j, n in enumerate(kin.joint_names):
    g = group(n); dep, rat, vmax, vk, _ = MOTOR[g]
    a = np.abs(tau[ok, j]); v = np.abs(qd[ok, j])
    rated_v = np.clip(rat * (vmax - v) / max(vmax - vk, 1e-6), 0, rat)
    rated_v = np.where(v <= vk, rat, rated_v)
    over_d = (a > dep).mean() * 100; over_r = (a > rated_v).mean() * 100
    print(f"{n:28s} {np.percentile(a, 99):8.1f} {a.max():8.1f} {dep:6.1f} {over_d:8.2f} "
          f"{rated_v.min():8.1f} {over_r:7.2f} {v.max():7.2f} {vmax:5.1f}")
    if over_d > 0:
      t_over = np.where(ok)[0][a > dep] / fps
      worst.append((n, over_d, t_over))
  if worst:
    print("\nframes over the deploy limit (time ranges, s):")
    for n, pct, t in worst:
      segs, s0 = [], t[0]
      for a_, b_ in zip(t[:-1], t[1:]):
        if b_ - a_ > 0.1:
          segs.append((s0, a_)); s0 = b_
      segs.append((s0, t[-1]))
      print(f"  {n:28s} {pct:5.2f}%  " + ", ".join(f"{x:.1f}-{y:.1f}" for x, y in segs[:8]) + (" ..." if len(segs) > 8 else ""))


if __name__ == "__main__":
  main()
