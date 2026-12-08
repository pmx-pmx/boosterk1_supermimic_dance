"""Merge forward- and backward-in-time IK solutions with dynamic programming.

A warm-started (GMR-like) sequential solve is path dependent: near K1's shoulder
gimbal lock an arm can get stuck in a wrong IK branch for seconds, because the
joint velocity limit keeps it from jumping to the better branch. Solving the clip
forwards and backwards gives two feasible tracks that get stuck in different
places. Viterbi picks, per frame, the track with the lower IK residual, and only
allows a switch between frames t -> t+1 when the jump respects the same joint
velocity limits (and a root limit), so the merged motion stays feasible and
collision-aware.

Usage:
  python -I merge_tracks.py --tracks out/track_fwd.npz out/track_bwd.npz --out out/merged_raw.npz
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial.transform import Rotation as R


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tracks", nargs="+", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--vel_limit_arm", type=float, default=30.0)
  ap.add_argument("--vel_limit_leg", type=float, default=20.0)
  ap.add_argument("--root_lin", type=float, default=3.0, help="max root speed for a switch [m/s]")
  ap.add_argument("--root_ang", type=float, default=15.0, help="max root angular speed for a switch [rad/s]")
  args = ap.parse_args()

  tr = [np.load(p) for p in args.tracks]
  fps = float(tr[0]["fps"])
  names = [str(n) for n in tr[0]["joint_names"]]
  K, T = len(tr), tr[0]["dof_pos"].shape[0]
  q = np.stack([t["dof_pos"] for t in tr])            # (K,T,J)
  pos = np.stack([t["root_pos"] for t in tr])
  quat = np.stack([t["root_quat_wxyz"] for t in tr])
  cost = np.stack([t["frame_err"] for t in tr])        # (K,T)
  is_leg = np.array([("hip" in n or "knee" in n or "ankle" in n) for n in names])
  vmax = np.where(is_leg, args.vel_limit_leg, args.vel_limit_arm) / fps * 1.0001

  # transition feasibility a(t) -> b(t+1)
  ok = np.zeros((T - 1, K, K), bool)
  for a in range(K):
    for b in range(K):
      dq = np.abs(q[b, 1:] - q[a, :-1]) <= vmax
      dp = np.linalg.norm(pos[b, 1:] - pos[a, :-1], axis=1) <= args.root_lin / fps
      ra, rb = R.from_quat(quat[a, :-1], scalar_first=True), R.from_quat(quat[b, 1:], scalar_first=True)
      dr = np.linalg.norm((rb * ra.inv()).as_rotvec(), axis=1) <= args.root_ang / fps
      ok[:, a, b] = dq.all(1) & dp & dr
  for a in range(K):
    ok[:, a, a] = True  # staying on a track is always allowed (each track is feasible)

  # Viterbi (minimise summed residual)
  acc = cost[:, 0].copy()
  back = np.zeros((T, K), int)
  for t in range(1, T):
    cand = np.where(ok[t - 1], acc[:, None], np.inf)    # (from, to)
    back[t] = cand.argmin(0)
    acc = cand.min(0) + cost[:, t]
  path = np.zeros(T, int)
  path[-1] = int(acc.argmin())
  for t in range(T - 1, 0, -1):
    path[t - 1] = back[t, path[t]]

  sel = lambda x: x[path, np.arange(T)]
  switches = int((np.diff(path) != 0).sum())
  print(f"tracks: {args.tracks}")
  print("share of frames per track: " + ", ".join(f"{(path == k).mean():.0%}" for k in range(K)) + f"; switches: {switches}")
  print("mean residual per track: " + ", ".join(f"{c.mean():.2f}" for c in cost) + f" -> merged {sel(cost).mean():.2f}")
  np.savez(args.out, fps=fps, root_pos=sel(pos), root_quat_wxyz=sel(quat), dof_pos=sel(q), frame_err=sel(cost),
           joint_names=np.array(names), source=str(tr[0]["source"]), track=path)
  print(f"saved {args.out}")


if __name__ == "__main__":
  main()
