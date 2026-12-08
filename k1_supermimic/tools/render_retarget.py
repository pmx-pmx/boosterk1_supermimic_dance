"""Render a side-by-side retarget preview: human (LAFAN1 BVH, scaled) vs Booster K1.

No MuJoCo needed: K1 drawn from numpy FK of the MJCF (links, trunk/foot boxes),
human from BVH FK. Left limbs blue, right limbs red (checks L/R mapping).
Frames are piped straight into ffmpeg (H.264, yuv420p).

Usage:
  python -I tools/render_retarget.py --bvh data/x.bvh --motion motions/x_k1.npz \
     --robot_xml assets/k1_22dof_mjlab.xml --out out.mp4 [--start_s 0 --end_s 10] [--png_at 25.3]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retarget"))
from bvh_utils import forward_kinematics, read_bvh  # noqa: E402
from k1_kinematics import MjcfKinematics  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
W, H, FPS = 1280, 720, 30
HUMAN_SCALE = 0.49
BLUE, RED, GRAY = "#2f6fdb", "#d9453b", "#3a3a3a"
FLAG_TEXT = {"SPIN": "快速转身", "LOW/FLOOR": "深蹲", "FLIGHT": "腾空", "TILT": "大幅倾斜", "FAST": "快速移动"}
SKIP_BODIES = {"head_realsense_rgb_link", "head_booster_stereo_rgb_link"}


def side_color(name: str) -> str:
  n = name.lower()
  if "left" in n:
    return BLUE
  if "right" in n:
    return RED
  return GRAY


def box_edges(corners):
  """12 edges of a box given its 8 corners in (sx,sy,sz) sign order."""
  idx = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
  return [(corners[a], corners[b]) for a, b in idx]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--bvh", required=True)
  ap.add_argument("--motion", required=True, help="mjlab npz (50 Hz)")
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--profile", default=None, help="analyze_bvh.py --json output (segment labels)")
  ap.add_argument("--start_s", type=float, default=0.0)
  ap.add_argument("--end_s", type=float, default=None)
  ap.add_argument("--png_at", type=float, nargs="*", default=None, help="only write PNG stills at these times")
  args = ap.parse_args()

  # ---------------- human ----------------
  m = read_bvh(args.bvh)
  _, hpos = forward_kinematics(m)
  ground = np.percentile(np.minimum(hpos[:, m.index("LeftToe"), 2], hpos[:, m.index("RightToe"), 2]), 1)
  hpos = hpos.copy()
  hpos[..., 2] -= ground
  hpos *= HUMAN_SCALE
  h_edges = [(j, int(p)) for j, p in enumerate(m.parents) if p >= 0]
  h_cols = [side_color(m.names[j]) for j, _ in h_edges]
  hroot = hpos[:, 0]

  # ---------------- robot ----------------
  d = np.load(args.motion)
  rfps = float(d["fps"][0])
  kin = MjcfKinematics(args.robot_xml)
  assert [str(n) for n in d["joint_names"]] == kin.joint_names
  poses = kin.fk(d["root_pos_w"].astype(float), d["root_quat_w"].astype(float), d["joint_pos"].astype(float))
  bodies = [b for b in kin.bodies if b.name not in SKIP_BODIES]
  r_edges = [(kin.bodies[b.parent].name, b.name) for b in bodies if b.parent >= 0]
  r_cols = [side_color(c) for _, c in r_edges]
  boxes = {n: kin.outline_corners_world(poses, n) for n in ("trunk", "left_ankle_roll_link", "right_ankle_roll_link")}
  # forearm tip for display only (K1 has no hand link): 0.15 m along link +-y
  tips = {}
  for side, s in (("left", 1.0), ("right", -1.0)):
    p, rot = poses[f"{side}_elbow_yaw_link"]
    tips[side] = p + rot[:, :, 1] * (0.15 * s)
  rroot = poses["trunk"][0]

  labels = {}
  if args.profile and os.path.exists(args.profile):
    for row in json.load(open(args.profile))["profile"]:
      labels[row["t"]] = " / ".join(FLAG_TEXT.get(f, f) for f in row["flags"])

  T_h = hpos.shape[0]
  t_total = min(T_h / m.fps, d["joint_pos"].shape[0] / rfps)
  t_end = t_total if args.end_s is None else args.end_s
  times = np.arange(args.start_s, t_end - 1e-6, 1.0 / FPS)

  # smoothed camera centres (world xy follows each root)
  def smooth(x, k=15):
    ker = np.ones(k) / k
    return np.stack([np.convolve(np.pad(x[:, i], (k // 2, k // 2), mode="edge"), ker, "valid") for i in range(2)], 1)

  hcam, rcam = smooth(hroot[:, :2]), smooth(rroot[:, :2], 25)

  # ---------------- figure ----------------
  fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
  axes = [fig.add_axes([0.0, 0.05, 0.5, 0.82], projection="3d"), fig.add_axes([0.5, 0.05, 0.5, 0.82], projection="3d")]
  half = 0.5
  for ax, title in zip(axes, (f"人体动捕（LAFAN1，缩放 ×{HUMAN_SCALE}）", "Booster K1 重定向结果（训练参考）")):
    ax.set_box_aspect((1, 1, 0.95 / (2 * half)), zoom=1.32)
    ax.view_init(elev=12, azim=-70)
    ax.set_axis_off()
    ax.set_title(title, fontsize=15, pad=-6)
    ax.set_proj_type("persp", focal_length=0.6)
  fig.text(0.5, 0.955, "dance1_subject2 → Booster K1　重定向预览", ha="center", fontsize=19, weight="bold", color="#222")
  txt_time = fig.text(0.02, 0.905, "", fontsize=13, color="#444")
  txt_flag = fig.text(0.98, 0.905, "", fontsize=13, color="#c0392b", ha="right", weight="bold")
  fig.text(0.5, 0.02, "蓝 = 左侧肢体　红 = 右侧肢体　灰线 = 根部轨迹", fontsize=12, color="#666", ha="center")

  def grid_lines(ax):
    return [ax.plot([], [], [], color="#cfcfcf", lw=0.8)[0] for _ in range(14)]

  h_grid, r_grid = grid_lines(axes[0]), grid_lines(axes[1])
  h_lines = [axes[0].plot([], [], [], color=c, lw=3.2, solid_capstyle="round")[0] for c in h_cols]
  h_head = axes[0].plot([], [], [], "o", color=GRAY, ms=9)[0]
  r_lines = [axes[1].plot([], [], [], color=c, lw=5, solid_capstyle="round")[0] for c in r_cols]
  r_tips = {s: axes[1].plot([], [], [], color=(BLUE if s == "left" else RED), lw=4, solid_capstyle="round")[0] for s in tips}
  r_box = {n: [axes[1].plot([], [], [], color=side_color(n), lw=1.6)[0] for _ in range(12)] for n in boxes}
  r_head = axes[1].plot([], [], [], "o", color=GRAY, ms=11)[0]
  h_trail = axes[0].plot([], [], [], color="#9aa7b8", lw=1)[0]
  r_trail = axes[1].plot([], [], [], color="#9aa7b8", lw=1)[0]

  def set_window(ax, grid, c):
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_zlim(0, 0.95)
    step = 0.2
    xs = np.arange(np.floor((c[0] - half) / step) * step, c[0] + half + 1e-9, step)
    ys = np.arange(np.floor((c[1] - half) / step) * step, c[1] + half + 1e-9, step)
    k = 0
    for x in xs:
      if k < len(grid) and c[0] - half <= x <= c[0] + half:
        grid[k].set_data_3d([x, x], [c[1] - half, c[1] + half], [0, 0]); k += 1
    for y in ys:
      if k < len(grid) and c[1] - half <= y <= c[1] + half:
        grid[k].set_data_3d([c[0] - half, c[0] + half], [y, y], [0, 0]); k += 1
    for g in grid[k:]:
      g.set_data_3d([], [], [])

  def draw(t):
    hi = min(int(round(t * m.fps)), T_h - 1)
    ri = min(int(round(t * rfps)), rroot.shape[0] - 1)
    set_window(axes[0], h_grid, hcam[hi])
    set_window(axes[1], r_grid, rcam[ri])
    P = hpos[hi]
    for ln, (j, p) in zip(h_lines, h_edges):
      ln.set_data_3d([P[p, 0], P[j, 0]], [P[p, 1], P[j, 1]], [P[p, 2], P[j, 2]])
    hd = P[m.index("Head")]
    h_head.set_data_3d([hd[0]], [hd[1]], [hd[2] + 0.03])
    a = max(0, hi - 60)
    h_trail.set_data_3d(hroot[a:hi + 1, 0], hroot[a:hi + 1, 1], np.zeros(hi + 1 - a))
    for ln, (pn, cn) in zip(r_lines, r_edges):
      p0, p1 = poses[pn][0][ri], poses[cn][0][ri]
      ln.set_data_3d([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]])
    for s, ln in r_tips.items():
      p0, p1 = poses[f"{s}_elbow_yaw_link"][0][ri], tips[s][ri]
      ln.set_data_3d([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]])
    for n, lns in r_box.items():
      for ln, (p0, p1) in zip(lns, box_edges(boxes[n][ri])):
        ln.set_data_3d([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]])
    hp, hr = poses["aahead_pitch_link"]
    head = hp[ri] + hr[ri] @ np.array([0.01, 0.0, 0.08])
    r_head.set_data_3d([head[0]], [head[1]], [head[2]])
    b = max(0, ri - 100)
    r_trail.set_data_3d(rroot[b:ri + 1, 0], rroot[b:ri + 1, 1], np.zeros(ri + 1 - b))
    txt_time.set_text(f"t = {t:6.2f} s / {t_total:.1f} s")
    txt_flag.set_text(labels.get(int(t), ""))

  if args.png_at:
    for t in args.png_at:
      draw(t)
      out = f"{os.path.splitext(args.out)[0]}_{t:06.2f}.png"
      fig.savefig(out, dpi=100)
      print("wrote", out)
    return

  tmp = os.path.splitext(args.out)[0] + ".part.mp4"
  ff = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
     "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", tmp],
    stdin=subprocess.PIPE,
  )
  for i, t in enumerate(times):
    draw(t)
    fig.canvas.draw()
    ff.stdin.write(bytes(fig.canvas.buffer_rgba()))
    if i % 300 == 0:
      print(f"{args.out}: {i}/{len(times)}", flush=True)
  ff.stdin.close()
  if ff.wait() == 0:
    os.replace(tmp, args.out)
    print("wrote", args.out)
  else:
    sys.exit("ffmpeg failed")


if __name__ == "__main__":
  main()
