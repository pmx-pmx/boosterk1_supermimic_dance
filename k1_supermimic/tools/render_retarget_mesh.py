"""Side-by-side retarget video with the real Booster K1 meshes (no MuJoCo needed).

Left : human mocap skeleton (BVH only contains a skeleton), scaled.
Right: Booster K1 rendered from the official STL meshes, posed by numpy FK of
       the MJCF; meshes decimated by vertex clustering, flat Lambert shading,
       back-face culling, painter's-algorithm depth sort, drop shadow.

Usage:
  python -I tools/render_retarget_mesh.py --bvh data/x.bvh --motion motions/x_k1.npz \
     --robot_xml assets/k1_22dof_mjlab.xml --mesh_dir booster_assets/robots/K1/meshes \
     --out out.mp4 [--start_s 0 --end_s 10] [--png_at 3 25.3]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retarget"))
from bvh_utils import forward_kinematics, read_bvh  # noqa: E402
from k1_kinematics import MjcfKinematics  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
W, H, FPS = 1280, 720, 30
HUMAN_SCALE = 0.49
BLUE, RED, GRAY = "#2f6fdb", "#d9453b", "#3a3a3a"
FLAG_TEXT = {"SPIN": "快速转身", "LOW/FLOOR": "深蹲", "FLIGHT": "腾空", "TILT": "大幅倾斜", "FAST": "快速移动"}
LIGHT = np.array([0.35, -0.45, 0.82]); LIGHT /= np.linalg.norm(LIGHT)


# ---------------------------------------------------------------- meshes
def load_stl(path: str) -> np.ndarray:
  with open(path, "rb") as f:
    data = f.read()
  n = int.from_bytes(data[80:84], "little")
  if 84 + 50 * n == len(data):  # binary
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)
  verts = [list(map(float, ln.split()[1:4])) for ln in data.decode().splitlines() if ln.strip().startswith("vertex")]
  return np.array(verts).reshape(-1, 3, 3)


def decimate(tris: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
  """Vertex-clustering decimation -> (vertices, faces)."""
  pts = tris.reshape(-1, 3)
  ext = np.ptp(pts, axis=0).max()
  cell = ext / 400.0
  while True:
    q = np.floor(pts / cell).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    V = np.zeros((cnt.size, 3))
    np.add.at(V, inv, pts)
    V /= cnt[:, None]
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    _, keep = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
    F = F[np.sort(keep)]
    if len(F) <= target or cell > ext:
      return V, F
    cell *= 1.25


def load_robot_meshes(xml_path: str, mesh_dir: str, budget: int):
  root = ET.parse(xml_path).getroot()
  files = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
  parts = []  # (body, vertices, faces, tint)
  for body in root.find("worldbody").iter("body"):
    for g in body.findall("geom"):
      if g.get("type") != "mesh" or g.get("contype") != "0":
        continue  # visual meshes only (contype=0 conaffinity=0 group=1)
      tris = load_stl(os.path.join(mesh_dir, files[g.get("mesh")]))
      parts.append([body.get("name"), tris, g.get("mesh")])
  total = sum(len(p[1]) for p in parts)
  out = []
  for name, tris, mesh in parts:
    target = max(120, int(budget * len(tris) / total) if len(tris) > 3000 else len(tris))
    target = min(target, 1400)
    V, F = decimate(tris, target)
    tint = np.array([0.80, 0.82, 0.86])
    if "Left" in mesh:
      tint = np.array([0.72, 0.80, 0.95])
    elif "Right" in mesh:
      tint = np.array([0.95, 0.78, 0.76])
    if mesh == "K1logo":
      tint = np.array([0.25, 0.32, 0.55])
    out.append((name, V, F, tint))
  return out


# ---------------------------------------------------------------- camera
class Camera:
  def __init__(self, az_deg, el_deg, dist, fov_deg, aspect):
    self.az, self.el, self.dist = np.radians(az_deg), np.radians(el_deg), dist
    self.f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    self.aspect = aspect

  def setup(self, target):
    d = np.array([np.cos(self.el) * np.cos(self.az), np.cos(self.el) * np.sin(self.az), np.sin(self.el)])
    self.pos = target + self.dist * d
    fwd = -d
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    self.Rv = np.stack([right, up, fwd])  # rows

  def project(self, P):
    c = (P - self.pos) @ self.Rv.T
    z = np.maximum(c[..., 2], 1e-3)
    return np.stack([self.f * c[..., 0] / z / self.aspect, self.f * c[..., 1] / z], -1), c[..., 2]


def ground_grid(cam, center, half=1.2, step=0.2):
  segs = []
  x0, y0 = np.floor((center[:2] - half) / step) * step
  for k in range(int(2 * half / step) + 2):
    x = x0 + k * step
    segs.append(np.array([[x, y0, 0], [x, y0 + 2 * half + step, 0]]))
    y = y0 + k * step
    segs.append(np.array([[x0, y, 0], [x0 + 2 * half + step, y, 0]]))
  segs = np.array(segs)
  # clip segments to the camera front by sampling
  s = np.linspace(0, 1, 12)
  pts = segs[:, :1] + (segs[:, 1:] - segs[:, :1]) * s[None, :, None]
  uv, z = cam.project(pts)
  return [p[zz > 0.05] for p, zz in zip(uv, z)]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--bvh", required=True)
  ap.add_argument("--motion", required=True)
  ap.add_argument("--robot_xml", required=True)
  ap.add_argument("--mesh_dir", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--profile", default=None)
  ap.add_argument("--start_s", type=float, default=0.0)
  ap.add_argument("--end_s", type=float, default=None)
  ap.add_argument("--budget", type=int, default=14000, help="total triangles after decimation")
  ap.add_argument("--bvh_offset_s", type=float, default=0.0, help="human time = t + offset")
  ap.add_argument("--bvh_min_s", type=float, default=0.0, help="clamp human time from below")
  ap.add_argument("--png_at", type=float, nargs="*", default=None)
  args = ap.parse_args()

  # human
  m = read_bvh(args.bvh)
  _, hpos = forward_kinematics(m)
  ground = np.percentile(np.minimum(hpos[:, m.index("LeftToe"), 2], hpos[:, m.index("RightToe"), 2]), 1)
  hpos = hpos.copy(); hpos[..., 2] -= ground; hpos *= HUMAN_SCALE
  h_edges = np.array([(int(p), j) for j, p in enumerate(m.parents) if p >= 0])
  h_cols = [BLUE if "Left" in m.names[j] else RED if "Right" in m.names[j] else GRAY for _, j in h_edges]

  # robot
  d = np.load(args.motion)
  rfps = float(d["fps"][0])
  kin = MjcfKinematics(args.robot_xml)
  assert [str(n) for n in d["joint_names"]] == kin.joint_names
  poses = kin.fk(d["root_pos_w"].astype(float), d["root_quat_w"].astype(float), d["joint_pos"].astype(float))
  parts = load_robot_meshes(args.robot_xml, args.mesh_dir, args.budget)
  print("robot triangles after decimation:", sum(len(p[2]) for p in parts))
  bodies = [p[0] for p in parts]
  Vs = [p[1] for p in parts]
  F_all = np.concatenate([p[2] + off for p, off in zip(parts, np.cumsum([0] + [len(v) for v in Vs[:-1]]))])
  tint_all = np.concatenate([np.tile(p[3], (len(p[2]), 1)) for p in parts])
  rroot = poses["trunk"][0]

  labels = {}
  if args.profile and os.path.exists(args.profile):
    for row in json.load(open(args.profile))["profile"]:
      labels[row["t"]] = " / ".join(FLAG_TEXT.get(f, f) for f in row["flags"])

  t_total = d["joint_pos"].shape[0] / rfps
  t_end = t_total if args.end_s is None else args.end_s
  times = np.arange(args.start_s, t_end - 1e-6, 1.0 / FPS)

  def smooth(x, k):
    ker = np.ones(k) / k
    return np.stack([np.convolve(np.pad(x[:, i], (k // 2, k // 2), mode="edge"), ker, "valid") for i in range(2)], 1)

  hcam_xy, rcam_xy = smooth(hpos[:, 0, :2], 15), smooth(rroot[:, :2], 25)

  fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
  panel_w, panel_h = 0.5, 0.80
  axes = []
  for k, title in enumerate((f"人体动捕骨架（BVH，缩放 ×{HUMAN_SCALE}）", "Booster K1 重定向结果（官方模型网格）")):
    ax = fig.add_axes([k * 0.5, 0.06, panel_w, panel_h])
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_axis_off()
    ax.set_title(title, fontsize=15, pad=2)
    axes.append(ax)
  aspect = (panel_w * W) / (panel_h * H)
  cam_h = Camera(-70, 10, 1.75, 40, aspect)
  cam_r = Camera(-70, 10, 1.75, 40, aspect)
  fig.text(0.5, 0.955, "dance1_subject2 → Booster K1　重定向预览", ha="center", fontsize=19, weight="bold", color="#222")
  txt_time = fig.text(0.02, 0.905, "", fontsize=13, color="#444")
  txt_flag = fig.text(0.98, 0.905, "", fontsize=13, color="#c0392b", ha="right", weight="bold")
  fig.text(0.5, 0.02, "左侧肢体：蓝　右侧肢体：红（K1 网格为浅色调）　灰线：根部轨迹", fontsize=12, color="#666", ha="center")

  grid_h = LineCollection([], colors="#d5d5d5", linewidths=0.8); axes[0].add_collection(grid_h)
  grid_r = LineCollection([], colors="#d5d5d5", linewidths=0.8, zorder=1); axes[1].add_collection(grid_r)
  trail_h = LineCollection([], colors="#9aa7b8", linewidths=1.2); axes[0].add_collection(trail_h)
  trail_r = LineCollection([], colors="#9aa7b8", linewidths=1.2, zorder=2.5); axes[1].add_collection(trail_r)
  bones = LineCollection([], linewidths=3.4, capstyle="round"); axes[0].add_collection(bones)
  head_h = axes[0].plot([], [], "o", color=GRAY, ms=10)[0]
  shadow = PolyCollection([], facecolors="#c9ccd1", edgecolors="#c9ccd1", linewidths=0.3, zorder=2); axes[1].add_collection(shadow)
  mesh = PolyCollection([], edgecolors="face", linewidths=0.25, antialiaseds=True, zorder=3); axes[1].add_collection(mesh)

  def draw(t):
    hi = min(int(round(max(t + args.bvh_offset_s, args.bvh_min_s) * m.fps)), hpos.shape[0] - 1)
    ri = min(int(round(t * rfps)), rroot.shape[0] - 1)
    # ----- human
    c = np.array([*hcam_xy[hi], 0.42])
    cam_h.setup(c)
    grid_h.set_segments(ground_grid(cam_h, c))
    a = max(0, hi - 60)
    tr = np.concatenate([hpos[a:hi + 1, 0, :2], np.zeros((hi + 1 - a, 1))], 1)
    trail_h.set_segments([cam_h.project(tr)[0]])
    P = hpos[hi]
    uv, z = cam_h.project(P)
    order = np.argsort(-(z[h_edges[:, 0]] + z[h_edges[:, 1]]))
    bones.set_segments(uv[h_edges[order]])
    bones.set_color([h_cols[i] for i in order])
    hd = cam_h.project(P[m.index("Head")] + np.array([0, 0, 0.03]))[0]
    head_h.set_data([hd[0]], [hd[1]])
    # ----- robot
    c = np.array([*rcam_xy[ri], 0.42])
    cam_r.setup(c)
    grid_r.set_segments(ground_grid(cam_r, c))
    b = max(0, ri - 100)
    tr = np.concatenate([rroot[b:ri + 1, :2], np.zeros((ri + 1 - b, 1))], 1)
    trail_r.set_segments([cam_r.project(tr)[0]])
    Vw = np.concatenate([poses[bn][0][ri] + V @ poses[bn][1][ri].T for bn, V in zip(bodies, Vs)])
    T3 = Vw[F_all]                                            # (N,3,3)
    n = np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    cen = T3.mean(1)
    front = np.einsum("ij,ij->i", n, cam_r.pos - cen) > 0
    T3f, nf, tf = T3[front], n[front], tint_all[front]
    uv, z = cam_r.project(T3f)
    order = np.argsort(-z.mean(1))
    shade = 0.38 + 0.62 * np.clip(nf @ LIGHT, 0, 1)
    cols = np.concatenate([np.clip(tf * shade[:, None], 0, 1), np.ones((len(tf), 1))], 1)
    mesh.set_verts(uv[order])
    mesh.set_facecolor(cols[order])
    sh = T3[~front].copy(); sh[..., 2] = 0.0  # back faces cover the silhouette
    shadow.set_verts(cam_r.project(sh)[0])
    txt_time.set_text(f"t = {t:6.2f} s / {t_total:.1f} s")
    txt_flag.set_text("站立 → 舞蹈起始（补充过渡）" if t < 3.0 and args.bvh_offset_s else labels.get(int(t), ""))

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
