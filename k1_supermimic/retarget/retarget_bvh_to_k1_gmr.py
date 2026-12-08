"""Production retargeting: LAFAN1 BVH -> official Booster K1 (22 DoF) with GMR.

Uses GMR (github.com/YanjieZe/GMR) unchanged; registers the official model
(booster_assets/robots/K1/K1_22dof.xml) at runtime as "booster_k1_22dof". GMR's
bundled "booster_k1" (K1_serial.xml) is an older kinematic revision (hip offset
-0.062 vs -0.077, different joint names/limits) and must NOT be used when
training on the official model.

Additions on top of GMR's bvh_to_robot.py (same as numpy_ik_preview.py):
  * joint ranges shrunk to mjlab's soft limits (factor 0.9) -> no joint-limit
    penalty from the reference itself
  * first frame converged before recording
  * per-frame joint velocity clamp (arms 30 rad/s, legs 20 rad/s): K1's 2-DoF
    shoulder is in gimbal lock when the arm is horizontal (shoulder pitch and
    elbow pitch share an axis) and IK otherwise produces 40-90 rad/s spikes
  * self-collision avoidance (mink.CollisionAvoidanceLimit) between the visual
    meshes of 53 non-adjacent link pairs (feet/knees, forearms vs trunk/hips, ...);
    without it ~19% of frames self-penetrate on dance1_subject2
  * solved at 50 Hz (human targets interpolated) so no penetration is
    introduced by resampling afterwards

Output: intermediate npz {fps, root_pos, root_quat_wxyz, dof_pos, joint_names}
-> convert_to_mjlab_npz.py

Usage (inside the GMR env):
  python retarget_bvh_to_k1_gmr.py --bvh dance1_subject2.bvh \
      --k1_xml /path/to/booster_assets/robots/K1/K1_22dof.xml \
      --ik_config bvh_lafan1_to_k1.json --out out/dance1_subject2_k1_raw.npz [--viz]
"""

from __future__ import annotations

import argparse
import pathlib

import mujoco as mj
import numpy as np
from tqdm import tqdm

import sys
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import general_motion_retargeting.params as gmr_params
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.lafan1 import load_bvh_file

ROBOT = "booster_k1_22dof"


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from numpy_ik_preview import DEFAULT_COLLISION_PAIRS  # noqa: E402


def make_retarget_xml(k1_xml: str) -> tuple[pathlib.Path, dict[str, list[str]]]:
  """Copy of the official MJCF (same folder, so meshes resolve) in which only the
  visual meshes collide; returns the path and body -> visual geom names."""
  src = pathlib.Path(k1_xml).resolve()
  tree = ET.parse(src)
  geoms: dict[str, list[str]] = {}
  for body in tree.getroot().find("worldbody").iter("body"):
    for k, g in enumerate(body.findall("geom")):
      visual = g.get("contype") == "0" and g.get("conaffinity") == "0" and g.get("type") == "mesh"
      if visual:
        name = f"{body.get('name')}_vis{k}"
        g.set("name", name)
        g.set("contype", "1")
        g.set("conaffinity", "1")
        geoms.setdefault(body.get("name"), []).append(name)
      else:
        g.set("contype", "0")
        g.set("conaffinity", "0")
  dst = src.with_name(src.stem + "_retarget.xml")
  tree.write(dst)
  return dst, geoms


def upsample_frames(frames, fps_in, fps_out):
  """Interpolate GMR human frames {bone: (pos, quat wxyz)} to fps_out."""
  T = len(frames)
  t_in = np.arange(T) / fps_in
  t_out = np.arange(int(np.floor((T - 1) / fps_in * fps_out + 1e-6)) + 1) / fps_out
  out = [dict() for _ in t_out]
  for bone in frames[0]:
    p = np.array([f[bone][0] for f in frames])
    q = np.array([f[bone][1] for f in frames])
    pp = np.stack([np.interp(t_out, t_in, p[:, k]) for k in range(3)], 1)
    qq = Slerp(t_in, R.from_quat(q, scalar_first=True))(t_out).as_quat(scalar_first=True)
    for i in range(len(t_out)):
      out[i][bone] = [pp[i], qq[i]]
  return out


def register(k1_xml: str, ik_config: str) -> None:
  gmr_params.ROBOT_XML_DICT[ROBOT] = pathlib.Path(k1_xml).resolve()
  gmr_params.IK_CONFIG_DICT["bvh_lafan1"][ROBOT] = pathlib.Path(ik_config).resolve()
  gmr_params.ROBOT_BASE_DICT[ROBOT] = "trunk"
  gmr_params.VIEWER_CAM_DISTANCE_DICT[ROBOT] = 1.6


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--bvh", required=True)
  ap.add_argument("--k1_xml", required=True)
  ap.add_argument("--ik_config", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--fps", type=float, default=30.0, help="BVH frame rate (LAFAN1: 30)")
  ap.add_argument("--ik_fps", type=float, default=50.0, help="solve rate (mjlab control rate)")
  ap.add_argument("--no_collision", action="store_true")
  ap.add_argument("--reverse", action="store_true", help="solve backwards in time; merge with merge_tracks.py")
  ap.add_argument("--coll_margin", type=float, default=0.015)
  ap.add_argument("--limit_factor", type=float, default=0.9)
  ap.add_argument("--vel_limit_arm", type=float, default=30.0)
  ap.add_argument("--vel_limit_leg", type=float, default=20.0)
  ap.add_argument("--viz", action="store_true")
  ap.add_argument("--record_video", default=None)
  args = ap.parse_args()

  xml_path, vis_geoms = make_retarget_xml(args.k1_xml)
  register(str(xml_path), args.ik_config)
  frames, human_height = load_bvh_file(args.bvh, format="lafan1")
  if args.ik_fps and abs(args.ik_fps - args.fps) > 1e-6:
    frames = upsample_frames(frames, args.fps, args.ik_fps)
    args.fps = args.ik_fps
  if args.reverse:
    frames = frames[::-1]
  rt = GMR(src_human="bvh_lafan1", tgt_robot=ROBOT, actual_human_height=human_height, verbose=False)

  import mink  # GMR dependency

  model = rt.model
  hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
  names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in hinge]
  for j in hinge:  # soft limits
    lo, hi = model.jnt_range[j]
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * args.limit_factor
    model.jnt_range[j] = (mid - half, mid + half)
  rt.ik_limits = [mink.ConfigurationLimit(model)]
  if not args.no_collision:
    pairs = [(vis_geoms[a], vis_geoms[b]) for a, b in DEFAULT_COLLISION_PAIRS if a in vis_geoms and b in vis_geoms]
    rt.ik_limits.append(mink.CollisionAvoidanceLimit(
      model=model, geom_pairs=pairs,
      minimum_distance_from_collisions=args.coll_margin,
      collision_detection_distance=args.coll_margin + 0.03,
    ))
    print(f"self-collision avoidance on {len(pairs)} link pairs")

  is_leg = np.array([("hip" in n or "knee" in n or "ankle" in n) for n in names])
  vmax = np.where(is_leg, args.vel_limit_leg, args.vel_limit_arm) / args.fps

  viewer = None
  if args.viz or args.record_video:
    from general_motion_retargeting import RobotMotionViewer
    viewer = RobotMotionViewer(robot_type=ROBOT, motion_fps=args.fps, record_video=bool(args.record_video),
                               video_path=args.record_video or "videos/k1.mp4")

  for _ in range(30):  # converge the first frame
    rt.retarget(frames[0])

  qs, errs, prev = [], [], None
  for f in tqdm(frames, desc="GMR retarget"):
    q = rt.retarget(f)
    errs.append(float(rt.error2()))
    if prev is not None and vmax.max() > 0:
      q[7:] = np.clip(q[7:], prev[7:] - vmax, prev[7:] + vmax)
      rt.configuration.update(q)  # warm start the next frame from the clamped pose
    qs.append(q.copy())
    prev = q.copy()
    if viewer is not None:
      viewer.step(root_pos=q[:3], root_rot=q[3:7], dof_pos=q[7:], human_motion_data=rt.scaled_human_data,
                  rate_limit=args.viz, follow_camera=True)
  if viewer is not None:
    viewer.close()

  qs, errs = np.asarray(qs), np.asarray(errs)
  if args.reverse:
    qs, errs = qs[::-1], errs[::-1]
  pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  np.savez(args.out, fps=args.fps, root_pos=qs[:, :3], root_quat_wxyz=qs[:, 3:7], dof_pos=qs[:, 7:],
           frame_err=errs, joint_names=np.array(names), source=pathlib.Path(args.bvh).name)
  print(f"saved {args.out}: {len(qs)} frames, joints {names}")


if __name__ == "__main__":
  main()
