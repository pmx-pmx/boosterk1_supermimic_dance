"""Sim2sim: run an exported SuperMimic K1 policy (policy_motion.onnx) in plain MuJoCo.

  uv run python sim2sim_mujoco.py --onnx deploy/k1_policy_motion.onnx \
      --motion motions/dance1_subject2_k1_stand.npz [--xml path/k1_22dof_mjlab.xml] [--video out.mp4]

Independent of mjlab / mujoco-warp: observations, goal and PD control are rebuilt
from the ONNX metadata exactly as the robot-side deploy code must do it, so a pass
here also validates the deploy contract.

Policy input  obs = [history (term-major, oldest->newest), goal]
  history terms (actor_obs=proprio):  projected_gravity(3) base_ang_vel(3)
                                      joint_pos - default(22) joint_vel(22) last_action(22)
  goal (10 frames, stride 5 @ 50 Hz): command   = per frame [joint_pos(22), joint_vel(22)]
                                      anchor_ori = per frame rot6d(R_trunk^T R_ref_trunk)
Control: q_des = default + action_scale * action, tau = kp (q_des - q) - kd qd, clipped
         to the effort limit; physics 200 Hz, policy 50 Hz (decimation 4).
         The PD is a MuJoCo position actuator (kp, kv=kd, forcerange) integrated with
         implicitfast, exactly as mjlab trains (BuiltinPositionActuator). An explicit
         PD torque under Euler is unstable for K1's light arms at 5 ms (kd=1 on
         ~0.001 armature): the arms chatter at up to 40 rad/s and shake the robot.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

NUM_GOAL_FRAMES, GOAL_STRIDE = 10, 5
SIM_DT, DECIMATION = 0.005, 4
# effort limits = booster_deploy K1 (k1_mj2); keep in sync with k1_constants.K1_ACTUATOR_GROUPS
EFFORT = [
  (r"aahead_.*", 6.0), (r".*_shoulder_.*|.*_elbow_.*", 14.0), (r".*_hip_pitch_joint", 30.0),
  (r".*_hip_roll_joint", 35.0), (r".*_hip_yaw_joint", 20.0), (r".*_knee_pitch_joint", 40.0),
  (r".*_ankle_.*", 20.0),
]


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
  return m.reshape(3, 3)


def rot6d(m: np.ndarray) -> np.ndarray:
  return m[:, :2].reshape(-1)  # == mat[..., :2].flatten(-2, -1)


def parse_meta(sess: ort.InferenceSession) -> dict:
  raw = sess.get_modelmeta().custom_metadata_map
  meta = {}
  for k, v in raw.items():
    try:
      meta[k] = json.loads(v)
    except (json.JSONDecodeError, TypeError):
      meta[k] = [s for s in v.split(",")] if "," in v else v
  return meta


def floats(x) -> np.ndarray:
  if isinstance(x, (str, int, float)):
    x = [x]
  return np.asarray([float(v) for v in x], dtype=np.float64)


def build_model(xml: Path, friction: float = 1.0, joints=(), kp=(), kd=(), effort=()) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(xml))
  spec.option.timestep = SIM_DT
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # mjlab's integrator
  for name, p, d, e in zip(joints, kp, kd, effort):
    act = spec.add_actuator()
    act.name, act.target, act.trntype = f"pd_{name}", name, mujoco.mjtTrn.mjTRN_JOINT
    act.set_to_position(kp=float(p), kv=float(d))
    act.forcelimited, act.forcerange = True, [-float(e), float(e)]
  floor = spec.worldbody.add_geom()
  floor.name, floor.type, floor.size = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [0, 0, 0.05]
  floor.friction = [friction, 0.005, 0.0001]
  light = spec.worldbody.add_light()
  light.pos, light.dir = [0, 0, 3], [0, 0, -1]
  return spec.compile()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--onnx", required=True)
  ap.add_argument("--motion", required=True)
  # the mjlab copy sits next to its meshes/ (k1_supermimic/assets has no meshes)
  ws = Path(__file__).resolve().parents[2]
  xml_default = ws / "mjlab_research/src/mjlab/asset_zoo/robots/booster_k1/xmls/k1_22dof_mjlab.xml"
  if not xml_default.exists():
    xml_default = Path(__file__).resolve().parents[1] / "assets/k1_22dof_mjlab.xml"
  ap.add_argument("--xml", default=str(xml_default))
  ap.add_argument("--seconds", type=float, default=0.0, help="0 = whole clip")
  ap.add_argument("--video", default="")
  ap.add_argument("--delay_steps", type=int, default=0, help="command delay in 5 ms physics steps (robot: ~2-8)")
  ap.add_argument("--gain_scale", type=float, default=1.0, help="multiply kp/kd (robustness test, e.g. 0.9 / 1.1)")
  ap.add_argument("--fall_height", type=float, default=0.25, help="trunk z below this = fall")
  ap.add_argument("--fall_ori", type=float, default=0.8,
                  help="|gravity_b(robot) - gravity_b(ref)| above this = fall (training's anchor_ori termination)")
  ap.add_argument("--friction", type=float, default=1.0, help="floor friction (training DR: 0.3-1.2)")
  ap.add_argument("--max_drift", type=float, default=0.2,
                  help="trunk xy drift from the reference above this [m] = fail (robot stepped / slid away)")
  ap.add_argument("--max_foot_drift", type=float, default=0.03,
                  help="stance phase (reference feet planted at their start pose): any foot's xy distance "
                       "from the reference foot above this [m] = fail (creep / step / slide)")
  ap.add_argument("--max_spacing_err", type=float, default=0.02,
                  help="stance phase: left-minus-right foot xy vector error vs reference above this [m] = fail "
                       "(stance narrowing / widening / rotation)")
  ap.add_argument("--max_end_foot_err", type=float, default=0.10,
                  help="after the reference first moves a foot (e.g. the final step of nailong): foot xy error "
                       "vs reference above this [m] = fail")
  ap.add_argument("--csv", default="", help="write per-frame feet / trunk data to this CSV")
  args = ap.parse_args()

  sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
  meta = parse_meta(sess)
  names = list(meta["joint_names"])
  kp, kd = floats(meta["joint_stiffness"]), floats(meta["joint_damping"])
  print("kp", kp.round(2).tolist(), "\nkd", kd.round(2).tolist())
  kp, kd = kp * args.gain_scale, kd * args.gain_scale
  q0, scale = floats(meta["default_joint_pos"]), floats(meta["action_scale"])
  if scale.size == 1:
    scale = np.full(len(names), scale[0])
  # ONNX metadata may serialize integral values as decimal strings (for example
  # "10.000").  Accept both integer and float-style representations.
  hist_len = [int(float(h)) for h in meta["observation_history_lengths"]]
  H = max(hist_len)
  obs_names = list(meta["observation_names"])
  print(f"obs terms {obs_names} history {hist_len}")
  n_in = sess.get_inputs()[0].shape[-1]

  mot = np.load(args.motion)
  m_names = [str(s) for s in mot["joint_names"]]
  perm = [m_names.index(n) for n in names]
  jp, jv = mot["joint_pos"][:, perm], mot["joint_vel"][:, perm]
  rpos, rquat = mot["root_pos_w"], mot["root_quat_w"]
  T = len(jp)
  assert int(mot["fps"][0]) == round(1 / (SIM_DT * DECIMATION)), "motion must be 50 fps"

  effort = np.array([next(e for p, e in EFFORT if re.fullmatch(p, n)) for n in names])
  model = build_model(Path(args.xml), args.friction, names, kp, kd, effort)
  data = mujoco.MjData(model)
  act_ids = np.array([model.actuator(f"pd_{n}").id for n in names])
  qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in names])
  dadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in names])
  trunk = model.body("trunk").id
  feet = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
  gyro = model.sensor("imu_ang_vel")
  gyro_adr = model.sensor_adr[gyro.id]

  # reference feet positions (FK of the reference, same model)
  ref_feet = np.zeros((T, 2, 3))
  for i in range(T):
    data.qpos[:3], data.qpos[3:7] = rpos[i], rquat[i]
    data.qpos[qadr] = jp[i]
    mujoco.mj_kinematics(model, data)
    ref_feet[i] = data.xpos[feet]
  mujoco.mj_resetData(model, data)
  # stance phase: until a reference foot leaves its frame-0 position (minus 0.2 s)
  moved = np.nonzero(np.linalg.norm(ref_feet[:, :, :2] - ref_feet[:1, :, :2], axis=-1).max(1) > 0.005)[0]
  stance_end = T if len(moved) == 0 else max(0, int(moved[0]) - 10)

  # start on the reference frame 0
  data.qpos[:3], data.qpos[3:7] = rpos[0], rquat[0]
  data.qpos[qadr] = jp[0]
  mujoco.mj_forward(model, data)

  def proprio(last_act):
    R = data.xmat[trunk].reshape(3, 3)
    return [
      R.T @ np.array([0, 0, -1.0]),
      data.sensordata[gyro_adr : gyro_adr + 3].copy(),
      data.qpos[qadr] - q0,
      data.qvel[dadr].copy(),
      last_act.copy(),
    ]

  def goal(t):
    idx = np.minimum(t + np.arange(NUM_GOAL_FRAMES) * GOAL_STRIDE, T - 1)
    cmd = np.concatenate([jp[idx], jv[idx]], axis=1).reshape(-1)
    Rr = data.xmat[trunk].reshape(3, 3)
    ori = np.concatenate([rot6d(Rr.T @ quat_to_mat(rquat[i])) for i in idx])
    return np.concatenate([cmd, ori])

  act = np.zeros(len(names))
  pending = [jp[0].copy()] * args.delay_steps   # delayed command queue (physics steps)
  hist = [[p] * H for p in proprio(act)]  # mjlab fills the buffer with the first obs on reset
  steps = T if args.seconds <= 0 else min(T, int(args.seconds * 50))
  renderer, frames = None, []
  if args.video:
    renderer = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.5, -15, 120

  err_j, err_root, drift, fell = [], [], [], None
  foot_drift, spacing_err, width, rows, lean = [], [], [], [], []
  leg_pairs = [(names.index(f"left_{j}_joint"), names.index(f"right_{j}_joint"), sg) for j, sg in
               (("hip_pitch", 1), ("hip_roll", -1), ("hip_yaw", -1), ("knee_pitch", 1), ("ankle_pitch", 1), ("ankle_roll", -1))]
  mirror_err = []
  for t in range(steps):
    x = np.concatenate([np.concatenate(h) for h in hist] + [goal(t)]).astype(np.float32)[None]
    assert x.shape[1] == n_in, f"obs width {x.shape[1]} != onnx input {n_in}"
    out = sess.run(None, {"obs": x, "time_step": np.array([[t]], dtype=np.float32)})
    act = out[0][0].astype(np.float64)
    q_des = q0 + scale * act
    for _ in range(DECIMATION):
      pending.append(q_des)
      q_cmd = pending.pop(0)
      data.ctrl[act_ids] = q_cmd
      mujoco.mj_step(model, data)
    for h, p in zip(hist, proprio(act)):
      h.pop(0)
      h.append(p)
    err_j.append(np.abs(data.qpos[qadr] - jp[min(t + 1, T - 1)]).mean())
    err_root.append(np.linalg.norm(data.xpos[trunk] - rpos[min(t + 1, T - 1)]))
    drift.append(np.linalg.norm(data.xpos[trunk][:2] - rpos[min(t + 1, T - 1)][:2]))
    fr, fp = ref_feet[min(t + 1, T - 1)], data.xpos[feet]
    foot_drift.append(np.linalg.norm(fp[:, :2] - fr[:, :2], axis=-1).max())
    spacing_err.append(np.linalg.norm((fp[0, :2] - fp[1, :2]) - (fr[0, :2] - fr[1, :2])))
    width.append((np.linalg.norm(fp[0, :2] - fp[1, :2]), np.linalg.norm(fr[0, :2] - fr[1, :2])))
    Rt_, Rr_ = data.xmat[trunk].reshape(3, 3), quat_to_mat(rquat[min(t + 1, T - 1)])
    roll_of = lambda R: np.degrees(np.arctan2(R[2, 1], R[2, 2]))  # noqa: E731
    lean.append((roll_of(Rt_), roll_of(Rr_)))
    ql, qr_ = data.qpos[qadr], jp[min(t + 1, T - 1)]
    mirror_err.append((max(abs(ql[a] - sg * ql[b]) for a, b, sg in leg_pairs),
                       max(abs(qr_[a] - sg * qr_[b]) for a, b, sg in leg_pairs)))
    if args.csv:
      Rt, Rr = data.xmat[trunk].reshape(3, 3), quat_to_mat(rquat[min(t + 1, T - 1)])
      pitch = lambda R: np.degrees(np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])))  # noqa: E731
      rows.append([(t + 1) / 50, int(t + 1 < stance_end), drift[-1], pitch(Rt), pitch(Rr), *fp[0, :2], *fp[1, :2],
                   *fr[0, :2], *fr[1, :2], width[-1][0], width[-1][1], foot_drift[-1], spacing_err[-1],
                   lean[-1][0], lean[-1][1], mirror_err[-1][0], mirror_err[-1][1]])
    g_robot = data.xmat[trunk].reshape(3, 3).T @ np.array([0, 0, -1.0])
    g_ref = quat_to_mat(rquat[min(t + 1, T - 1)]).T @ np.array([0, 0, -1.0])
    if (data.xpos[trunk][2] < args.fall_height or np.linalg.norm(g_robot - g_ref) > args.fall_ori) and fell is None:
      fell = t / 50
      print(f"FALL at t={fell:.2f}s (trunk z {data.xpos[trunk][2]:.3f} m, gravity err {np.linalg.norm(g_robot - g_ref):.2f})")
      break
    if renderer is not None and t % 2 == 0:
      cam.lookat[:] = data.xpos[trunk]
      renderer.update_scene(data, cam)
      frames.append(renderer.render())

  max_drift = float(np.max(drift))
  n_st = min(len(foot_drift), stance_end)
  fd, se, w = np.array(foot_drift), np.array(spacing_err), np.array(width)
  max_foot = float(fd[:n_st].max()) if n_st else 0.0
  max_spacing = float(se[:n_st].max()) if n_st else 0.0
  k = int(np.argmax(se[:n_st])) if n_st else 0
  t_foot = int(np.argmax(fd[:n_st])) if n_st else 0
  end_foot = float(fd[n_st:].max()) if len(fd) > n_st else 0.0
  verdict = ("FELL at %.2fs" % fell if fell is not None
             else "DRIFT %.2f m > %.2f m" % (max_drift, args.max_drift) if max_drift > args.max_drift
             else "FOOT DRIFT %.3f m > %.3f m" % (max_foot, args.max_foot_drift) if max_foot > args.max_foot_drift
             else "SPACING %.3f m > %.3f m" % (max_spacing, args.max_spacing_err) if max_spacing > args.max_spacing_err
             else "END FOOT ERR %.3f m > %.3f m" % (end_foot, args.max_end_foot_err) if end_foot > args.max_end_foot_err
             else "no fall")
  ln, me = np.array(lean), np.array(mirror_err)
  st_roll = (f"roll mean {ln[:n_st, 0].mean():+.2f} deg (ref {ln[:n_st, 1].mean():+.2f}), "
             f"max |roll err| {np.abs(ln[:n_st, 0] - ln[:n_st, 1]).max():.2f} deg, "
             f"leg mirror err mean {me[:n_st, 0].mean():.3f} rad (ref {me[:n_st, 1].mean():.3f})") if n_st else ""
  st_w = f"{w[:n_st, 0].min():.3f}-{w[:n_st, 0].max():.3f}" if n_st else "-"
  print(f"ran {len(err_j) / 50:.2f}s / {T / 50:.2f}s | mean joint err {np.mean(err_j):.3f} rad | "
        f"mean trunk pos err {np.mean(err_root):.3f} m (max {np.max(err_root):.3f}) | "
        f"max xy drift {max_drift:.3f} m | stance 0-{stance_end / 50:.2f}s: max foot drift {max_foot:.3f} m "
        f"(at {t_foot / 50:.2f}s), max spacing err {max_spacing:.3f} m (at {k / 50:.2f}s), width {st_w} m | "
        f"{st_roll} | end: max foot err {end_foot:.3f} m | {verdict}")
  if args.csv:
    hdr = ("t_s,stance,trunk_xy_drift_m,pitch_deg,ref_pitch_deg,left_x,left_y,right_x,right_y,"
           "ref_left_x,ref_left_y,ref_right_x,ref_right_y,width_m,ref_width_m,foot_drift_m,spacing_err_m,"
           "roll_deg,ref_roll_deg,leg_mirror_err_rad,ref_leg_mirror_err_rad")
    np.savetxt(args.csv, np.array(rows), delimiter=",", header=hdr, comments="", fmt="%.5f")
    print("csv ->", args.csv)
  if frames:
    import imageio.v2 as imageio
    imageio.mimsave(args.video, frames, fps=25)
    print("video ->", args.video)


if __name__ == "__main__":
  main()
