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


def build_model(xml: Path, friction: float = 1.0) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(xml))
  spec.option.timestep = SIM_DT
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
  ap.add_argument("--xml", default=str(Path(__file__).resolve().parents[1] / "assets/k1_22dof_mjlab.xml"))
  ap.add_argument("--seconds", type=float, default=0.0, help="0 = whole clip")
  ap.add_argument("--video", default="")
  ap.add_argument("--delay_steps", type=int, default=0, help="command delay in 5 ms physics steps (robot: ~2-8)")
  ap.add_argument("--gain_scale", type=float, default=1.0, help="multiply kp/kd (robustness test, e.g. 0.9 / 1.1)")
  ap.add_argument("--fall_height", type=float, default=0.25, help="trunk z below this = fall")
  ap.add_argument("--fall_ori", type=float, default=0.8,
                  help="|gravity_b(robot) - gravity_b(ref)| above this = fall (training's anchor_ori termination)")
  ap.add_argument("--friction", type=float, default=1.0, help="floor friction (training DR: 0.3-1.2)")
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

  model = build_model(Path(args.xml), args.friction)
  data = mujoco.MjData(model)
  qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in names])
  dadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in names])
  effort = np.array([next(e for p, e in EFFORT if re.fullmatch(p, n)) for n in names])
  trunk = model.body("trunk").id
  gyro = model.sensor("imu_ang_vel")
  gyro_adr = model.sensor_adr[gyro.id]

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

  err_j, err_root, fell = [], [], None
  for t in range(steps):
    x = np.concatenate([np.concatenate(h) for h in hist] + [goal(t)]).astype(np.float32)[None]
    assert x.shape[1] == n_in, f"obs width {x.shape[1]} != onnx input {n_in}"
    out = sess.run(None, {"obs": x, "time_step": np.array([[t]], dtype=np.float32)})
    act = out[0][0].astype(np.float64)
    q_des = q0 + scale * act
    for _ in range(DECIMATION):
      pending.append(q_des)
      q_cmd = pending.pop(0)
      q, qd = data.qpos[qadr], data.qvel[dadr]
      data.qfrc_applied[:] = 0
      data.qfrc_applied[dadr] = np.clip(kp * (q_cmd - q) - kd * qd, -effort, effort)
      mujoco.mj_step(model, data)
    for h, p in zip(hist, proprio(act)):
      h.pop(0)
      h.append(p)
    err_j.append(np.abs(data.qpos[qadr] - jp[min(t + 1, T - 1)]).mean())
    err_root.append(np.linalg.norm(data.xpos[trunk] - rpos[min(t + 1, T - 1)]))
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

  print(f"ran {len(err_j) / 50:.2f}s / {T / 50:.2f}s | mean joint err {np.mean(err_j):.3f} rad | "
        f"mean trunk pos err {np.mean(err_root):.3f} m (max {np.max(err_root):.3f}) | "
        f"{'FELL at %.2fs' % fell if fell is not None else 'no fall'}")
  if frames:
    import imageio.v2 as imageio
    imageio.mimsave(args.video, frames, fps=25)
    print("video ->", args.video)


if __name__ == "__main__":
  main()
