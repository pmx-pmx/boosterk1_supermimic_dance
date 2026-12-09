"""SuperMimic environment configurations for Booster K1.

Same overrides SuperMimic applies to G1 in supermimic/tasks/env_cfgs.py
(gencoord_env_cfg / maxcoord_env_cfg), applied on top of the K1 tracking cfg:
  * actor obs = sensor-only proprio [gravity, IMU ang vel, q - q0, qd, a_prev]
  * full_state / goal groups for the world model
  * DR events: foot_friction, base_com (trunk) and encoder_bias (these three form
    the sim context xi), plus for sim-to-real robustness (not part of xi):
    command delay 2-8 physics steps, kp/kd x U(0.9, 1.1) ("pd_gains") and random
    pushes ("push_robot", scaled to K1)
  * base_com x range widened to +-4 cm (mjlab default +-2.5 cm)
  * anti-creep: feet linear-velocity tracking ("feet_lin_vel"), root-relative feet
    position ("feet_pos"), stance width / relative foot offset ("feet_spacing"),
    an L2-norm feet slip penalty ("feet_slip") and a tighter global root kernel; SuperMimic's imagined policy reward reads these
    from cfg.rewards (supermimic.utils.tracking_reward)
  * no self-collision reward, joint-limit weight -2, no end-effector termination
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.config.k1.env_cfgs import K1_ROOT_BODY, booster_k1_flat_tracking_env_cfg

from supermimic.tasks.env_cfgs import (
  _goal_obs_group,
  _sensor_actor_group,
  body_ang_vel_w,
  body_lin_vel_w,
  body_pos_w,
  body_quat_w,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)


# Booster-deploy PD gains are always used (kp/kd must match the robot's deploy
# config; do not change them here alone). Command delay, kp/kd randomization and
# pushes are ON: the policy fell forward on the robot in deep forward bends, and a
# policy trained without delay / pushes had never learned to recover. Trade-off:
# SuperMimic's world model is conditioned only on the sim context (foot friction,
# base COM, encoder bias) and cannot observe these three, so its imagination gets
# noisier. Before deploying, run training/robustness_sweep.sh (delay 0-8 steps x
# gain 0.9 / 1.0 / 1.1): no fall in any case.
# 0-8 steps: the deploy gate sweeps delay 0-8, and the first run (2-8) fell at 0.
SM_ACTUATOR_DELAY: tuple[int, int] = (0, 8)  # physics steps of 5 ms = 0-40 ms
SM_PD_GAIN_DR: bool = True
SM_PUSH_ROBOT: bool = True
# Push = root velocity kick every 1-3 s. A standing dance must absorb a push with
# ankle / hip torque, not with a step: a 0.3 m/s kick moves a 0.5 m tall robot's COM
# beyond its 17 cm foot and so trains stepping (the forward creep / foot shuffling of
# the earlier runs). Linear kicks reduced to +-0.15 m/s.
SM_PUSH_VELOCITY_RANGE: dict[str, tuple[float, float]] = {
  "x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.05, 0.05),
  "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3),
}
# Episode start state. mjlab's tracking default (pose +-5 cm / +-0.1 rad, velocity
# +-0.5 m/s / +-0.52 rad/s, episodes start anywhere in the clip) is made for dynamic
# motions; for a dance on fixed feet it starts episodes mid-bow tilted or moving,
# where the only way not to fall is a step, and with the global root reward a 5 cm
# start offset can only be cancelled by walking. Small ranges here.
SM_START_POSE_RANGE: dict[str, tuple[float, float]] = {
  "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.005, 0.005),
  "roll": (-0.03, 0.03), "pitch": (-0.03, 0.03), "yaw": (-0.1, 0.1),
}
SM_START_VELOCITY_RANGE: dict[str, tuple[float, float]] = {
  "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
  "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-0.2, 0.2),
}
SM_BASE_COM_X_RANGE: tuple[float, float] = (-0.04, 0.04)  # m, trunk COM offset along x
# Lateral trunk COM offset: mjlab's +-5 cm (G1-sized) is a quarter of K1's 19 cm stance;
# the proprio policy cannot see it, so it learns a per-episode side lean / asymmetric
# stance. +-2 cm.
SM_BASE_COM_Y_RANGE: tuple[float, float] = (-0.02, 0.02)
# Side lean: lateral gravity component in the trunk frame vs reference, (weight, std).
SM_ROOT_ROLL: tuple[float, float] = (0.5, 0.05)  # std 0.05 ~ 3 deg

# Anti-creep. Run 20261208T161220Z (feetflat_robust) tracked the bows by taking a
# 4-10 cm step forward at every bow peak (feet moved 22-27 cm over the clip, mean
# global root error 14 cm): the default reward barely sees it (relative body terms
# are re-anchored to the robot, the global root kernel std 0.3 m is loose).
#  * feet_lin_vel: feet must move like the reference feet in the world (the
#    reference keeps stance feet still), std in m/s; a step or slide costs reward.
#  * global root position kernel std 0.3 -> 0.15 m.
FEET_BODIES: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
SM_FEET_LIN_VEL: tuple[float, float] = (1.0, 0.1)  # (weight, std m/s); weight 0 disables
SM_GLOBAL_ROOT_POS_STD: float = 0.15

# Feet terms. Run 20261209T004640Z (feetflat_antistep_10000):
# no more steps, but the stance narrowed monotonically from 0.193 m to 0.082 m over
# 0-17 s (reference: constant 0.192 m) while loaded feet slid ~0.5 cm/s; the left
# foot also ended 1-3 cm ahead of the right (stance rotation). The Gaussian
# feet_lin_vel kernel (std 0.1 m/s) has ~zero gradient at such slow slides and the
# root-relative body_pos kernel (std 0.3 m) hardly notices 5 cm, so:
#  * feet_pos: root-relative feet position, tight std (m)
#  * feet_spacing: left-minus-right foot vector (xy) vs reference, std (m)
#  * feet_slip: penalty weight on the norm of the feet xy velocity error (m/s)
# Run 20261209T024811Z (feet_pos 1/0.05, feet_spacing 1/0.03, feet_slip -2, root std
# 0.10) kept the feet still but stopped bowing (peak 29 deg vs 63 deg, joint error
# 5x): with the reference's COM beyond the toes, fixed feet and a full bow are
# mutually exclusive, and the heavy feet terms won. The real fix is the balanced
# reference (retarget/balance_reference.py: COM <= 60 %, ZMP 10-85 % of the foot);
# only a light stance-width guard stays.
SM_FEET_POS: tuple[float, float] = (0.0, 0.05)
SM_FEET_SPACING: tuple[float, float] = (0.5, 0.05)
SM_FEET_SLIP: float = 0.0


def _feet_rows(command, body_names: tuple[str, ...]) -> list[int]:
  return [list(command.cfg.body_names).index(n) for n in body_names]


def feet_spacing_error_exp(env, command_name: str, std: float, body_names: tuple[str, ...]) -> torch.Tensor:
  """exp(-|d_robot - d_ref|^2 / std^2), d = left - right foot position (xy)."""
  command = env.command_manager.get_term(command_name)
  l, r = _feet_rows(command, body_names)
  ref = command.body_pos_relative_w[:, l, :2] - command.body_pos_relative_w[:, r, :2]
  rob = command.robot_body_pos_w[:, l, :2] - command.robot_body_pos_w[:, r, :2]
  return torch.exp(-torch.sum((rob - ref) ** 2, dim=-1) / std**2)


def root_roll_error_exp(env, command_name: str, std: float) -> torch.Tensor:
  """exp(-(lean_robot - lean_ref)^2 / std^2), lean = R[2,1] of the anchor (trunk)."""
  from mjlab.utils.lab_api.math import matrix_from_quat

  command = env.command_manager.get_term(command_name)
  ref = matrix_from_quat(command.anchor_quat_w)[:, 2, 1]
  rob = matrix_from_quat(command.robot_anchor_quat_w)[:, 2, 1]
  return torch.exp(-((rob - ref) ** 2) / std**2)


def feet_slip_norm(env, command_name: str, body_names: tuple[str, ...]) -> torch.Tensor:
  """Mean smoothed norm of the feet xy velocity error vs the reference (m/s)."""
  from supermimic.utils.tracking_reward import feet_slip_error

  command = env.command_manager.get_term(command_name)
  idx = _feet_rows(command, body_names)
  ref = command.to_robot_heading(command.body_lin_vel_w[:, idx])
  return feet_slip_error(command.robot_body_lin_vel_w[:, idx], ref)


def k1_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = booster_k1_flat_tracking_env_cfg(play=play, actuator_delay=SM_ACTUATOR_DELAY, pd_gain_dr=SM_PD_GAIN_DR)

  motion = cfg.commands["motion"]
  motion.anchor_body_name = K1_ROOT_BODY
  if not play:  # play mode already starts at frame 0 without offsets
    motion.pose_range = dict(SM_START_POSE_RANGE)
    motion.velocity_range = dict(SM_START_VELOCITY_RANGE)
  # SuperMimic's analytic reward / IK treat tracked-body row 0 as the root.
  assert motion.body_names[0] == K1_ROOT_BODY, motion.body_names

  cfg.observations["actor"] = _sensor_actor_group()
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["goal"] = _goal_obs_group()

  keep = {"foot_friction", "base_com", "encoder_bias", "pd_gains"} | ({"push_robot"} if SM_PUSH_ROBOT else set())
  cfg.events = {n: t for n, t in cfg.events.items() if n in keep}
  if "push_robot" in cfg.events:  # absent in play mode
    cfg.events["push_robot"].params["velocity_range"] = dict(SM_PUSH_VELOCITY_RANGE)
  base_com = cfg.events["base_com"]
  base_com.params["ranges"] = {**base_com.params["ranges"], 0: SM_BASE_COM_X_RANGE, 1: SM_BASE_COM_Y_RANGE}
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.rewards["motion_global_root_pos"].params["std"] = SM_GLOBAL_ROOT_POS_STD
  if SM_FEET_LIN_VEL[0] != 0.0:
    cfg.rewards["feet_lin_vel"] = RewardTermCfg(
      func=tracking_mdp.motion_relative_body_linear_velocity_error_exp,
      weight=SM_FEET_LIN_VEL[0],
      params={"command_name": "motion", "std": SM_FEET_LIN_VEL[1], "body_names": FEET_BODIES},
    )
  if SM_ROOT_ROLL[0] != 0.0:
    cfg.rewards["root_roll"] = RewardTermCfg(
      func=root_roll_error_exp, weight=SM_ROOT_ROLL[0], params={"command_name": "motion", "std": SM_ROOT_ROLL[1]}
    )
  feet = {"command_name": "motion", "body_names": FEET_BODIES}
  if SM_FEET_POS[0] != 0.0:
    cfg.rewards["feet_pos"] = RewardTermCfg(
      func=tracking_mdp.motion_relative_body_position_error_exp,
      weight=SM_FEET_POS[0],
      params={**feet, "std": SM_FEET_POS[1]},
    )
  if SM_FEET_SPACING[0] != 0.0:
    cfg.rewards["feet_spacing"] = RewardTermCfg(
      func=feet_spacing_error_exp, weight=SM_FEET_SPACING[0], params={**feet, "std": SM_FEET_SPACING[1]}
    )
  if SM_FEET_SLIP != 0.0:
    cfg.rewards["feet_slip"] = RewardTermCfg(func=feet_slip_norm, weight=SM_FEET_SLIP, params=dict(feet))
  cfg.terminations.pop("ee_body_pos", None)
  return cfg


def k1_maxcoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = k1_gencoord_env_cfg(play=play)
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "body_pos_w": ObservationTermCfg(func=body_pos_w, params={"command_name": "motion"}),
      "body_quat_w": ObservationTermCfg(func=body_quat_w, params={"command_name": "motion"}),
      "body_lin_vel_w": ObservationTermCfg(func=body_lin_vel_w, params={"command_name": "motion"}),
      "body_ang_vel_w": ObservationTermCfg(func=body_ang_vel_w, params={"command_name": "motion"}),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["goal"] = _goal_obs_group()
  return cfg
