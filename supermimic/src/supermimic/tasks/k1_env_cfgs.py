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
  * anti-creep: feet linear-velocity tracking term ("feet_lin_vel") and a tighter
    global root position kernel; SuperMimic's imagined policy reward reads these
    from cfg.rewards (supermimic.utils.tracking_reward)
  * no self-collision reward, joint-limit weight -2, no end-effector termination
"""

from __future__ import annotations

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
# Push = root velocity kick every 1-3 s. mjlab's default (+-0.5 m/s, +-0.52 rad/s
# roll/pitch) is sized for G1; K1 is about half as tall, so 60 % of it.
SM_PUSH_VELOCITY_RANGE: dict[str, tuple[float, float]] = {
  "x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (-0.1, 0.1),
  "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.5, 0.5),
}
SM_BASE_COM_X_RANGE: tuple[float, float] = (-0.04, 0.04)  # m, trunk COM offset along x

# Anti-creep. Run 20261208T161220Z (feetflat_robust) tracked the bows by taking a
# 4-10 cm step forward at every bow peak (feet moved 22-27 cm over the clip, mean
# global root error 14 cm): the default reward barely sees it (relative body terms
# are re-anchored to the robot, the global root kernel std 0.3 m is loose).
#  * feet_lin_vel: feet must move like the reference feet in the world (the
#    reference keeps stance feet still), std in m/s; a step or slide costs reward.
#  * global root position kernel std 0.3 -> 0.15 m (initial pose offsets are
#    +-5 cm, so 0.15 still leaves room for them).
FEET_BODIES: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
SM_FEET_LIN_VEL: tuple[float, float] = (1.0, 0.1)  # (weight, std m/s); weight 0 disables
SM_GLOBAL_ROOT_POS_STD: float = 0.15


def k1_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = booster_k1_flat_tracking_env_cfg(play=play, actuator_delay=SM_ACTUATOR_DELAY, pd_gain_dr=SM_PD_GAIN_DR)

  motion = cfg.commands["motion"]
  motion.anchor_body_name = K1_ROOT_BODY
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
  base_com.params["ranges"] = {**base_com.params["ranges"], 0: SM_BASE_COM_X_RANGE}
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.rewards["motion_global_root_pos"].params["std"] = SM_GLOBAL_ROOT_POS_STD
  if SM_FEET_LIN_VEL[0] != 0.0:
    cfg.rewards["feet_lin_vel"] = RewardTermCfg(
      func=tracking_mdp.motion_relative_body_linear_velocity_error_exp,
      weight=SM_FEET_LIN_VEL[0],
      params={"command_name": "motion", "std": SM_FEET_LIN_VEL[1], "body_names": FEET_BODIES},
    )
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
