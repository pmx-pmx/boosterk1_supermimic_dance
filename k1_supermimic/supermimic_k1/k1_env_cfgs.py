"""SuperMimic environment configurations for Booster K1.

Same overrides SuperMimic applies to G1 in supermimic/tasks/env_cfgs.py
(gencoord_env_cfg / maxcoord_env_cfg), applied on top of the K1 tracking cfg:
  * actor obs = sensor-only proprio [gravity, IMU ang vel, q - q0, qd, a_prev]
  * full_state / goal groups for the world model
  * DR events limited to foot_friction, base_com (trunk) and encoder_bias
    (these three form the sim context xi)
  * no self-collision reward, joint-limit weight -2, no end-effector termination
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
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


# Booster-deploy PD gains are always used. Command delay and kp/kd randomization
# are OFF by default here: SuperMimic's world model is conditioned only on the sim
# context (foot friction, base COM, encoder bias) and cannot observe them, which
# biases imagination. Check robustness with training/sim2sim_mujoco.py
# (--delay_steps, --gain_scale); if it fails, turn these on and retrain.
SM_ACTUATOR_DELAY: tuple[int, int] = (0, 0)  # e.g. (2, 8) = 10-40 ms
SM_PD_GAIN_DR: bool = False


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

  cfg.events = {n: t for n, t in cfg.events.items() if n in {"foot_friction", "base_com", "encoder_bias", "pd_gains"}}
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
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
