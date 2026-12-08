"""Booster K1 flat-terrain motion tracking (BeyondMimic recipe) for mjlab.

Mirrors mjlab/tasks/tracking/config/g1/env_cfgs.py. K1 has no waist, so the
trunk is both the floating base and the anchor body. The tracked body list
starts with the root ("trunk"), which SuperMimic requires (row 0 = root), and is
chosen so that every chain between tracked bodies has exactly two hinges and
covers all 22 joints (needed by SuperMimic's MaxCoord analytic IK):
  trunk -> hip_roll (hip pitch, roll) -> knee_pitch (hip yaw, knee) -> ankle_roll (ankle pitch, roll)
  trunk -> head_pitch (head yaw, pitch)
  trunk -> shoulder_roll (shoulder pitch, roll) -> elbow_yaw (elbow pitch, elbow yaw)
"""

from mjlab.asset_zoo.robots.booster_k1.k1_constants import (
  ACTUATOR_DELAY_STEPS,
  K1_ACTION_SCALE,
  PD_GAIN_DR_RANGE,
  get_k1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

K1_ROOT_BODY = "trunk"
K1_TRACKED_BODIES = (
  "trunk",
  "left_hip_roll_link",
  "left_knee_pitch_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_pitch_link",
  "right_ankle_roll_link",
  "aahead_pitch_link",
  "left_shoulder_roll_link",
  "left_elbow_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_yaw_link",
)
K1_END_EFFECTORS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_yaw_link", "right_elbow_yaw_link")


def booster_k1_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  self_collision: bool = True,
  actuator_delay: tuple[int, int] = ACTUATOR_DELAY_STEPS,
  pd_gain_dr: bool = True,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_k1_robot_cfg(self_collision=self_collision, actuator_delay=actuator_delay)}

  # Booster deploy PD gains with +-10 % randomization (booster_train recipe).
  if pd_gain_dr:
    cfg.events["pd_gains"] = EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": PD_GAIN_DR_RANGE,
        "kd_range": PD_GAIN_DR_RANGE,
        "operation": "scale",
      },
    )

  # Self-collision is ON by default: the reference motions are made collision-free
  # (retarget/repair_collisions.py), so the policy should not learn motions that
  # pass limbs through each other. Joint-housing pairs are excluded in the MJCF.
  # This sensor is only read by BeyondMimic's self_collisions reward.
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern=K1_ROOT_BODY, entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=K1_ROOT_BODY, entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = K1_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = K1_ROOT_BODY
  motion_cmd.body_names = K1_TRACKED_BODIES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"^(left|right)_foot_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = (K1_ROOT_BODY,)
  cfg.terminations["ee_body_pos"].params["body_names"] = K1_END_EFFECTORS
  cfg.viewer.body_name = K1_ROOT_BODY
  cfg.viewer.distance = 2.0

  if not has_state_estimation:
    new_actor_terms = {
      k: v for k, v in cfg.observations["actor"].terms.items() if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    cfg.observations["actor"] = ObservationGroupCfg(terms=new_actor_terms, concatenate_terms=True, enable_corruption=True)

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events.pop("pd_gains", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
