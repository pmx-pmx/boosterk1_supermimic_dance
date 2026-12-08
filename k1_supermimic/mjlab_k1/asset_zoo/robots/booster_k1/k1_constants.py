"""Booster K1 (22 DoF) constants for mjlab.

Model: booster_assets/robots/K1/K1_22dof.xml converted by
k1_supermimic/assets/make_k1_mjlab_xml.py -> xmls/k1_22dof_mjlab.xml (meshes in xmls/meshes/).

Actuators = Booster's real-robot deploy settings for K1 dance (booster_deploy,
tasks/beyond_mimic/robots/k1, task "k1_mj2"), so that training and the robot run
the same PD law:
  head 10/2, arms 4/1, hip+knee 80/2, ankle 30/2 (kp N*m/rad / kd N*m*s/rad),
  effort limits 6 / 14 / 30,35,20,40 / 20,20 N*m, q0 = legs 0, shoulder roll -+1.3,
  action scale = 0.25 * effort_limit / kp (booster_deploy computes it the same way).
Training-side robustness (as booster_train): command delay 2-8 physics steps
(10-40 ms at 200 Hz) and kp/kd x U(0.9, 1.1) (event "pd_gains" in the tracking cfg).
Armatures come from the official K1 MJCF.

!! If you change kp/kd/effort here, change the deploy config on the robot too.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

K1_XML: Path = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "booster_k1" / "xmls" / "k1_22dof_mjlab.xml"
assert K1_XML.exists(), f"missing {K1_XML}; run k1_supermimic/install.sh"


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(K1_XML))


##
# Actuators.
##

# group -> (joint regexes [fullmatch], kp, kd, effort limit, armature [K1_22dof.xml])
K1_ACTUATOR_GROUPS: dict[str, tuple[tuple[str, ...], float, float, float, float]] = {
  "head": ((r"aahead_yaw_joint", r"aahead_pitch_joint"), 10.0, 2.0, 6.0, 0.002),
  "arm": (
    (r".*_shoulder_pitch_joint", r".*_shoulder_roll_joint", r".*_elbow_pitch_joint", r".*_elbow_yaw_joint"),
    4.0, 1.0, 14.0, 0.001,
  ),
  "hip_pitch": ((r".*_hip_pitch_joint",), 80.0, 2.0, 30.0, 0.0478125),
  "hip_roll": ((r".*_hip_roll_joint",), 80.0, 2.0, 35.0, 0.0339552),
  "hip_yaw": ((r".*_hip_yaw_joint",), 80.0, 2.0, 20.0, 0.0282528),
  "knee": ((r".*_knee_pitch_joint",), 80.0, 2.0, 40.0, 0.095625),
  "ankle": ((r".*_ankle_pitch_joint", r".*_ankle_roll_joint"), 30.0, 2.0, 20.0, 0.0565),
}

# command delay in physics steps (sim dt 5 ms); (0, 0) disables
ACTUATOR_DELAY_STEPS: tuple[int, int] = (2, 8)
# kp/kd domain randomization (scale range), used by the tracking cfg event "pd_gains"
PD_GAIN_DR_RANGE: tuple[float, float] = (0.9, 1.1)


def make_k1_actuators(delay: tuple[int, int] = ACTUATOR_DELAY_STEPS) -> tuple[BuiltinPositionActuatorCfg, ...]:
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=exprs,
      stiffness=kp,
      damping=kd,
      effort_limit=effort,
      armature=arm,
      delay_min_lag=delay[0],
      delay_max_lag=delay[1],
      delay_update_period=200,  # resample the lag once per second (bus latency is ~constant)
    )
    for exprs, kp, kd, effort, arm in K1_ACTUATOR_GROUPS.values()
  )


K1_ACTUATORS = make_k1_actuators()

##
# Keyframe = booster_deploy default_joint_pos (legs straight, arms down). This is
# q0 for observations and actions. Trunk height from FK so the soles touch z=0.
##

K1_DEFAULT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.552),
  joint_pos={
    "left_shoulder_roll_joint": -1.3,
    "right_shoulder_roll_joint": 1.3,
  },  # unmatched joints -> 0
  joint_vel={".*": 0.0},
)

##
# Collisions. Self-collisions are off by default (as in supermimic_vibed and
# G1's FULL_COLLISION_WITHOUT_SELF): K1's primitive hulls overlap at the hips.
##

_FOOT = r"^(left|right)_foot_collision$"

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(r".*_collision\d*",),
  contype=0,
  conaffinity=1,
  condim={_FOOT: 3, r".*": 1},
  priority={_FOOT: 1, r".*": 0},
  friction={_FOOT: (0.6,)},
)

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision\d*",),
  contype=1,
  conaffinity=1,
  condim={_FOOT: 3, r".*": 1},
  priority={_FOOT: 1, r".*": 0},
  friction={_FOOT: (0.6,)},
)

K1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=K1_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_k1_robot_cfg(
  self_collision: bool = False, actuator_delay: tuple[int, int] = ACTUATOR_DELAY_STEPS
) -> EntityCfg:
  """Fresh Booster K1 EntityCfg (new instance per call)."""
  return EntityCfg(
    init_state=K1_DEFAULT_KEYFRAME,
    collisions=(FULL_COLLISION if self_collision else FULL_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=make_k1_actuators(actuator_delay),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


K1_ACTION_SCALE: dict[str, float] = {}
for _a in K1_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg)
  assert _a.effort_limit is not None
  for _n in _a.target_names_expr:
    K1_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness


if __name__ == "__main__":
  for name, (exprs, kp, kd, e, arm) in K1_ACTUATOR_GROUPS.items():
    print(f"{name:10s} kp={kp:6.1f} kd={kd:4.1f} effort={e:5.1f} scale={0.25 * e / kp:.3f}")
