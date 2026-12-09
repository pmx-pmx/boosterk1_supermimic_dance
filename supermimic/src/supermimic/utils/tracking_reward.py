"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


@dataclass(frozen=True)
class TrackingRewardParams:
  """(weight, std) of each tracking term and the penalty weights.

  Defaults = the mjlab tracking recipe (and SuperMimic's joint-limit weight -2).
  ``StateRepresentation.bind`` fills them from ``env.cfg.rewards`` so that the
  imagined reward the policy is trained on matches the env reward.
  ``feet_idx`` (tracked-body rows) enables the feet linear-velocity term: the feet
  must move like the reference feet in the world, so a stance foot that the
  reference keeps still cannot step or slide (std in m/s).
  """

  root_pos: tuple[float, float] = (0.5, 0.3)
  root_ori: tuple[float, float] = (0.5, 0.4)
  body_pos: tuple[float, float] = (1.0, 0.3)
  body_ori: tuple[float, float] = (1.0, 0.4)
  body_lin_vel: tuple[float, float] = (1.0, 1.0)
  body_ang_vel: tuple[float, float] = (1.0, 3.14)
  action_rate: float = 0.1
  joint_limit: float = 2.0
  feet_idx: tuple[int, ...] = ()
  feet_lin_vel: tuple[float, float] = (0.0, 0.1)


DEFAULT_TRACKING_REWARD = TrackingRewardParams()

# env.cfg.rewards term name -> TrackingRewardParams field (weight, std)
_ENV_TERMS = {
  "motion_global_root_pos": "root_pos",
  "motion_global_root_ori": "root_ori",
  "motion_body_pos": "body_pos",
  "motion_body_ori": "body_ori",
  "motion_body_lin_vel": "body_lin_vel",
  "motion_body_ang_vel": "body_ang_vel",
}
FEET_LIN_VEL_TERM = "feet_lin_vel"


def tracking_reward_params_from_env(env) -> TrackingRewardParams:
  """Weights / stds from ``env.cfg.rewards``; a term missing there keeps its
  default (so G1 configs that do not touch them behave as before)."""
  rewards = env.cfg.rewards
  kw: dict = {}
  for name, field in _ENV_TERMS.items():
    term = rewards.get(name)
    if term is not None:
      kw[field] = (float(term.weight), float(term.params["std"]))
  if "action_rate_l2" in rewards:
    kw["action_rate"] = -float(rewards["action_rate_l2"].weight)
  if "joint_limit" in rewards:
    kw["joint_limit"] = -float(rewards["joint_limit"].weight)
  feet = rewards.get(FEET_LIN_VEL_TERM)
  if feet is not None and feet.weight != 0.0:
    body_names = list(env.command_manager.get_term("motion").cfg.body_names)
    names = feet.params["body_names"]
    missing = [n for n in names if n not in body_names]
    if missing:
      raise ValueError(f"{FEET_LIN_VEL_TERM}: {missing} are not tracked bodies {body_names}")
    kw["feet_idx"] = tuple(body_names.index(n) for n in names)
    kw["feet_lin_vel"] = (float(feet.weight), float(feet.params["std"]))
  params = TrackingRewardParams(**kw)
  print(f"[INFO] WM tracking reward: {params}")
  return params


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  params: TrackingRewardParams = DEFAULT_TRACKING_REWARD,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  p = params
  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), *p.root_pos),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      *p.root_ori,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), *p.body_pos),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), *p.body_ori),
    (torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1), *p.body_lin_vel),
    (torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1), *p.body_ang_vel),
  ]
  if p.feet_idx and p.feet_lin_vel[0] != 0.0:
    feet = list(p.feet_idx)
    err = torch.sum((pred_lin_vel[..., feet, :] - tgt_lin_vel[..., feet, :]) ** 2, dim=-1)
    terms.append((err.mean(-1), *p.feet_lin_vel))
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (reward - p.action_rate * action_rate - p.joint_limit * joint_limit)
