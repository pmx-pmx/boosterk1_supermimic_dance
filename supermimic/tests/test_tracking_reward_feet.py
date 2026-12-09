"""Feet terms of the configurable WM tracking reward (K1 anti-creep)."""

import types

import torch

from supermimic.utils import tracking_reward as TR

BODIES = (
  "trunk", "left_hip_roll_link", "left_knee_pitch_link", "left_ankle_roll_link",
  "right_hip_roll_link", "right_knee_pitch_link", "right_ankle_roll_link",
  "aahead_pitch_link", "left_shoulder_roll_link", "left_elbow_yaw_link",
  "right_shoulder_roll_link", "right_elbow_yaw_link",
)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
B, N, J = 3, len(BODIES), 22


class _Term:
  def __init__(self, weight, params=None):
    self.weight = weight
    self.params = params or {}


def _env(rewards):
  cmd = types.SimpleNamespace(cfg=types.SimpleNamespace(body_names=BODIES))
  return types.SimpleNamespace(
    cfg=types.SimpleNamespace(rewards=rewards),
    command_manager=types.SimpleNamespace(get_term=lambda name: cmd),
  )


def _params(**extra):
  rewards = {"joint_limit": _Term(-2.0), "action_rate_l2": _Term(-0.1)}
  rewards.update(extra)
  return TR.tracking_reward_params_from_env(_env(rewards))


def _identity_args():
  """Prediction == reference: unit root quats, bodies laid out on a line."""
  quat = torch.zeros(B, N, 4)
  quat[..., 0] = 1.0
  pos = torch.zeros(B, N, 3)
  pos[..., 0] = torch.linspace(-0.2, 0.2, N)
  pos[..., 2] = 0.5
  aux = torch.cat([pos[:, 0, :2], torch.zeros(B, 1), quat[:, 0]], dim=-1)
  zeros = torch.zeros(B, N, 3)
  limits = torch.stack([-torch.ones(J), torch.ones(J)], dim=-1)
  return dict(
    aux_state=aux, pred_pos=pos.clone(), pred_rot_mat=TR.matrix_from_quat(quat),
    pred_lin_vel=zeros.clone(), pred_ang_vel=zeros.clone(), joint_state=torch.zeros(B, 2 * J),
    action=torch.zeros(B, J), last_action=torch.zeros(B, J), target_pos=pos.clone(),
    target_quat=quat, target_lin_vel=zeros.clone(), target_ang_vel=zeros.clone(),
    soft_joint_pos_limits=limits, dt=0.02,
  )


def test_parse_feet_terms():
  p = _params(
    feet_pos=_Term(1.0, {"std": 0.05, "body_names": FEET}),
    feet_spacing=_Term(1.0, {"std": 0.03, "body_names": FEET}),
    feet_slip=_Term(-2.0, {"body_names": FEET}),
  )
  assert p.feet_idx == (3, 6)
  assert p.feet_pos == (1.0, 0.05)
  assert p.feet_spacing == (1.0, 0.03)
  assert p.feet_slip == 2.0
  assert p.feet_lin_vel[0] == 0.0


def test_defaults_unchanged_without_feet_terms():
  args = _identity_args()
  p = _params()
  assert p.feet_idx == ()
  torch.testing.assert_close(TR.tracking_reward(**args, params=p), TR.tracking_reward(**args))


def test_inward_feet_lower_reward():
  p = _params(feet_spacing=_Term(1.0, {"std": 0.03, "body_names": FEET}))
  args = _identity_args()
  ok = TR.tracking_reward(**args, params=p)
  args["pred_pos"][:, 3, 1] -= 0.03  # feet 3 cm closer together (y = lateral here)
  args["pred_pos"][:, 6, 1] += 0.03
  narrow = TR.tracking_reward(**args, params=p)
  assert torch.all(narrow < ok - 0.01 * 0.5)  # dt * (1 - exp(-0.06^2/0.03^2)) ~ 0.0196


def test_spacing_invariant_to_common_shift():
  p = _params(feet_spacing=_Term(1.0, {"std": 0.03, "body_names": FEET}))
  base = _identity_args()
  shifted = _identity_args()
  shifted["pred_pos"][:, [3, 6], 0] += 0.04  # both feet shifted together
  only_spacing = TR.TrackingRewardParams(
    root_pos=(0.0, 1.0), root_ori=(0.0, 1.0), body_pos=(0.0, 1.0), body_ori=(0.0, 1.0),
    body_lin_vel=(0.0, 1.0), body_ang_vel=(0.0, 1.0), feet_idx=p.feet_idx, feet_spacing=p.feet_spacing,
  )
  torch.testing.assert_close(
    TR.tracking_reward(**shifted, params=only_spacing), TR.tracking_reward(**base, params=only_spacing)
  )


def test_feet_pos_penalizes_root_relative_shift():
  p = _params(feet_pos=_Term(1.0, {"std": 0.05, "body_names": FEET}))
  base = TR.tracking_reward(**_identity_args(), params=p)
  args = _identity_args()
  args["pred_pos"][:, [3, 6], 0] += 0.04  # both feet 4 cm ahead of the trunk
  assert torch.all(TR.tracking_reward(**args, params=p) < base)


def test_slip_penalty_has_gradient_at_slow_slide():
  p = _params(feet_slip=_Term(-2.0, {"body_names": FEET}))
  args = _identity_args()
  vel = torch.zeros(B, N, 3)
  vel[:, [3, 6], 1] = 0.005  # 0.5 cm/s sideways slide
  vel.requires_grad_(True)
  args["pred_lin_vel"] = vel
  r = TR.tracking_reward(**args, params=p)
  r.sum().backward()
  g = vel.grad[:, [3, 6], 1]
  # d/dv of -dt * 2 * mean_feet(|v|) ~ -dt * 2 / 2 * 0.98 per foot
  assert torch.all(g < -0.015)
  # vertical velocity is not a slip
  assert torch.all(vel.grad[:, [3, 6], 2] == 0)


def test_slip_zero_at_rest():
  err = TR.feet_slip_error(torch.zeros(B, 2, 3), torch.zeros(B, 2, 3))
  torch.testing.assert_close(err, torch.zeros(B))


def _roll_quat(angle: float) -> torch.Tensor:
  return torch.tensor([float(torch.cos(torch.tensor(angle / 2))), float(torch.sin(torch.tensor(angle / 2))), 0.0, 0.0])


def test_root_roll_parsed_and_penalizes_side_lean():
  p = _params(root_roll=_Term(0.5, {"std": 0.05}))
  assert p.root_roll == (0.5, 0.05)
  only = TR.TrackingRewardParams(
    root_pos=(0.0, 1.0), root_ori=(0.0, 1.0), body_pos=(0.0, 1.0), body_ori=(0.0, 1.0),
    body_lin_vel=(0.0, 1.0), body_ang_vel=(0.0, 1.0), root_roll=p.root_roll,
  )
  args = _identity_args()
  upright = TR.tracking_reward(**args, params=only)
  torch.testing.assert_close(upright, torch.full((B,), 0.02 * 0.5))
  lean = TR.matrix_from_quat(_roll_quat(0.05).expand(B, 4))  # ~3 deg side lean of the root
  args["pred_rot_mat"] = args["pred_rot_mat"].clone()
  args["pred_rot_mat"][:, 0] = lean
  leaned = TR.tracking_reward(**args, params=only)
  assert torch.all(leaned < 0.7 * upright)  # exp(-(sin 0.05)^2 / 0.05^2) ~ 0.37


def test_root_roll_ignores_pitch():
  only = TR.TrackingRewardParams(
    root_pos=(0.0, 1.0), root_ori=(0.0, 1.0), body_pos=(0.0, 1.0), body_ori=(0.0, 1.0),
    body_lin_vel=(0.0, 1.0), body_ang_vel=(0.0, 1.0), root_roll=(0.5, 0.05),
  )
  args = _identity_args()
  pitch = torch.tensor([float(torch.cos(torch.tensor(0.4))), 0.0, float(torch.sin(torch.tensor(0.4))), 0.0])
  args["pred_rot_mat"] = args["pred_rot_mat"].clone()
  args["pred_rot_mat"][:, 0] = TR.matrix_from_quat(pitch.expand(B, 4))
  torch.testing.assert_close(TR.tracking_reward(**args, params=only), torch.full((B,), 0.02 * 0.5))
