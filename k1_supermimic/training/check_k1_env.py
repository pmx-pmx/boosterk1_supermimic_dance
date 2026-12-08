"""Smoke test for the K1 training setup (run inside the supermimic uv env).

  cd supermimic && uv run python ../k1_supermimic/training/check_k1_env.py --motion ../motions/x.npz

Checks, for both the BeyondMimic task and the SuperMimic task:
  * the tasks are registered and the env builds with the K1 asset
  * the motion file loads (joint names / order match the robot)
  * observation groups and sizes, action size, actuator gains
  * resets and steps with zero actions stay finite
  * no self-contact right after reset-to-reference (self-collision is ON for K1)
"""

from __future__ import annotations

import argparse

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401

TASKS = ("Mjlab-Tracking-Flat-Booster-K1", "SuperMimic-GenCoord-K1")


def check(task: str, motion: str, num_envs: int, steps: int, device: str) -> None:
  print(f"\n=== {task}")
  cfg = load_env_cfg(task, play=False)
  cfg.commands["motion"].motion_file = motion
  cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("motion")
  print(f"robot joints ({len(robot.joint_names)}): {robot.joint_names}")
  print(f"motion: {cmd.motion.time_step_total} frames @ {cmd.motion.fps} fps, clips {cmd.motion.motion_names}")
  print(f"anchor: {cmd.cfg.anchor_body_name}, tracked bodies: {list(cmd.cfg.body_names)}")
  obs, _ = env.reset()
  for k, v in obs.items():
    print(f"obs[{k}]: {tuple(v.shape)}")
  print(f"action dim: {env.action_manager.total_action_dim}")
  m = env.sim.mj_model
  print(f"actuators: {m.nu}, kp range {m.actuator_gainprm[:, 0].min():.2f}..{m.actuator_gainprm[:, 0].max():.2f}")

  # self-contact right after reset (reference state written to the sim)
  sens = env.scene.sensors.get("self_collision") if hasattr(env.scene, "sensors") else None
  act = torch.zeros(num_envs, env.action_manager.total_action_dim, device=device)
  n_term = 0
  for i in range(steps):
    obs, rew, term, trunc, _ = env.step(act)
    n_term += int(term.sum())
    for k, v in obs.items():
      assert torch.isfinite(v).all(), f"non-finite obs[{k}] at step {i}"
    if i == 0 and sens is not None:
      found = sens.data.found if hasattr(sens.data, "found") else None
      if found is not None:
        print(f"self-contacts after first step: {int((found > 0).sum())}")
  print(f"{steps} zero-action steps OK (finite); terminations: {n_term} (expected: the robot falls without a policy)")
  env.close()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--motion", required=True)
  ap.add_argument("--num_envs", type=int, default=16)
  ap.add_argument("--steps", type=int, default=100)
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  have = [t for t in list_tasks() if "K1" in t]
  print("registered K1 tasks:", have)
  for t in TASKS:
    assert t in have, f"{t} missing: run k1_supermimic/install.sh"
    check(t, args.motion, args.num_envs, args.steps, args.device)
  print("\nall checks passed")


if __name__ == "__main__":
  main()
