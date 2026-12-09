"""Run headless Isaac Lab RSL-RL playback and stream the rendered frames to MP4."""

import argparse
import importlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-module", required=True, help="Package that registers the task with Gymnasium.")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--export-policy", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    args.enable_cameras = True
    sys.argv = [sys.argv[0], *overrides]
    app = AppLauncher(args).app
    try:
        replay(args, app)
    finally:
        app.close()


def replay(args, app):
    import gymnasium as gym
    import imageio.v2 as imageio
    import torch
    from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit
    from isaaclab_tasks.utils.hydra import hydra_task_config
    from rsl_rl.runners import OnPolicyRunner

    importlib.import_module(args.task_module)

    @hydra_task_config(args.task, args.agent)
    def run(env_cfg, agent_cfg):
        env_cfg.scene.num_envs = 1
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args.device
        agent_cfg.device = args.device
        env_cfg.viewer.resolution = (args.width, args.height)
        for name, asset in vars(env_cfg.scene).items():
            spawn = getattr(asset, "spawn", None)
            if hasattr(spawn, "usd_dir") and spawn.usd_dir is None:
                # The pinned Isaac Lab converter otherwise hardcodes /tmp/IsaacLab.
                spawn.usd_dir = str(args.output / "tmp" / "usd" / name)

        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
        try:
            if isinstance(env.unwrapped, DirectMARLEnv):
                env = multi_agent_to_single_agent(env)
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(str(args.checkpoint), map_location=agent_cfg.device)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            if args.export_policy:
                network = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
                normalizer = getattr(network, "actor_obs_normalizer", getattr(runner, "obs_normalizer", None))
                export_policy_as_jit(network, normalizer=normalizer, path=str(args.output / "exported"), filename="policy.pt")

            dt = env.unwrapped.step_dt
            obs = env.get_observations()
            if isinstance(obs, tuple):
                obs = obs[0]
            resets = 0
            with imageio.get_writer(str(args.output / "isaac.mp4"), fps=1 / dt, codec="libx264", macro_block_size=1,
                                    pixelformat="yuv420p", ffmpeg_params=["-movflags", "+faststart"]) as writer:
                for frame in range(args.steps):
                    if not app.is_running():
                        raise RuntimeError(f"Isaac Sim closed at frame {frame}")
                    writer.append_data(env.unwrapped.render())
                    if frame + 1 < args.steps:
                        with torch.no_grad():
                            obs, _, done, _ = env.step(policy(obs))
                        resets += int(done.sum())
                    if (frame + 1) % 100 == 0:
                        print(f"{frame + 1}/{args.steps} video frames", flush=True)
            rollout = {"simulator": "Isaac Sim", "task": args.task, "video_frames": args.steps,
                       "video_fps": 1 / dt, "step_dt": dt, "episode_resets": resets, "seed": env_cfg.seed}
            (args.output / "rollout.json").write_text(json.dumps(rollout, indent=2) + "\n", encoding="utf-8")
        finally:
            env.close()

    run()


if __name__ == "__main__":
    main()
