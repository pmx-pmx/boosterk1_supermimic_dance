"""Record the last saved Nailong v10 policy in the original training simulator."""

import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
import supermimic.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    configure_torch_backends()
    out = Path(__file__).resolve().parent
    root = out.parents[1]
    checkpoint = root / "supermimic/logs/SuperMimic-GenCoord-K1/2026-12-07_00-05-30"
    motion = root / "motions/nailong_laugh_v10_k1_stand.npz"
    actor_path = checkpoint / "actor.pt"
    actor_hash = sha256(actor_path)
    motion_hash = sha256(motion)
    with np.load(motion, allow_pickle=False) as data:
        reference_frames = len(data["joint_pos"])
        control_fps = float(data["fps"].item())
    assert reference_frames == 1073 and control_fps == 50

    cfg = load_env_cfg("SuperMimic-GenCoord-K1", play=True)
    cfg.scene.num_envs = 1
    cfg.seed = 0
    cfg.auto_reset = False
    cfg.commands["motion"].motion_file = str(motion)
    cfg.commands["motion"].sampling_mode = "start"
    cfg.observations["actor"].enable_corruption = False
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base)
    runner_cfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10)
    world_model = build_world_model(runner_cfg, env, "cuda:0")
    actor = build_actor(runner_cfg, world_model, "cuda:0")
    actor.load_state_dict(torch.load(actor_path, map_location="cuda:0", weights_only=True))
    actor.eval()
    env.reset()
    command = base.command_manager.get_term("motion")
    # Environment.reset computes commands once and advances the reference clock.
    # Reset the reference explicitly, using the same state refresh as the viewer.
    command.reset_to_frame(torch.tensor([0], device=base.device), 0)
    base.scene.write_data_to_sim()
    base.sim.forward()
    base.sim.sense()
    command.update_relative_body_poses()
    base.observation_manager.compute(update_history=True)
    assert int(command.time_steps[0]) == 0, "Replay must start at reference frame zero"
    obs = env.get_observations()
    history = obs["actor"].unsqueeze(1).repeat(1, 10, 1)

    width, height, video_fps = 1280, 720, 25
    model = base.sim.mj_model
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    renderer = mujoco.Renderer(model, height=height, width=width)
    render_data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.0, -15, 120
    trunk_id = int(base.scene["robot"].indexing.body_ids[0])
    video = out / "nailong_laugh_v10_step18000_full.mp4"
    writer = imageio.get_writer(
        str(video), fps=video_fps, codec="libx264", quality=None,
        pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    metrics, heights, termination = [], [], []
    metric_names = list(command.metrics)
    frames_written = 0
    simulated_steps = 0
    final_reference_frame = 0

    def render_frame():
        nonlocal frames_written
        render_data.qpos[:] = base.sim.data.qpos[0].cpu().numpy()
        render_data.qvel[:] = base.sim.data.qvel[0].cpu().numpy()
        mujoco.mj_forward(model, render_data)
        camera.lookat[:] = render_data.xpos[trunk_id]
        renderer.update_scene(render_data, camera=camera)
        writer.append_data(renderer.render())
        frames_written += 1

    try:
        with torch.inference_mode():
            render_frame()
            for step in range(reference_frames - 1):
                obs = env.get_observations()
                auxiliary = world_model.representation.extract_aux_state(obs["full_state"])
                goals = {
                    task.name: task.extract_training_goal(command.motion, command.time_steps.clone(), auxiliary)
                    for task in actor.task_specs
                }
                action = actor(build_actor_obs_td(goals, history))
                obs, reward, done, extra = env.step(action)
                history = torch.cat([history[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                values = torch.stack([command.metrics[name][0] for name in metric_names]).cpu().tolist()
                metrics.append(dict(zip(metric_names, values)))
                heights.append(float(command.robot_anchor_pos_w[0, 2]))
                simulated_steps = step + 1
                final_reference_frame = int(command.time_steps[0])
                terminated = bool(done[0])
                if simulated_steps % 2 == 0 or terminated:
                    render_frame()
                if step % 100 == 0:
                    print("RECORDED_STEP", simulated_steps, "REFERENCE_FRAME", final_reference_frame, "ROOT_Z", heights[-1], flush=True)
                if terminated:
                    termination = [name for name in base.termination_manager.active_terms if bool(base.termination_manager.get_term(name)[0])]
                    print("TERMINATION", simulated_steps, termination, flush=True)
                    break
    finally:
        writer.close()
        renderer.close()
        env.close()

    assert sha256(actor_path) == actor_hash, "Checkpoint changed during recording"
    assert sha256(motion) == motion_hash, "Reference motion changed during recording"
    report = {
        "checkpoint_directory": str(checkpoint), "checkpoint_step": 18000,
        "actor_sha256": actor_hash, "motion_file": str(motion), "motion_sha256": motion_hash,
        "mode": "Original mjlab MuJoCo-Warp environment; actor.pt inference; play configuration; seed 0; observation noise off; automatic reset off",
        "reference_frames": reference_frames, "reference_duration_seconds": reference_frames / control_fps,
        "control_fps": control_fps, "simulated_steps": simulated_steps,
        "simulated_seconds": simulated_steps / control_fps, "final_reference_frame": final_reference_frame,
        "completed_full_motion": final_reference_frame >= reference_frames - 1 and not any(name != "motion_end" for name in termination),
        "termination": termination, "minimum_trunk_height_m": min(heights) if heights else None,
        "video_file": video.name, "video_fps": video_fps, "video_frames": frames_written,
        "video_width": width, "video_height": height,
        "metrics_mean": {name: float(np.mean([row[name] for row in metrics])) for name in metric_names} if metrics else {},
    }
    (out / "training_env_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("VIDEO_RESULT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
