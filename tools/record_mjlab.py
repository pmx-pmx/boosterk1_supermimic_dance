"""Read an offline SuperMimic configuration or record its closed-loop mjlab replay."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path


def read_wandb(path):
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    config = {}
    dataset = DataStore()
    dataset.open_for_scan(str(path))
    try:
        while (buffer := dataset.scan_data()) is not None:
            record = Record.FromString(buffer)
            if record.HasField("run"):
                items = record.run.config.update
            elif record.HasField("config"):
                items = record.config.update
            else:
                continue
            for item in items:
                if item.key in {"env_cfg", "runner_cfg"}:
                    config[item.key] = json.loads(item.value_json)
            if config.keys() >= {"env_cfg", "runner_cfg"}:
                return config
    finally:
        dataset.close()
    raise ValueError(f"SuperMimic run configuration not found in {path}")


def record(args):
    import imageio.v2 as imageio
    import mjlab.tasks  # noqa: F401
    import mujoco
    import numpy as np
    import supermimic.tasks  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.utils.torch import configure_torch_backends
    from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.tasks.task_spec import build_actor_obs_td

    configure_torch_backends()
    runner = load_runner_cfg(json.loads(args.config.read_text(encoding="utf-8")))
    check_representation_matches(args.task, runner.representation)
    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = 1
    cfg.seed = 0
    cfg.auto_reset = False
    cfg.commands["motion"].motion_file = str(args.motion)
    cfg.commands["motion"].sampling_mode = "start"
    cfg.observations["actor"].enable_corruption = False
    with np.load(args.motion, allow_pickle=False) as motion:
        reference_frames = len(motion["joint_pos"])
        reference_fps = float(motion["fps"].item())
    if reference_frames < 1:
        raise ValueError("Empty reference motion")

    with ExitStack() as resources:
        base = ManagerBasedRlEnv(cfg=cfg, device=args.device)
        resources.callback(base.close)
        env = RslRlVecEnvWrapper(base)
        dt = base.step_dt
        if not math.isclose(reference_fps, 1 / dt, rel_tol=1e-3):
            raise ValueError(f"Motion is {reference_fps} Hz, expected {1 / dt} Hz for {args.task}")
        if args.fps > (1 / dt) + 1e-6:
            raise ValueError("Video fps cannot exceed the environment's control rate")
        requested_steps = reference_frames - 1
        if args.seconds > 0:
            requested_steps = min(requested_steps, math.ceil(args.seconds / dt))

        world = build_world_model(runner, env, args.device)
        world.load_bundle(torch.load(args.run_dir / "world_model.pt", map_location=args.device, weights_only=True))
        actor = build_actor(runner, world, args.device)
        actor.load_state_dict(torch.load(args.run_dir / "actor.pt", map_location=args.device, weights_only=True))
        actor.eval()
        env.reset()
        command = base.command_manager.get_term("motion")
        command.reset_to_frame(torch.tensor([0], device=base.device), 0)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.sim.sense()
        command.update_relative_body_poses()
        base.observation_manager.compute(update_history=True)
        if int(command.time_steps[0]) != 0:
            raise RuntimeError("Reference reset did not reach frame zero")
        obs = env.get_observations()
        history = obs["actor"].unsqueeze(1).repeat(1, runner.history_length, 1)

        model = base.sim.mj_model
        model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
        renderer = mujoco.Renderer(model, height=args.height, width=args.width)
        resources.callback(renderer.close)
        render_data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 2.0, -15, 120
        root_body = int(base.scene["robot"].indexing.body_ids[0])
        writer = resources.enter_context(imageio.get_writer(
            str(args.output / "mjlab.mp4"), fps=args.fps, codec="libx264", macro_block_size=1,
            pixelformat="yuv420p", ffmpeg_params=["-movflags", "+faststart"],
        ))

        def render_frame():
            render_data.qpos[:] = base.sim.data.qpos[0].cpu().numpy()
            render_data.qvel[:] = base.sim.data.qvel[0].cpu().numpy()
            mujoco.mj_forward(model, render_data)
            camera.lookat[:] = render_data.xpos[root_body]
            renderer.update_scene(render_data, camera=camera)
            writer.append_data(renderer.render())

        termination = []
        simulated_steps = 0
        rendered_frames = 1
        min_height = float(command.robot_anchor_pos_w[0, 2])
        with torch.inference_mode():
            render_frame()
            for simulated_steps in range(1, requested_steps + 1):
                auxiliary = world.representation.extract_aux_state(obs["full_state"])
                goals = {task.name: task.extract_training_goal(command.motion, command.time_steps.clone(), auxiliary)
                         for task in actor.task_specs}
                action = actor(build_actor_obs_td(goals, history))
                obs, _, done, _ = env.step(action)
                history = torch.cat([history[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                min_height = min(min_height, float(command.robot_anchor_pos_w[0, 2]))
                terminated = bool(done[0])
                if terminated or simulated_steps * dt * args.fps >= rendered_frames - 1e-6:
                    render_frame()
                    rendered_frames += 1
                if terminated:
                    manager = base.termination_manager
                    termination = [term for term in manager.active_terms if bool(manager.get_term(term)[0])]
                    break
                if simulated_steps % 100 == 0:
                    print(f"{simulated_steps}/{requested_steps} simulation steps")
        final_frame = int(command.time_steps[0])

    report = {
        "simulator": "mjlab (MuJoCo Warp)", "play_configuration": True, "seed": 0,
        "steps": simulated_steps, "requested_steps": requested_steps, "simulated_seconds": simulated_steps * dt,
        "reference_frames": reference_frames, "final_reference_frame": final_frame,
        "completed_full_motion": final_frame == reference_frames - 1 and not termination,
        "termination": termination, "min_trunk_height_m": min_height,
        "video_frames": rendered_frames, "video_fps": args.fps,
    }
    (args.output / "rollout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    cfg = modes.add_parser("config")
    cfg.add_argument("path", type=Path)
    rec = modes.add_parser("record")
    for flag in ("run-dir", "motion", "config", "output"):
        rec.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("task", "device"):
        rec.add_argument(f"--{flag}", required=True)
    for flag in ("width", "height", "fps"):
        rec.add_argument(f"--{flag}", type=int, required=True)
    rec.add_argument("--seconds", type=float, default=0)
    args = parser.parse_args()
    if args.mode == "config":
        print(json.dumps(read_wandb(args.path)))
    else:
        if args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2 or args.fps < 1:
            parser.error("Use positive even width and height, and positive fps")
        record(args)
