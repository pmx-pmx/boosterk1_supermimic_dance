"""Measure loaded foot/ground contact velocities during the first two seconds."""

import argparse
import csv
import inspect
import json
import textwrap
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import record_training_env as recording


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["baseline", "high_friction", "high_solver", "full_soft_limits"], default="baseline")
    case = parser.parse_args().case

    def configure_case(cfg):
        if case == "high_friction":
            cfg.events["foot_friction"].params["ranges"] = (1.2, 1.2)
        elif case == "high_solver":
            cfg.sim.mujoco.iterations = 50
            cfg.sim.mujoco.ls_iterations = 100
        elif case == "full_soft_limits":
            cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 1.0
        return cfg

    # Reuse the exact initialization that produced the delivered video.
    prefix = inspect.getsource(recording.main).split("    width, height, video_fps", 1)[0]
    scope = dict(vars(recording))
    scope["configure_case"] = configure_case
    prefix = prefix.replace("cfg=cfg, device=", "cfg=configure_case(cfg), device=")
    exec(textwrap.dedent("\n".join(prefix.splitlines()[1:])), scope)
    base, env = scope["base"], scope["env"]
    actor, world_model = scope["actor"], scope["world_model"]
    command, history = scope["command"], scope["history"]
    out, motion = scope["out"], scope["motion"]
    out = out / "contact_probe_cases" / case
    out.mkdir(parents=True, exist_ok=True)
    model, data = base.sim.mj_model, base.sim.wp_data
    feet = {
        side: next(i for i in range(model.ngeom) if model.geom(i).name.endswith("/" + side + "_foot_collision"))
        for side in ["left", "right"]
    }
    foot_bodies = {side: int(model.geom_bodyid[geom]) for side, geom in feet.items()}
    capacity = data.contact.pos.shape[0]
    contact_ids = wp.array(np.arange(capacity, dtype=np.int32), dtype=wp.int32, device=base.sim.wp_device)
    forces = wp.zeros(capacity, dtype=wp.spatial_vector, device=base.sim.wp_device)
    model.vis.global_.offwidth = max(1280, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(720, model.vis.global_.offheight)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    render_data = mujoco.MjData(model)
    reference_data = mujoco.MjData(model)
    names = [str(name) for name in scope["np"].load(motion, allow_pickle=False)["joint_names"]]
    joint_addresses = [model.jnt_qposadr[model.joint("robot/" + name).id] for name in names]
    reference = np.load(motion, allow_pickle=False)
    initial_centers = data.geom_xpos.numpy()[0, list(feet.values())]
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.0, -25, 120
    camera.lookat[:] = [*initial_centers[:, :2].mean(axis=0), 0.12]
    video = out / "initial_2s_fixed_feet_slow4x.mp4"
    writer = imageio.get_writer(str(video), fps=6.25, codec="libx264", quality=None,
                               pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-movflags", "+faststart"])
    samples, contact_rows = [], []
    friction = base.sim.wp_model.geom_friction.numpy()[0]
    initial_knees = {
        side: float(data.qpos.numpy()[0, model.jnt_qposadr[model.joint("robot/" + side + "_knee_pitch_joint").id]])
        for side in ["left", "right"]
    }

    def snapshot(frame):
        torch.cuda.synchronize()
        mjw.contact_force(base.sim.wp_model, data, contact_ids, False, forces)
        force = forces.numpy()
        count = int(data.nacon.numpy()[0])
        geoms = data.contact.geom.numpy()[:count]
        positions = data.contact.pos.numpy()[:count]
        normals = data.contact.frame.numpy()[:count, 0]
        distances = data.contact.dist.numpy()[:count]
        contact_dims = data.contact.dim.numpy()[:count]
        contact_friction = data.contact.friction.numpy()[:count]
        cvel = data.cvel.numpy()[0]
        centers = data.geom_xpos.numpy()[0]
        com = data.subtree_com.numpy()[0]
        reference_data.qpos[:] = model.qpos0
        reference_data.qpos[:3] = reference["root_pos_w"][frame]
        reference_data.qpos[3:7] = reference["root_quat_w"][frame]
        reference_data.qpos[joint_addresses] = reference["joint_pos"][frame]
        mujoco.mj_forward(model, reference_data)
        for side, geom in feet.items():
            body = foot_bodies[side]
            root_body = int(model.body_rootid[body])
            loaded = []
            for i, pair in enumerate(geoms):
                if geom not in pair:
                    continue
                other = int(pair[1] if pair[0] == geom else pair[0])
                if other < 0 or int(model.geom_type[other]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
                    continue
                velocity = cvel[body, 3:] + np.cross(cvel[body, :3], positions[i] - com[root_body])
                tangent = velocity - np.dot(velocity, normals[i]) * normals[i]
                normal_force = max(0.0, float(force[i, 0]))
                tangent_force = float(np.linalg.norm(force[i, 1:3]))
                mu = contact_friction[i, :2]
                utilization = 0.0
                if normal_force > 0 and min(mu) > 0:
                    scaled = np.abs(force[i, 1:3]) / mu
                    utilization = float((scaled.sum() if int(model.opt.cone) == 0 else np.linalg.norm(scaled)) / normal_force)
                row = dict(time_s=frame / 50, side=side, normal_force_n=normal_force,
                           tangential_speed_m_s=float(np.linalg.norm(tangent)), distance_m=float(distances[i]),
                           position_x=float(positions[i, 0]), position_y=float(positions[i, 1]),
                           contact_dim=int(contact_dims[i]), sliding_friction=float(mu[0]),
                           tangent_force_n=tangent_force, friction_cone_utilization=utilization)
                contact_rows.append(row)
                if normal_force >= 1 and distances[i] <= 0.002:
                    loaded.append(row)
            load = sum(r["normal_force_n"] for r in loaded)
            speed = sum(r["normal_force_n"] * r["tangential_speed_m_s"] for r in loaded) / load if load else 0.0
            p, ref = centers[geom], reference_data.geom_xpos[geom]
            samples.append(dict(time_s=frame / 50, side=side, x_m=float(p[0]), y_m=float(p[1]), z_m=float(p[2]),
                                ref_x_m=float(ref[0]), ref_y_m=float(ref[1]), ref_z_m=float(ref[2]),
                                normal_force_n=load, loaded=load >= 5,
                                force_weighted_contact_tangent_speed_m_s=speed))
        if frame % 2 == 0:
            render_data.qpos[:] = data.qpos.numpy()[0]
            render_data.qvel[:] = data.qvel.numpy()[0]
            mujoco.mj_forward(model, render_data)
            renderer.update_scene(render_data, camera=camera)
            writer.append_data(renderer.render())

    try:
        with torch.inference_mode():
            snapshot(0)
            for step in range(100):
                obs = env.get_observations()
                auxiliary = world_model.representation.extract_aux_state(obs["full_state"])
                goals = {task.name: task.extract_training_goal(command.motion, command.time_steps.clone(), auxiliary)
                         for task in actor.task_specs}
                action = actor(recording.build_actor_obs_td(goals, history))
                obs, reward, done, extra = env.step(action)
                history = torch.cat([history[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                snapshot(step + 1)
                if bool(done[0]):
                    break
    finally:
        writer.close()
        renderer.close()
        env.close()
    for filename, rows in [("initial_2s_feet.csv", samples), ("initial_2s_contacts.csv", contact_rows)]:
        with (out / filename).open("w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer_csv.writeheader()
            writer_csv.writerows(rows)
    report = dict(case=case, initial_knee_angles_rad=initial_knees,
                  mode="Recording initialization with the explicitly named diagnostic configuration change; seed 0",
                  actor_sha256=scope["actor_hash"], motion_sha256=scope["motion_hash"],
                  loaded_contact_threshold_n=1, loaded_foot_threshold_n=5, max_contact_distance_m=0.002,
                  contact_speed_definition="Normal-force-weighted tangential speed of loaded foot-ground contact points",
                  slow_video=video.name, video_slowdown=4, feet={})
    for side, geom in feet.items():
        rows = [r for r in samples if r["side"] == side]
        p = np.array([[r["x_m"], r["y_m"]] for r in rows])
        ref = np.array([[r["ref_x_m"], r["ref_y_m"]] for r in rows])
        loaded = [r for r in rows[1:] if r["loaded"]]
        speeds = np.array([r["force_weighted_contact_tangent_speed_m_s"] for r in loaded])
        report["feet"][side] = dict(geom=model.geom(geom).name, friction=friction[geom].tolist(),
            xy_net_displacement_m=float(np.linalg.norm(p[-1] - p[0])),
            xy_max_displacement_m=float(np.max(np.linalg.norm(p - p[0], axis=1))),
            reference_xy_net_displacement_m=float(np.linalg.norm(ref[-1] - ref[0])),
            loaded_samples=len(loaded), total_step_samples=len(rows) - 1,
            loaded_contact_speed_mean_m_s=float(np.mean(speeds)) if len(speeds) else None,
            loaded_contact_speed_max_m_s=float(np.max(speeds)) if len(speeds) else None,
            loaded_contact_motion_integral_m=float(speeds.sum() / 50),
            loaded_samples_above_2cm_s=int(sum(v > 0.02 for v in speeds)))
        loaded_points = [r for r in contact_rows if r["side"] == side and r["time_s"] > 0 and r["normal_force_n"] >= 1]
        report["feet"][side]["contact_dims"] = sorted({r["contact_dim"] for r in loaded_points})
        report["feet"][side]["max_friction_cone_utilization"] = max((r["friction_cone_utilization"] for r in loaded_points), default=None)
    (out / "initial_2s_foot_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FOOT_ANALYSIS_RESULT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
