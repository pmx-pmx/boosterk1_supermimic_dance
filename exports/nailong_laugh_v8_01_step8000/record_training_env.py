from pathlib import Path
import json
import numpy as np
import torch
import mujoco
import imageio.v2 as imageio
import mjlab.tasks
import supermimic.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg,build_world_model,build_actor
from supermimic.tasks.task_spec import build_actor_obs_td

configure_torch_backends()
root=Path('/home/cx/k1_supermimic_ws')
out=root/'exports/nailong_laugh_v8_01_step8000'
ckpt=root/'supermimic/logs/SuperMimic-GenCoord-K1/2026-12-06_13-17-02'
cfg=load_env_cfg('SuperMimic-GenCoord-K1',play=True)
cfg.scene.num_envs=1
cfg.auto_reset=False
cfg.commands['motion'].motion_file=str(root/'motions/nailong_laugh_v8_k1_stand.npz')
cfg.observations['actor'].enable_corruption=False
base=ManagerBasedRlEnv(cfg=cfg,device='cuda:0')
env=RslRlVecEnvWrapper(base)
rcfg=SuperMimicRunnerCfg(actor_obs='proprio',history_length=10)
wm=build_world_model(rcfg,env,'cuda:0')
actor=build_actor(rcfg,wm,'cuda:0')
actor.load_state_dict(torch.load(ckpt/'actor.pt',map_location='cuda:0',weights_only=True))
actor.eval()
env.reset()
cmd=base.command_manager.get_term('motion')
obs=env.get_observations()
hist=obs['actor'].unsqueeze(1).repeat(1,10,1)
renderer=mujoco.Renderer(base.sim.mj_model,height=480,width=640)
data=mujoco.MjData(base.sim.mj_model)
cam=mujoco.MjvCamera()
cam.distance=2.0;cam.elevation=-15;cam.azimuth=120
writer=imageio.get_writer(str(out/'nailong_laugh_v8_training_env.mp4'),fps=25,codec='libx264',quality=8)
metrics=[]
terminal=[]
try:
 with torch.inference_mode():
  for step in range(923):
   obs=env.get_observations()
   state=obs['full_state']
   aux=wm.representation.extract_aux_state(state)
   goals={ts.name:ts.extract_training_goal(cmd.motion,cmd.time_steps.clone(),aux) for ts in actor.task_specs}
   td=build_actor_obs_td(goals,hist)
   action=actor(td)
   obs,reward,done,extra=env.step(action)
   hist=torch.cat([hist[:,1:],obs['actor'].unsqueeze(1)],dim=1)
   metrics.append({k:float(v[0].cpu()) for k,v in cmd.metrics.items()})
   if step%2==0:
    data.qpos[:]=base.sim.data.qpos[0].cpu().numpy()
    data.qvel[:]=base.sim.data.qvel[0].cpu().numpy()
    mujoco.mj_forward(base.sim.mj_model,data)
    cam.lookat[:]=data.xpos[base.scene['robot'].indexing.body_ids[0].item()]
    renderer.update_scene(data,camera=cam)
    writer.append_data(renderer.render())
   if step%100==0: print('RECORDED_STEP',step,'root_z',float(cmd.robot_anchor_pos_w[0,2]),flush=True)
   if bool(done[0]):
    terminal=[n for n in base.termination_manager.active_terms if bool(base.termination_manager.get_term(n)[0])]
    print('TERMINATED',step,terminal,flush=True)
    break
finally:
 writer.close();renderer.close();env.close()
report={'checkpoint':str(ckpt),'checkpoint_step':8000,'mode':'Original mjlab MuJoCo-Warp K1 environment; play configuration; actor.pt; no observation noise; no automatic reset','frames_simulated':len(metrics),'seconds':len(metrics)/50,'termination':terminal,'metrics_mean':{k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}}
(out/'training_env_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
