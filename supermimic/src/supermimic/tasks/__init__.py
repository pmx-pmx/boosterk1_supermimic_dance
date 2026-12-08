"""Register SuperMimic tasks."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

# --- Booster K1 (appended by k1_supermimic/install.sh) ---
from mjlab.tasks.registry import load_rl_cfg as _k1_load_rl_cfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task as _k1_register  # noqa: E402

from .k1_env_cfgs import k1_gencoord_env_cfg, k1_maxcoord_env_cfg  # noqa: E402

for _task_id, _fn in (("SuperMimic-GenCoord-K1", k1_gencoord_env_cfg), ("SuperMimic-MaxCoord-K1", k1_maxcoord_env_cfg)):
  try:
    _k1_register(
      task_id=_task_id,
      env_cfg=_fn(),
      play_env_cfg=_fn(play=True),
      rl_cfg=_k1_load_rl_cfg("Mjlab-Tracking-Flat-Booster-K1"),
    )
  except ValueError:
    pass  # already registered
