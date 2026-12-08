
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
