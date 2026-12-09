# Nailong 训练入口

远端训练工作区为 `/home/cx/k1_supermimic_ws`。启动文件 `train_nailong_laugh_v8.sh` 沿用原文件名，目前默认训练 v10 feet-flat balanced。查看实际命令与环境时使用 `--dry-run` 或 `--check`。

```bash
cd /home/cx/k1_supermimic_ws
bash train_nailong_laugh_v8.sh --dry-run
bash train_nailong_laugh_v8.sh --check
MAX_ITERATIONS=10000 RECORD_VIDEO=1 GPU=0 bash train_nailong_laugh_v8.sh
```

当前服务器默认 `SuperMimic-GenCoord-K1`、`NUM_ENVS=4096`、`MAX_ITERATIONS=20000`、`SAVE_INTERVAL=2000`、`RUN_NAME=k1_nailong_laugh_v10_balanced`，使用 proprio 观测、10 帧历史和 W&B offline。可通过 `GPU`、`NUM_ENVS`、`MAX_ITERATIONS`、`SAVE_INTERVAL`、`RUN_NAME`、`MOTION_FILE` 覆盖。新增训练将在最后一轮保存权重。`RECORD_VIDEO=1` 同时录制 mjlab 与原生 MuJoCo，可用 `RECORD_GPU` 和 `RECORD_PROFILE` 配置。

| 参考动作 | NPZ |
| --- | --- |
| v8 大笑 | `motions/nailong_laugh_v8_k1_stand.npz` |
| v10 大笑 | `motions/nailong_laugh_v10_k1_stand.npz` |
| v10 双脚平放 | `motions/nailong_laugh_v10_k1_stand_feetflat.npz` |
| v10 双脚平放平衡版 | `motions/nailong_laugh_v10_k1_stand_feetflat_balanced.npz` |

feet-flat 动作由 `k1_supermimic/retarget/flatten_feet.py` 处理，原始 v10 动作保留。robust 训练包含 2–8 个物理步的指令延迟、0.9–1.1 倍 PD 增益、推力和基座重心扰动。历史 stance 版本在此基础上使用脚相对根节点位置、两脚间距和滑移奖励，并收紧全局根节点位置奖励的高斯核。

| 历史 stance 训练参数 | 配置 |
| --- | --- |
| `feet_pos` | 权重 1.0，标准差 0.05 m |
| `feet_spacing` | 权重 1.0，标准差 0.03 m |
| `feet_slip` | 权重 −2.0 |
| `motion_global_root_pos` | 标准差 0.10 m |

原生 MuJoCo 的严格门槛包含脚位偏移 0.05 m 和双脚间距误差 0.03 m。完整旧版、严格版结果和视频见 [Nailong 训练档案](runs/nailong/README.md)。手动与自动录像配置见 [训练效果录制](tools/README.md)。

### Balanced reference + consistent training setup (after the 6-run review)

Root cause of forward creep, feet moving inward and the degenerate stance run: at the
bow peaks of the feet-flat reference the whole-body COM is beyond the toes (COM up to
108 % of foot length, dynamic ZMP up to 162 %, 185 frames ZMP beyond the toe). A full
bow and fixed feet cannot both happen. The policies chose to step forward
(feetflat_robust), slide the feet (antistep) or bow only 29 deg (stance).

1. `k1_supermimic/retarget/balance_reference.py` builds
   `motions/nailong_laugh_v10_k1_stand_feetflat_balanced.npz` from the feet-flat file
   (the original motion is untouched). It uses the hip strategy: the pelvis moves
   back by up to 11 cm in bows, while trunk orientation, head, arms and both planted
   feet stay unchanged (leg IK residual 0.01 mm).

   | | feet-flat | balanced |
   |---|---|---|
   | COM along the foot, max | 1.08 | 0.60 |
   | ZMP along the foot (0 = heel, 1 = toe) | -0.20 to 1.62 | 0.10 to 0.85 |
   | ZMP frames beyond the toe | 185 | 0 |
   | Required friction, max | 0.32 | 0.18 |
   | Ankle pitch torque, p99 | 13.9 Nm | 9.2 Nm |

   Report: `motions/nailong_laugh_v10_k1_stand_feetflat_balanced.balance_report.json`.
2. Episode start state for K1 training was mjlab's default for dynamic motions:
   pose +-5 cm / +-0.1 rad, velocity +-0.5 m/s, starting anywhere in the clip. That
   start state can only be recovered by stepping, which trains stepping. Now pose
   +-1 cm / +-0.03 rad, velocity +-0.1 m/s.
3. Pushes: linear +-0.3 -> +-0.15 m/s.
4. Rewards: `feet_pos` and `feet_slip` off, `feet_spacing` 0.5 / std 0.05 m (light
   guard), global root std back to 0.15 m. `feet_lin_vel` (1.0 / 0.1) is unchanged.
5. The run `2026-12-09_10-43-10_v10-feetflat-stance-failed` stopped on a full disk
   (ENOSPC), during a write to the full system disk. The training workspace is on /mnt/data.

Defaults: `MOTION_FILE=.../nailong_laugh_v10_k1_stand_feetflat_balanced.npz`,
`RUN_NAME=k1_nailong_laugh_v10_balanced`. The synchronized npz is in
`/home/cx/k1_supermimic_ws/motions/`.
