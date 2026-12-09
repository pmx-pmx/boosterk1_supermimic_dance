# Nailong 训练入口

远端训练工作区为 `/home/cx/k1_supermimic_ws`。启动文件 `train_nailong_laugh_v8.sh` 沿用原文件名，目前默认训练 v10 feet-flat stance。查看实际命令与环境时使用 `--dry-run` 或 `--check`。

```bash
cd /home/cx/k1_supermimic_ws
bash train_nailong_laugh_v8.sh --dry-run
bash train_nailong_laugh_v8.sh --check
RECORD_VIDEO=1 GPU=0 bash train_nailong_laugh_v8.sh
```

当前服务器默认 `SuperMimic-GenCoord-K1`、`NUM_ENVS=4096`、`MAX_ITERATIONS=20000`、`SAVE_INTERVAL=2000`、`RUN_NAME=k1_nailong_laugh_v10_feetflat_stance`，使用 proprio 观测、10 帧历史和 W&B offline。可通过 `GPU`、`NUM_ENVS`、`MAX_ITERATIONS`、`SAVE_INTERVAL`、`RUN_NAME`、`MOTION_FILE` 覆盖。新增训练将在最后一轮保存权重。`RECORD_VIDEO=1` 同时录制 mjlab 与原生 MuJoCo，可用 `RECORD_GPU` 和 `RECORD_PROFILE` 配置。

| 参考动作 | NPZ |
| --- | --- |
| v8 大笑 | `motions/nailong_laugh_v8_k1_stand.npz` |
| v10 大笑 | `motions/nailong_laugh_v10_k1_stand.npz` |
| v10 双脚平放 | `motions/nailong_laugh_v10_k1_stand_feetflat.npz` |

feet-flat 动作由 `k1_supermimic/retarget/flatten_feet.py` 处理，原始 v10 动作保留。robust 训练包含 2–8 个物理步的指令延迟、0.9–1.1 倍 PD 增益、推力和基座重心扰动。stance 在此基础上使用脚相对根节点位置、两脚间距和滑移奖励，并收紧全局根节点位置奖励的高斯核。

| stance 训练参数 | 配置 |
| --- | --- |
| `feet_pos` | 权重 1.0，标准差 0.05 m |
| `feet_spacing` | 权重 1.0，标准差 0.03 m |
| `feet_slip` | 权重 −2.0 |
| `motion_global_root_pos` | 标准差 0.10 m |

原生 MuJoCo 的严格门槛包含脚位偏移 0.05 m 和双脚间距误差 0.03 m。完整旧版、严格版结果和视频见 [Nailong 训练档案](runs/nailong/README.md)。手动与自动录像配置见 [训练效果录制](tools/README.md)。
