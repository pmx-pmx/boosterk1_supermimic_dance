# 训练效果录制

在 VS Code 的 SSH 终端连到 `192.168.9.11` 后进入工作区。脚本使用服务器上项目已有的 Python 环境、FFmpeg 和 GPU，浏览器或 Windows 端可直接查看下载好的 MP4。

```bash
cd /home/cx/k1_supermimic_ws
```

## 录制已有模型

Nailong antistep 的原训练环境与原生 MuJoCo 同时录制。`mjlab` 使用 `actor.pt` 和 `world_model.pt`，`mujoco` 使用本次训练导出的 `policy_motion.onnx`。动作 `.npz` 从所选训练的离线 W&B 配置读取。

```bash
python3 tools/record_training_video.py record \
  --profile tools/video_profiles/nailong.json \
  --run-dir supermimic/logs/SuperMimic-GenCoord-K1/2026-12-09_08-47-09 \
  --gpu 0
```

Backflip 使用实际的 Isaac Sim 和当前 K1 的 MuJoCo 部署控制器。默认从该训练目录选编号最大的 `model_*.pt`。两个后端一起运行时，MuJoCo 使用这次 Isaac Sim 回放从同一个检查点导出的 TorchScript 策略，以及同一个动作文件。可用 `--checkpoint /路径/model_21999.pt` 固定版本。

```bash
python3 tools/record_training_video.py record \
  --profile tools/video_profiles/k1_backflip.json \
  --run-dir "$(cat /home/cx/k1_backflip/current_training/run_dir)" \
  --gpu 0
```

加 `--backend isaac`、`--backend mjlab` 或 `--backend mujoco` 可只选一个后端。`--motion` 可覆盖动作，`--wandb` 可指定 `.wandb` 或 [Nailong 档案](../runs/nailong/README.md)中的 `wandb/config.json`。`--seconds 8` 录制 8 秒的 Nailong 或 Isaac Sim，`--steps 400` 可精确指定 Isaac Sim 的模拟步数。Nailong 默认录完整参考动作。Backflip 的原生 MuJoCo 按配置的 `episodes` 录完整评测回合；单独录制该后端时，用 `--policy` 指定部署用 TorchScript 或 ONNX。

## 训练结束后自动录制

Nailong 的原启动器会记录每次训练的日志，成功结束后自动录制两路视频。可用 `RECORD_GPU` 单独选择回放 GPU，用 `RECORD_PROFILE` 指向自己的录制配置。设置 `RECORD_VIDEO=0` 时只保留训练日志和任务状态。

```bash
RECORD_VIDEO=1 GPU=0 bash train_nailong_laugh_v8.sh
```

其他任务可以把原先在前台运行的训练命令放在 `--` 后面。`--profile` 指定训练会保存权重的根目录。训练结束后如果多个训练目录同时更新，脚本会列出它们，可以用 `--run-dir` 指定本次训练的输出目录。

```bash
python3 tools/record_training_video.py after \
  --profile tools/video_profiles/k1_backflip.json --gpu 0 \
  -- bash /path/to/foreground-training.sh
```

`after` 会把控制台输出同时保存到 `recordings/<配置名>/training_jobs/<UTC 时间>/train.log`。训练成功退出且本次更新了所需权重后才会录制。SuperMimic 现在会在最后一轮额外保存一次，只要该轮还未按原间隔保存。训练启动器将 Torch、Triton 和 W&B 产物缓存放到工作区 `cache/training/`。

## 自动同步到 GitHub

Windows 上的 `Nailong Training GitHub Sync` 计划任务每 5 分钟检查一次训练机。发布时使用本机 Git 登录，把已结束训练的日志、离线 W&B 指标、录制报告和视频追加到 `pmx-pmx/boosterk1_supermimic_dance` 的 `main`。训练失败或跳过录像时，照常发布训练状态与已有日志。训练机和 GitHub 可达后，积压结果会在下一次检查补传。每个训练任务只发布一次。

也可以在本地项目目录运行一次同步。

```powershell
python .\tools\sync_nailong_runs.py
```

发布的入口是 [Nailong 训练档案](../runs/nailong/README.md)。同步运行记录在 Windows 任务计划程序的任务历史和 `cache/github_sync.log`。

## 配置与产物

复制并编辑 [Nailong 配置](video_profiles/nailong.json)或 [Backflip 配置](video_profiles/k1_backflip.json)，可以修改任务 ID、模型目录、动作、分辨率及支持的帧率。配置内的相对路径以工作区为基准。Isaac Lab 任务应提供 Gym 注册模块和 RSL-RL agent 配置。切换原生 MuJoCo 策略时，策略、动作、模型和控制器必须配套。SuperMimic 的 `mujoco.options` 可设置延迟、增益、摩擦和验收阈值。

每次录制输出到 `recordings/<配置名>/<训练目录名>/<UTC 时间>/`。`recording.json` 记录权重和参考动作的 SHA-256、后端运行状态、视频帧率和时长。各后端的 `record.log`、MP4、回放指标或评测汇总放在对应子目录。策略摔倒或未通过脚位门槛时，已生成的可播放视频仍会保留。Isaac Sim 的运行配置及转换缓存写到数据盘。

## 已验证的录像

| 检查点 | 训练环境回放 | 原生 MuJoCo |
| --- | --- | --- |
| Nailong antistep 9999 | [mjlab，21.48 秒](../recordings/nailong/2026-12-09_08-47-09/20261209T065845.299568Z/mjlab/mjlab.mp4) | [sim2sim，21.48 秒](../recordings/nailong/2026-12-09_08-47-09/20261209T065845.299568Z/mujoco/mujoco.mp4) |
| Backflip 21999 | [Isaac Sim，10 秒](../recordings/k1-backflip/2026-12-07_14-29-23_20261207T062911Z_softlanding/20261209T065845.297904Z/isaac/isaac.mp4) | [sim2sim，8.38 秒](../recordings/k1-backflip/2026-12-07_14-29-23_20261207T062911Z_softlanding/20261209T065845.297904Z/mujoco/episodes/episode_01_baseline.mp4) |

Nailong 的 mjlab 回放完成了全部参考帧。原生 MuJoCo 回放也走完整段，最大脚位偏移 12.1 cm，超过 5 cm 门槛。 [Nailong 录制报告](../recordings/nailong/2026-12-09_08-47-09/20261209T065845.299568Z/recording.json)

Backflip 的 Isaac Sim 回放保留任务的正常重置逻辑，视频内发生 4 次重置。由同一权重导出的策略通过了原生 MuJoCo 的单次基准评测。 [Backflip 录制报告](../recordings/k1-backflip/2026-12-07_14-29-23_20261207T062911Z_softlanding/20261209T065845.297904Z/recording.json)
