# Nailong 训练档案

当前已归档 **11 次 Nailong 训练**，其中 **10 次完成，1 次失败或中断**。以下时间为训练机时间（UTC+8）。

| 启动时间 | 版本 | 状态 | 配置轮数 | 最新保存轮次 | 原训练环境回放 |
| --- | --- | --- | ---: | ---: | --- |
| 12-06 13:17:02 | [v8](2026-12-06_13-17-02_v8/run.json) | 完成，依据离线 W&B | 10,000 | 8,000 | [18.44 秒](2026-12-06_13-17-02_v8/videos/nailong_laugh_v8_training_env.mp4) |
| 12-07 00:05:30 | [v10](2026-12-07_00-05-30_v10/run.json) | 完成 | 20,000 | 18,000 | [21.48 秒](2026-12-07_00-05-30_v10/videos/nailong_laugh_v10_step18000_full.mp4) |
| 12-09 00:12:45 | [v10 feet-flat robust](2026-12-09_00-12-45_v10-feetflat-robust/run.json) | 完成 | 20,000 | 18,000 | [21.48 秒](2026-12-09_00-12-45_v10-feetflat-robust/videos/nailong_v10_feetflat_18000_full.mp4) |
| 12-09 08:47:09 | [v10 feet-flat antistep](2026-12-09_08-47-09_v10-feetflat-antistep/run.json) | 完成 | 10,000 | 9,999 | [21.48 秒](2026-12-09_08-47-09_v10-feetflat-antistep/videos/nailong_feetflat_antistep_full.mp4) |
| 12-09 10:43:10 | [v10 feet-flat stance 首次](2026-12-09_10-43-10_v10-feetflat-stance-failed/run.json) | 磁盘空间不足 | 10,000 | 0（部分产物） | 无 |
| 12-09 10:53:12 | [v10 feet-flat stance 重试](2026-12-09_10-53-12_v10-feetflat-stance/run.json) | 完成 | 10,000 | 9,999 | [21.48 秒](2026-12-09_10-53-12_v10-feetflat-stance/videos/nailong_feetflat_stance_full.mp4) |

## 结果比较

- **优先对照 antistep 的回放。** 它完成了完整动作，原训练环境中最大俯仰约 60.7°，参考动作约 63.3°。同一回放中双脚最终位移约 13.9 cm 和 3.0 cm。 [回放报告](2026-12-09_08-47-09_v10-feetflat-antistep/reports/replay_analysis.json)
- **stance 仍需看动作幅度。** 它完成了录制且脚底滑动速度下降，最大俯仰约 29.5°。原生 MuJoCo 的严格门槛中，15 个工况有 8 个因脚位偏移失败、7 个因双脚间距失败，均未摔倒。 [回放报告](2026-12-09_10-53-12_v10-feetflat-stance/reports/replay_analysis.json) · [严格工况结果](2026-12-09_10-53-12_v10-feetflat-stance/reports/new_9999_sweep.json)
- **比较通过率时使用同一门槛。** antistep 在旧版原生 MuJoCo 门槛下是 15/15。按 stance 的脚位偏移 5 cm、脚间距误差 3 cm 门槛重测后是 0/15，15 个均因脚位偏移超限。 [旧门槛](2026-12-09_08-47-09_v10-feetflat-antistep/reports/new_9999_sweep.json) · [严格门槛](2026-12-09_10-53-12_v10-feetflat-stance/reports/baseline_antistep_9999_sweep.json)

## 文件位置

- [runs.csv](runs.csv) 可在表格软件里查看。[index.json](index.json) 保留原始路径、视频时长、SHA-256、重复文件和每次训练的摘要。
- 每次启动目录内有 `run.json`、`metrics.csv`、`wandb/config.json`，以及已有的 `train.log`、`reports/` 和 `videos/`。远端另有 `checkpoints` 和原始 `.wandb` 链接。本地带有日志、导出的指标、配置、报告和 MP4。
- 共找到 11 个历史回放 MP4 路径，其中 10 个内容唯一。v10 的 `baseline` 和 `high_solver` 探针视频逐字节相同，索引保留了两者的来源。v8 还有一段 4.52 秒的旧策略回放，其录制条件未找到。 [视频索引](index.json) · [v8 旧回放](2026-12-06_13-17-02_v8/videos/nailong_laugh_v8_policy.mp4)
- Nailong 的原训练环境是 SuperMimic/mjlab（MuJoCo Warp）。[动作重定向预览](reference/motion_retarget_preview.mp4)和[参考动作 FK](reference/feetflat_reference_fk.json)单独存放。`dance1` 属于另一个训练任务。

SuperMimic 每 10 轮输出一条训练指标，训练按固定间隔覆盖 `actor.pt` 等权重。日志中 `1999/2000` 和 `999/1000` 是日志计数。表中的保存轮次是磁盘上可用的检查点；v10、robust、antistep 和 stance 已按历史回放报告核对现存 `actor.pt` 的哈希。v8 的控制台日志未找到，已从 `.wandb` 导出 1,000 条记录。

远端路径为 `/home/cx/k1_supermimic_ws/runs/nailong`。通用录制用法见[录制说明](../../tools/README.md)。

<!-- nailong-training-sync -->
## 后续训练

| 启动时间 | 版本 | 状态 | 保存轮次 | 日志 | 训练环境 | 原生 MuJoCo |
| --- | --- | --- | ---: | --- | --- | --- |
| 12-10 10:13:17 | [v10_sym_balanced_r3_armbounce](20261210T021317.762926Z_v10_sym_balanced_r3_armbounce/run.json) | 完成 | 19999 | [日志](20261210T021317.762926Z_v10_sym_balanced_r3_armbounce/train.log) | [MP4](20261210T021317.762926Z_v10_sym_balanced_r3_armbounce/videos/mjlab/mjlab.mp4) | [MP4](20261210T021317.762926Z_v10_sym_balanced_r3_armbounce/videos/mujoco/mujoco.mp4) |
| 12-10 03:11:12 | [v10_sym_balanced_r2](20261209T191112.371231Z_v10_sym_balanced_r2/run.json) | 完成 | 19999 | [日志](20261209T191112.371231Z_v10_sym_balanced_r2/train.log) | [MP4](20261209T191112.371231Z_v10_sym_balanced_r2/videos/mjlab/mjlab.mp4) | [MP4](20261209T191112.371231Z_v10_sym_balanced_r2/videos/mujoco/mujoco.mp4) |
| 12-10 01:27:50 | [v10_sym_balanced_r1](20261209T172750.090401Z_v10_sym_balanced_r1/run.json) | 完成 | 19999 | [日志](20261209T172750.090401Z_v10_sym_balanced_r1/train.log) | [MP4](20261209T172750.090401Z_v10_sym_balanced_r1/videos/mjlab/mjlab.mp4) | [MP4](20261209T172750.090401Z_v10_sym_balanced_r1/videos/mujoco/mujoco.mp4) |
| 12-09 23:43:59 | [v10_sym_balanced](20261209T154359.778437Z_v10_sym_balanced/run.json) | 完成 | 19999 | [日志](20261209T154359.778437Z_v10_sym_balanced/train.log) | [MP4](20261209T154359.778437Z_v10_sym_balanced/videos/mjlab/mjlab.mp4) | [MP4](20261209T154359.778437Z_v10_sym_balanced/videos/mujoco/mujoco.mp4) |
| 12-09 18:42:41 | [v10_balanced](20261209T104241.046383Z_v10_balanced/run.json) | 完成 | 9999 | [日志](20261209T104241.046383Z_v10_balanced/train.log) | [MP4](20261209T104241.046383Z_v10_balanced/videos/mjlab/mjlab.mp4) | [MP4](20261209T104241.046383Z_v10_balanced/videos/mujoco/mujoco.mp4) |
<!-- /nailong-training-sync -->
