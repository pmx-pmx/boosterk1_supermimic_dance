# Booster K1 SuperMimic

这是训练工作区 `/home/cx/k1_supermimic_ws` 在 2026-12-09 的源码快照，包含工作区中的 K1 训练适配。

- [Nailong 训练档案](runs/nailong/README.md) 按训练启动归档控制台日志、离线 W&B 指标、评测报告和历史视频。
- [训练录像工具](tools/README.md) 说明如何回放现有权重、训练结束后自动录制，以及如何配置 Isaac Sim 和原生 MuJoCo。
- [SuperMimic](supermimic/) 提供动作跟踪训练代码，依赖同仓库的 [mjlab_research](mjlab_research/)。
- [K1 项目](k1_supermimic/README.md) 收录模型配置、动作重定向、训练及验证脚本。
- [Booster 机器人资产](booster_assets/README.md) 保留模型与网格。`motions/` 和 `data/` 收录动作输入。
- [奶龙动作训练说明](README_nailong_laugh_v8.md) 介绍启动脚本和参数。部分脚本使用训练机路径，在其他机器上运行时需配置相应目录与环境。

子项目的上游提交如下。快照同时包含训练机工作区中的修改。

| 目录 | 上游提交 |
| --- | --- |
| `booster_assets` | `12a97516f574` |
| `mjlab_research` | `379c55e88b1d` |
| `supermimic` | `5fb92297ab4f` |

??????????????????????????????????????????
