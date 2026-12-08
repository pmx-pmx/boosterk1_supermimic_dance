# Booster K1 SuperMimic

这是训练工作区 `/home/cx/k1_supermimic_ws` 在 2026-12-08 的源码快照，包含工作区中的 K1 训练适配。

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

各子项目的许可证位于对应目录。训练产物中的检查点、ONNX、日志、生成的视频、缓存和虚拟环境保存在训练机。
