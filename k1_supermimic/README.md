# k1_supermimic：用 LAFAN1 BVH 动捕在 Booster K1 上训练 SuperMimic

## 1. 整体框架

```
BVH (LAFAN1, Y-up, cm, 30 fps)
  │  ① 重定向  GMR(mink IK) + bvh_lafan1_to_k1.json，50 Hz，自碰撞约束   → retarget/retarget_bvh_to_k1_gmr.py
  │           正向、反向各解一遍 → 动态规划合并                          → retarget/merge_tracks.py
  │           窗口轨迹修复：碰撞硬约束 + 平滑 + 速度上限，直到 0 穿模      → retarget/repair_collisions.py
  │           （无 GPU/MuJoCo 时可用 numpy 版，目标函数相同）           → retarget/numpy_ik_preview.py
  ▼
K1 qpos 序列（root pos/quat + 22 关节，50 Hz）
  │  ② 转换  落地修正 + 逐帧防穿地抬升 → 差分速度 → 检查           → retarget/convert_to_mjlab_npz.py
  │     穿模检查（凸包初筛 + 真实网格精确判定，自穿模 + 穿地）        → tools/check_penetration.py
  │     仿真碰撞体检查（开启自碰撞时的接触与需排除的连杆对）           → tools/check_sim_collision_geoms.py
  │  一条命令跑完 ①②：bash run_retarget.sh <bvh> <booster_assets/robots/K1> <输出目录> [gmr|numpy]
  ▼
mjlab motion npz（root_pos_w, root_quat_w, root_lin/ang_vel_w, joint_pos/vel, joint_names, fps）
  │  ③ 训练  SuperMimic（mjlab + MuJoCo-Warp）任务 SuperMimic-GenCoord-K1
  ▼
策略（ONNX 导出：proprio 历史 + 10 帧未来参考 → 22 维关节目标）→ ④ 真机部署（同 kp/kd）
```

SuperMimic（arXiv 2610.28480，官方代码 HybridRobotics/supermimic，基于 mjlab）每轮迭代：
1. **采数据**：策略在 MuJoCo-Warp 中跑（4096 env，动作噪声 N(0,0.1²)），写入 replay buffer（1000 步/env）；按 1 s 分箱、基于回报的 RSI 重置。
2. **拟合世界模型**：MLP(2048×3)，输入状态+动作+仿真上下文 ξ（脚摩擦、关节零偏、躯干质心偏移），k=8 步自回归训练。
3. **更新策略**：冻结世界模型，在 H=32 步想象轨迹上做 BPTT 解析梯度 + critic(GAE λ=0.95) 自举。

奖励沿用 BeyondMimic 的跟踪项（body pos/ori/lin vel/ang vel、root pos/ori、动作平滑、关节限位 −2）；终止条件为 root 高度偏差 >0.25 m 或倾角 >0.8。机器人相关的只有 env cfg，世界模型/策略维度都从 env 自动推断。

## 2. 目录

| 路径 | 作用 |
|---|---|
| `retarget/bvh_utils.py`, `analyze_bvh.py` | BVH 解析/FK，动作难度分析（逐秒标出旋转/下蹲/腾空） |
| `retarget/check_ik_offsets.py` | 由数据推导、验证 GMR 旋转偏置与缩放比例，生成 `bvh_lafan1_to_k1.json` |
| `retarget/bvh_lafan1_to_k1.json` | **LAFAN1 → 官方 K1** 的 GMR IK 配置 |
| `retarget/retarget_bvh_to_k1_gmr.py` | 正式重定向（GMR，运行时注册官方 K1 模型） |
| `retarget/numpy_ik_preview.py` | 纯 numpy 版 GMR 等价 IK（验证配置、快速预览） |
| `retarget/merge_tracks.py` | 正向/反向两遍 IK 结果的动态规划合并 |
| `retarget/repair_collisions.py` | 窗口轨迹修复，直到没有任何连杆对穿透（外壳网格 + 碰撞体） |
| `tools/mesh_exact.py`, `tools/check_sim_collision_geoms.py` | 网格级精确穿透判定；仿真碰撞体检查 |
| `run_retarget.sh` | BVH → 无穿模动作 + 检查报告，一条命令 |
| `retarget/convert_to_mjlab_npz.py` | → mjlab npz + Booster 格式 CSV（含防穿地抬升） |
| `tools/check_penetration.py` | 穿模检查：自穿模 + 穿地，按事件列出时间和深度 |
| `tools/render_retarget_mesh.py` / `render_retarget.py` | 对比视频（官方网格 / 骨架） |
| `assets/make_k1_mjlab_xml.py` | 官方 K1_22dof.xml → mjlab 可用 MJCF |
| `mjlab_k1/` | mjlab 的 K1 资产（执行器/碰撞/初始姿态）+ 跟踪任务 `Mjlab-Tracking-Flat-Booster-K1`（PPO/BeyondMimic 基线） |
| `supermimic_k1/` | SuperMimic 任务 `SuperMimic-GenCoord-K1` / `SuperMimic-MaxCoord-K1` |
| `install.sh` | 把以上内容装进工作区（幂等） |
| `motions/dance1_subject2_k1.npz/.csv` | 本 BVH 已转换好的预览动作（numpy IK 生成） |
| `out/*.log` | 本次验证报告 |

## 3. 使用步骤

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone https://github.com/HybridRobotics/supermimic.git
git clone https://github.com/HybridRobotics/mjlab_research.git
git clone https://github.com/BoosterRobotics/booster_assets.git
git clone https://github.com/YanjieZe/GMR.git          # 重定向用（单独的 conda/uv 环境）
# 把 k1_supermimic/ 放到这里
bash k1_supermimic/install.sh .
```

**① 重定向（GMR 环境）**：正向、反向各一遍，再合并
```bash
G="python k1_supermimic/retarget/retarget_bvh_to_k1_gmr.py --bvh dance1_subject2.bvh \
  --k1_xml booster_assets/robots/K1/K1_22dof.xml --ik_config k1_supermimic/retarget/bvh_lafan1_to_k1.json"
$G --out out/fwd.npz --viz                 # --viz 目检
$G --out out/bwd.npz --reverse
python k1_supermimic/retarget/merge_tracks.py --tracks out/fwd.npz out/bwd.npz --out out/dance1_subject2_k1_raw.npz
```
无 MuJoCo 时用 numpy 版（同样的参数，加 `--mesh_dir booster_assets/robots/K1/meshes` 开启自碰撞约束）。

**② 转换**
```bash
python k1_supermimic/retarget/convert_to_mjlab_npz.py --input out/dance1_subject2_k1_raw.npz \
  --robot_xml mjlab_research/src/mjlab/asset_zoo/robots/booster_k1/xmls/k1_22dof_mjlab.xml \
  --output motions/dance1_subject2_k1.npz --csv motions/dance1_subject2_k1.csv
python k1_supermimic/tools/check_penetration.py --motion motions/dance1_subject2_k1.npz \
  --robot_xml <同上 xml> --mesh_dir booster_assets/robots/K1/meshes      # 穿模报告
python k1_supermimic/tools/render_retarget_mesh.py ...                  # 带官方网格的对比视频
```

**③ 训练 / 回放（supermimic 目录）**
```bash
CUDA_VISIBLE_DEVICES=0 uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-K1 \
  --motion_file ../motions/dance1_subject2_k1.npz --runner.run_name k1_dance1
uv run src/supermimic/scripts/play.py SuperMimic-GenCoord-K1 --wandb-path <RUN_PATH> \
  --motion_file ../motions/dance1_subject2_k1.npz
# 对照基线（BeyondMimic/PPO）：mjlab 的 train 脚本 + 任务 Mjlab-Tracking-Flat-Booster-K1
```
多段动作：`--motion_file "a.npz,b.npz"` 或 glob。

### 训练（完整流程见 training/README_training.md）
```bash
bash training/setup_workspace.sh ~/ws
bash training/train_supermimic.sh motions/dance1_subject2_k1_stand.npz k1_dance1 0   # proprio + 10 帧历史，可部署
bash training/collect_onnx.sh && python training/sim2sim_mujoco.py --onnx ... --motion ...
```

## 4. 关键设计决定（均已用本 BVH 验证）

- **用官方 K1 模型**（booster_assets `K1_22dof.xml`）。GMR 自带的 `booster_k1`（K1_serial.xml）是旧版运动学（髋关节 z 偏移 −0.062 vs −0.077，关节名/限位不同），不能用于训练官方模型。
- **关节命名**：MJCF 中肩 pitch 叫 `aaleft_/aaright_shoulder_pitch_joint`，Booster CSV 里没有 `aa` 前缀。npz 用 MJCF 名（mjlab 严格校验），CSV 用 Booster 名。
- **IK 偏置**：由数据推导出的旋转偏置与 GMR 的 T1 配置一致（躯干/膝/脚残差约 5–7°）。缩放比例：腿 0.49、臂 0.50；trunk 目标比缩放后的 Hips 高 0.089 m。
- **手臂只约束朝向**：K1 的肩宽相对臂长约比 0.5 倍人体宽 10 cm，加位置目标会把手臂往内拉。
- **IK 限位收缩到 0.9 软限位**：参考动作本身不会触发 joint-limit 惩罚（转换后：0 帧越界）。
- **关节速度上限（臂 30、腿 20 rad/s）+ 每帧多起点**：手臂水平时 K1 的 2 自由度肩处于万向节锁（shoulder pitch 与 elbow pitch 同轴），逐帧最优解会出现 65–110 rad/s 的分支跳变。
- **自碰撞约束**：K1 髋宽、手臂短，照搬人体动作会出现前臂插进躯干/髋部、双脚和双膝互穿。IK 中对 67 对非相邻连杆加了基于官方网格凸包的穿透惩罚（安全距离 1.5 cm）；GMR 版用 mink 的 `CollisionAvoidanceLimit`。腿部目标按 K1 髋宽外偏 4.4 cm，髋目标下移 6.2 cm。
- **50 Hz 求解 + 正反两遍合并**：在 30 fps 下解完再插值，中间帧会把肢体插进身体，所以直接在 50 Hz 求解；顺序求解有路径依赖，正反各解一遍后用动态规划合并，只在不违反速度上限的地方切换。
- **防穿地**：转换时整体常数平移落地后，对仍有碰撞盒低于地面的帧做平滑抬升。
- **窗口轨迹修复（完全消除穿模）**：逐帧 IK 里碰撞只是软惩罚、没有前瞻，手臂快速扫过身体时会残留穿透。`repair_collisions.py` 把间隙不足的帧扩成窗口，对窗口内所有帧联合优化：碰撞约束（权重递增直到无穿透）+ 速度/加速度平滑 + 关节和根部速度上限 + 根部锚定在原轨迹 + 跟踪人体。局部解不开时（关节顶住限位、手臂被夹在躯干和髋之间）从几种平滑的手臂/腿部姿态偏移重新起步。判定同时用外壳网格和碰撞体的合并凸包，并用网格顶点做密集探测。
- **判定标准**：凸包会把网格凹处也包进去（例如躯干底部与髋 roll 连杆），所以凸包命中后再用真实网格精确判定（射线法判断顶点是否在对方网格内）。小腿和脚在官方 CAD 的默认姿态下就有约 10 mm 嵌套（踝关节结构），不计为穿模。
- **仿真也不穿模**：K1 训练任务默认开启自碰撞，生成的 MJCF 对相隔两个关节的连杆对（关节结构内部，如躯干 / 髋 roll）加了 `<exclude>`。
- **追踪刚体**：trunk（根，必须排第一）、髋 roll、膝、踝 roll、头 pitch、肩 roll、肘 yaw，共 12 个；相邻追踪体之间都是 2 个铰链且覆盖全部 22 关节，因此 MaxCoord 的解析 IK 也能用。
- **执行器**：与 Booster 官方真机部署（booster_deploy，K1 舞蹈任务 `k1_mj2`）完全一致。action_scale = 0.25·τmax/kp，部署端也按这个公式计算。默认关节角 q0 同 deploy：腿全为 0，肩 roll 为 ∓1.3。

| 组 | kp | kd | τmax | scale |
|---|---|---|---|---|
| head | 10 | 2 | 6 | 0.150 |
| arm | 4 | 1 | 14 | 0.875 |
| hip pitch | 80 | 2 | 30 | 0.094 |
| hip roll | 80 | 2 | 35 | 0.109 |
| hip yaw | 80 | 2 | 20 | 0.063 |
| knee | 80 | 2 | 40 | 0.125 |
| ankle | 30 | 2 | 20 | 0.167 |

  鲁棒性（参照 booster_train）：指令延迟 2–8 个物理步（10–40 ms），kp/kd ×U(0.9, 1.1)。PPO 任务默认开启；SuperMimic 任务默认关闭（见 `supermimic_k1/k1_env_cfgs.py`），原因是世界模型观测不到这两项。用 `training/robustness_sweep.sh` 验证。
- **力矩可行性**：`tools/torque_check.py` 对参考动作做逆动力学检查。在 deploy 的力矩上限下，髋三轴约有 4–6% 的帧超限（集中在 10–45 s 的快动作），头部参考速度超过电机上限（12.4 vs 7.85 rad/s）。

## 5. 本 BVH 的情况（dance1_subject2）

131.5 s，30 fps，22 关节 LAFAN1 骨架，开头为 T-pose。几乎全程着地（腾空 0.6%），无翻转（躯干最大倾角 54°）。难点集中在约 10 s：7 段快速转身（偏航角速度最高 7.5 rad/s，t≈25/29/33/34/45/47/76 s）、t≈71–72 s 的深蹲（髋高 0.40 m）。

预览动作（numpy IK）：脚位置误差中位 0.1 cm，躯干朝向 1.0°；手臂方向误差 p95 ≤18°；关节都在 0.9 软限位内。

穿模（自穿模以真实网格精确判定，阈值 0.1 mm；仿真碰撞体用表面密集采样）：

| | 初版 | 加 IK 碰撞约束 | 最终（+ 窗口轨迹修复） |
|---|---|---|---|
| 外壳网格自穿模 | 18.8% 帧（212 次，最深 53 mm） | 0.7%（13 次） | **0** |
| 穿地 | 0.9%（最深 37 mm） | 0 | **0** |
| 仿真碰撞体自接触（排除关节结构对后） | — | 前臂/髋、双脚等 | **0** |

最终动作：最小间隙 +1.1 mm；关节都在 0.9 软限位内；根部最大速度 3.0 m/s（原始 2.8）；关节最大速度手臂 32、腿 23 rad/s（速度上限为软约束，略有超出）；修复改动约 5% 的帧，平均关节改动 0.0003 rad。

不计入穿模的两类（已在报告中单列）：小腿与脚在官方 CAD 默认姿态即嵌套约 10 mm（踝关节结构）；躯干与髋 roll 连杆的凸包相交但真实网格不相交。仿真里这两类都由 `<exclude>` 排除。

## 6. 未在本环境验证、需要你确认的

- 训练与 mjlab 侧代码只做了静态检查（语法、导入名），没有在 MuJoCo/GPU 上跑过。首次运行先 `play` 一个 env 检查。
- **真机必须使用相同的 kp/kd 和力矩上限**（即上表，也就是 booster_deploy `k1_mj2` 的值）。改其中任何一边，另一边都要同步改。
- K1 跟踪任务默认开启自碰撞（`self_collision=True`），关节结构对已在 MJCF 中排除；如需与 supermimic_vibed 一致可关闭。
- 正式数据建议用 GMR 重新生成并 `--viz` 目检；`numpy_ik_preview.py` 的目标函数与 GMR 一致，但 GMR 的 QP 处理限位更严谨。
