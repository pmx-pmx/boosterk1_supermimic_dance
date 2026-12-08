# K1 + SuperMimic 训练流程

参考动作：`motions/dance1_subject2_k1_stand.npz`（50 fps，128.5 s，1 s 站立 + 2 s 过渡 + 舞蹈，已验证无穿模）。

## 0. 环境（一次性）
```bash
bash k1_supermimic/training/setup_workspace.sh ~/ws      # clone supermimic / mjlab_research / booster_assets，安装 K1，uv sync
cd ~/ws/supermimic
uv run python ../k1_supermimic/training/check_k1_env.py --motion ../motions/dance1_subject2_k1_stand.npz
```
冒烟测试会检查：任务已注册、动作文件的关节顺序、obs/action 维度、PD 增益、零动作步进时数值有限。

## 1. 训练 SuperMimic（主线）
```bash
bash k1_supermimic/training/train_supermimic.sh motions/dance1_subject2_k1_stand.npz k1_dance1 0
# 没有 W&B：WANDB_MODE=offline bash ...
# MaxCoord 变体：TASK=SuperMimic-MaxCoord-K1 bash ...
# 显存不够：NUM_ENVS=2048 bash ...
```
与 SuperMimic 默认配置的差别（为了能部署）：
- `--runner.actor-obs proprio`：actor 只用 IMU、关节编码器和上一帧动作；默认的 `rep_state` 用的是特权状态
- `--runner.history-length 10`

其余超参沿用论文：H=32，WM MLP 2048×3，return-based reset。日志在 `supermimic/logs/SuperMimic-GenCoord-K1/<时间戳>/`，每 `save_interval` 步保存一次 ckpt 和 `policy_motion.onnx`。

## 2. PPO 基线（可选，用来对比）
```bash
bash k1_supermimic/training/train_ppo_baseline.sh motions/dance1_subject2_k1_stand.npz
```

## 3. 回放 / 导出 / sim2sim
```bash
bash k1_supermimic/training/play.sh <entity>/supermimic/<run_id>
bash k1_supermimic/training/collect_onnx.sh                      # 最新的 ONNX 复制到 deploy/
cd supermimic && uv run python ../k1_supermimic/training/sim2sim_mujoco.py \
   --onnx ../deploy/k1_policy_motion.onnx --motion ../motions/dance1_subject2_k1_stand.npz --video ../deploy/s2s.mp4
```
鲁棒性扫描：`bash k1_supermimic/training/robustness_sweep.sh ../deploy/k1_policy_motion.onnx ../motions/dance1_subject2_k1_stand.npz`（延迟 0–8 步 × 增益 0.9 / 1.0 / 1.1）。

`sim2sim_mujoco.py` 不依赖 mjlab：它只按 ONNX metadata 重建 obs、goal 和 PD，可以直接当作真机部署端的参考实现。

## 脚部碰撞模型
`assets/make_k1_mjlab_xml.py` 生成的 MJCF 用原始脚掌网格（`Left_Foot.STL` / `Right_Foot.STL`）作为脚部碰撞体（geom 名仍为 `left_foot_collision` / `right_foot_collision`），不再用官方文件里的替代方块。MuJoCo 按凸包计算碰撞，`maxhullvert=256`（64 会丢掉脚跟）。网格的平底部分比原方块短约 2 cm（脚尖上翘），所以支撑区域更接近真机。改完要重新运行 `install.sh` 生成 mjlab 侧的 XML。

## 脚掌贴地后处理（不改原参考动作）
```bash
python -I k1_supermimic/retarget/flatten_feet.py --input motions/nailong_laugh_v10_k1_stand.npz \
  --robot_xml mjlab_research/src/mjlab/asset_zoo/robots/booster_k1/xmls/k1_22dof_mjlab.xml \
  --output motions/nailong_laugh_v10_k1_stand_feetflat.npz --csv motions/nailong_laugh_v10_k1_stand_feetflat.csv
```
每个支撑阶段：脚掌 pitch/roll = 0、碰撞网格最低点 z = 0、脚的位置和朝向保持不变（不滑移、不原地转脚）。躯干姿态、头和手臂不动，只重解腿部 6 个关节；腿伸直也够不到地面时，只把躯干高度下调所缺的量（平滑处理，写入报告）。结果和报告写到新文件 `*_feetflat.npz` / `*.flatten_report.json`，原文件不变。

## 部署契约（policy_motion.onnx）
| 项 | 内容 |
|---|---|
| 输入 `obs` | history（term-major，旧→新，10 帧）：projected_gravity 3、gyro 3、q−q0 22、qd 22、last_action 22；之后接 goal |
| goal | 10 帧，步长 5（0.1 s）。每帧 [q_ref 22, qd_ref 22]，再接每帧 rot6d(R_trunk^T·R_ref) |
| 输入 `time_step` | 参考帧序号，只用来查表输出参考状态 |
| 控制 | q_des = q0 + action_scale·a；PD 的 kp/kd 用 metadata 里的值；50 Hz |
| 关节顺序 | metadata `joint_names` |

## 上真机前必须确认
1. **kp/kd 和力矩上限**：训练用的是 booster_deploy `k1_mj2` 的值（头 10/2，臂 4/1，髋膝 80/2，踝 30/2；上限 6/14/30,35,20,40/20,20）。真机部署配置必须与 ONNX metadata 一致。
2. **q0**：腿全为 0，肩 roll 为 ∓1.3，与 booster_deploy 的 `default_joint_pos` 相同。
3. **鲁棒性（部署门槛）**：训练完先跑 `bash training/robustness_sweep.sh <onnx> <motion>`。延迟 0–8 步（0–40 ms）× 增益 ×0.9 / 1.0 / 1.1 共 15 组必须全部不摔倒（脚本退出码 0 = PASS）才能上真机。`supermimic_k1/k1_env_cfgs.py` 默认已打开 `SM_ACTUATOR_DELAY=(2,8)`、`SM_PD_GAIN_DR=True`、`SM_PUSH_ROBOT=True`，base_com x 范围 ±4 cm。不要为了通过扫描单方面改 kp/kd：训练和真机必须一致。
4. **IMU**：gyro 要在 trunk 系下；projected_gravity 由 trunk 姿态求得。
5. 起始姿态：先站到参考第 0 帧（默认站姿）再启动策略。前 3 s 是站立加过渡，用来缓冲。
