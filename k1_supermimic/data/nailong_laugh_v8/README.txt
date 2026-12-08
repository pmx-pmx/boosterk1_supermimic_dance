奶龙大笑 v8 数据

nailong_laugh_v8.bvh            人体骨骼 BVH：LAFAN1 骨架（22 关节），Y 轴向上，单位 cm，30 fps，16 s，480 帧
                                手工关键帧重建；头部为方案 B（前俯低头 15°、后仰仰头 15°，定格平视朝前）
nailong_laugh_v8_k1_stand.npz   K1 训练用参考动作（mjlab 格式，50 fps，18.5 s = 1 s 站立 + 1.5 s 过渡 + 16 s 动作）
nailong_laugh_v8_k1_stand.csv   同上，Booster CSV 格式（root_pos xyz, root_quat xyzw, 22 个关节角 rad）
nailong_laugh_v8.py             关键帧描述，改参数后用 author_keyframe_bvh.py 重新生成 BVH
