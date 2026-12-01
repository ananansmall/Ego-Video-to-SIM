# EgoExplorer ep5 冻结 V2 物理对照

这是加入烘箱门和内壁之前的 F303–720 物理对照。后续场景对照和 AGILE 接入状态见 [ep5 运行目录](../README.md)。

运行目录:`/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/replay-next.e5kCas`
日期:2026-11-13。窗口:**F303–720**(418 帧,覆盖接近→夹持→离架→搬运→下放→开爪→撤手→静置;
源片释放后静置观察段 F587-825 的一部分)。**training_data_pass = True**。

## 验收(verdict.json)

| 指标 | 实测 | 门槛 | 判定 |
|---|---|---|---|
| 双指夹持帧 | 179(F421 起) | — | ✓ |
| 带夹离架 | F459 | — | ✓ |
| 搬运中双指夹持 | 73 帧 | — | ✓ |
| 地面接触 | 0 | 0 | ✓ |
| 机器人-家具碰撞 | 0 | 0 | ✓ |
| 台面三帧承重 | [0.314, 0.358, 0.321] N·s | ≥~0.0131 | ✓ |
| 实测开爪 = 授权 | F600 | — | ✓ |
| 开爪后独立支撑 | 3.436 s | ≥0.5 s | ✓ |
| **末 15 帧漂移** | **0.0 mm** | ≤3 mm | ✓ |
| **落点 xy 误差** | **2.62 mm** | ≤35 mm | ✓ |
| 躯干三段峰值 | [19.3, 21.4, 25.1]° | [22, 26, 26] | ✓ |
| **training_data_pass** | **True** | — | ✓ |

关键事件帧:双指承载 F421、离架 F459、出炉完成 ~F499、转正 F499-515、入位悬停 F546-572、
下放触台 ~F590-598、三帧承重 F598-600、实测开爪 F600、撤手 F612-630、静置至 F720。

## 场景与注册

- 米制 Z-up、重力 −Z、地面 Z=0;注册 `camera_mount_local_floor_1.json`(held-out 30.21 mm/4.05°)
- 烘箱架顶 z=1.1152 m(初始支撑 `table.obj`)、黑台面顶 z=0.7748 m(释放支撑 `chair.obj`,
  碰撞盒用 F584/710/745/780 ROI + F708 背景云 z∈[0.73,0.79] 全表面扩展,6509 点)
- 烧瓶:`flask_F509_sam3d_local.glb` × 0.14426009472906062,独立动态刚体,纹理/碰撞同尺度
- 初始瓶姿:架上侧卧、颈朝机器人(F460 轴向连续性择优,证据见 evidence/grasp_solution.json)

## 抓取与释放几何(物体局部系 → R1 右爪)

- **颈部抓取**(跨度 27.6 mm,closed=0.0153):pad 垂直下探至颈轴 (neck_axis_pt),
  手指水平、垂直瓶轴;闭爪窗 F412-426(触觉首触 F412 定窗)
- 提取:竖直提升 0.16 m(F456-472)→ 向机器人侧拉出(F472-499)→ 单爪直搬(人类的
  F509 左手交接在机器人链中由单爪继续,右手腕轨迹仅作 retarget 证据)
- 转正 F499-515(pad 旋转,瓶绕颈部握点摆正)+ 转后松爪微窗(F516-545,压缩量 −0.6mm,
  重力矩 0.055 N·m > 摩擦矩阈值,让瓶垂正;承重摩擦裕度仍 ~2.8×)
- 释放:悬停消摆(F546-572)→ 下放(F572-590)→ 座位逻辑测距下压(seat_frame=592)→
  三帧承重 → 开爪(open_clearance 0.035 m,指体完全脱离瓶锥)→ 撤手 → 静置

## 命令(全部在 /tmp/ep5build,输出到本目录)

```bash
py=/tmp/embodiedgen-local/bin/python     # Lustre 抖动期间用本地环境副本
flow=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
# 1) 场景(本片 VGGT-Omega 地图 37 帧 + 注册 + 支撑面/碰撞盒)
python scene_build.py --map …/ras_raw.npz --calib …/camera_mount_local_floor_1.json \
  --flask-glb …/flask_F509_sam3d_local.glb --background-ply …/ras_focused_background_F708.ply --out $OUT/scene_assets
# 2) 遮挡抓取求解证据
python solve_grasp2.py --mocap …/smplx_episode.npz --anchors visible_object_track_anchors.json \
  --backprop early_wrist_backprop_audit.json --scene-audit $OUT/scene_assets/scene_audit.json \
  --out $OUT/evidence/grasp_solution.json
# 3) 包(paired_targets.npz + geometry.json + 烧瓶资产)
$py build_ep5_package.py --mocap … --grasp $OUT/evidence/grasp_solution.json \
  --anchors visible_object_track_anchors.json --scene-audit … --scene-assets $OUT/scene_assets \
  --flask-glb … --video … --out $OUT
# 4) IK → PhysX → 渲染 → 合成 → 验收
$py $flow/replay_paired_scene.py $OUT/refined $OUT/ik --plan-only
$py $flow/replay_paired_scene.py $OUT/refined $OUT/refined_replay --plan $OUT/ik/ik_plan.npz
$py $flow/replay_paired_scene.py $OUT/refined $OUT/refined_replay --render-trace $OUT/refined_replay/exec_trace.npz
$py $repo/scripts/render_source_and_sim.py --source … --source-start-frame 303 --source-stop-frame 721 \
  --sim $OUT/refined_replay/four_views.mp4 --out $OUT/refined_replay/source_and_sim.mp4 \
  --panels "Front | PhysX" "Side | PhysX" "R1 wrist | PhysX" "Overhead | PhysX"
$py $flow/review_full_scene.py $OUT
```

## 哈希与清单

- 原片 sha256 `36a8f86c1c218939…`;烧瓶 GLB `ec29b75c20d99cf8…`
- final GLB(场景)sha256 见 `refined_replay/verdict.json` 的 `ras_final_glb_sha256`
- package sha256 / trace sha256 见 verdict.json
- 资产清单:scene_audit.json 的 `assets` 段 + `full_scene.files`
- 脚本已归档本目录:scene_build.py / solve_grasp2.py / build_ep5_package.py / probe_reg.py
- 证据:evidence/grasp_solution.json(触觉首触、锚点残差、初姿候选、逐帧观测标签)、
  visible_object_track_anchors.json、early_wrist_backprop_audit.json

## 迭代记录(要点)

1. 底盘:锁定站位不可达 → base_reference_se2 双站位 route(西站抓取/西南释放站,
   探针验证基座可钻入台面下方无碰撞)
2. 抓取:瓶心抓取不可达(执行极限 ~0.30m@1.14m)→ 颈部抓取;水平拖拽被架沿撬出 →
   竖直先提后拉;0.4mm 挤压滑指 → 0.008(夹持力 ~10N)
3. 搬运:右手腕跟随(F509 后人类换左手)致脱手 → 单爪直搬
4. 释放:开爪扫掠推瓶 → open_clearance 0.035(指体脱离瓶锥);转后摩擦锁倾 → 松爪微窗垂正;
   台面碰撞盒窄于释放点 → F708 云扩展;落点标定 landing-shift (0.0012,-0.0616) 残差 1.5mm
5. 家具碰撞:入场混合段穿架板 → 入场高度抬至架板上方(z 1.135);左肘撞架 → 绕行 route
