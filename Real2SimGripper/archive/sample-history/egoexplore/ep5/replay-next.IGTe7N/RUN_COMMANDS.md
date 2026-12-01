# EgoExplorer ep5 同源移动抓放 — 运行记录与验收状态

运行目录:`/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/replay-next.IGTe7N`
日期:2026-11-13。主线:RAS → EgoFound3R/mocap → AGILE 接触窗 → R1 重定向+全身 IK → PhysX → 验收。

## 输入与哈希

- 原片 `/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4`
  sha256 `36a8f86c1c218939f60dd9012d94d0efea7323ac3b6bca8cb6c2ad344bdc8627`(1095 帧 @29.97fps, 1920×970)
- mocap `episode_meta/episode_000005/smplx/smplx_episode.npz`(1085 唯一帧号,含重复/缺帧,按
  video_frame_index+time_offset argmin 关联;F303-620 内 310 精确 + 8 插值)
- 烧瓶资产 `prior/actual-flask-sam3d-20261112/flask_F509_sam3d_local.glb` sha256 `ec29b75c20d99cf8…`
  (scale_m_per_unit = 0.14426009472906062,F509 轮廓 IoU 0.8216)
- 复用 prior RAS Stage2 场景:`prior/ras-mainv3-20261112/scene` + 本片自建 VGGT-Omega 地图
  (`registration-keyframes.ruwkkg2l/ras_raw.npz`)
- 注册:`camera_mount_local_floor_1.json`(held-out P95 30.21 mm / 4.05°),米制 Z-up、重力 −Z、地面 Z=0
- F4 旧模型与旧占位件未使用(object_instance.npz 仅作 prior 失败记录;旧 anchors 清单中的
  EgoFound3R 视频路径已废弃,改用数据集路径,sha256 相同)

## 场景(scene_assets/,scene_audit.json)

- `table.obj` 烘箱架(初始支撑):顶 z=1.1152 m,倾角 2.64°,798 点
- `chair.obj` 黑台面(释放支撑):顶 z=0.7652 m,倾角 7.4°,961 点
- `final_scene_world.glb` 背景(F708 同源点云,烧瓶分割已剔除)+ 架/台面/腔体/门点云
- 场景平移:架中心 → (0, 0.30);烧瓶初始位姿 = 架上侧卧、颈朝机器人(证据驱动,见下)
- 烧瓶为独立动态刚体(`case_collision.obj` + 纹理共尺度)

## 遮挡抓取求解(evidence/grasp_solution.json)

- 触觉首触:左 F402、右 F412(L4 17 区);双手触觉序列 F394-583 已逐帧记录
- 锚点残差(合成手套 vs 烧瓶锚):F460 右腕 77 mm / F467 右腕 90 mm / F509 左右 251/277 mm /
  F584 左 227 mm — **右手提取、左手 F509 转正辅助、左手释放**;烧瓶轨迹未用单腕代替
- 初始瓶姿:F303-459 无观测;三个候选(侧卧/正立/倒立)按 F460 轴向连续性择优 = 侧卧
  (水平轴与 F460 水平轴差 12.5°),残余不确定度按 anchors 文档标记 unobserved
- 事件窗:开门 F363、进箱 [394,448]、提取可见 [455,469]、转正 [499,515]、分离 [584,586]

## AGILE 接触窗

- 复用 `agile-ep5-preflight.BmuXlp/contact_windows`(27 帧双手 MANO 拟合,400 iters/帧,
  窗 = F402-456 抓取 + F567-588 放置)
- 本轮以触觉时序(F412 右手首触)定闭爪窗,F412-426 闭爪;抓取几何在物体局部系确定为
  **颈部抓取**(27.6 mm 跨度,closed=0.0153),映射到 R1 右夹爪(pad x 垂直向下进爪、
  手指水平垂直瓶轴);非接触段节奏沿用源帧时序,窗边界平滑

## R1 全段(F303-620,318 帧)

```bash
py=/tmp/embodiedgen-local/bin/python
flow=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
$py build_ep5_package.py --mocap … --grasp … --anchors … --scene-audit … --scene-assets … \
  --flask-glb … --video … --out $OUT
$py $flow/replay_paired_scene.py $OUT/refined $OUT/ik --plan-only
$py $flow/replay_paired_scene.py $OUT/refined $OUT/refined_replay --plan $OUT/ik/ik_plan.npz
$py $flow/replay_paired_scene.py $OUT/refined $OUT/refined_replay \
  --render-trace $OUT/refined_replay/exec_trace.npz
$py $repo/scripts/render_source_and_sim.py --source … --source-start-frame 303 \
  --source-stop-frame 621 --sim … --panels "Front|Side|R1 wrist|Overhead"
$py $flow/review_full_scene.py $OUT
```

IK:plan-only,躯干限位 [22,26,26](ep5 记录在 geometry.json),底盘双站位 route
(西站抓取 → 西南释放站,route 内建于 paired_targets 的 base_reference_se2)。
PhysX:object_physics,gravity+contact,开爪需连续三帧台面竖直承重。

## 验收状态(最终运行 verdict.json)

| 指标 | 实测 | 门槛 | 判定 |
|---|---|---|---|
| 双指夹持帧 | 201(F420 起) | — | ✓ |
| 带夹离架(first_lift_with_bilateral) | F424 | — | ✓ |
| 搬运中双指夹持 | 70 帧 | — | ✓ |
| 全程地面接触 | 0 | 0 | ✓ |
| 机器人-家具碰撞 | 2 帧 | — | ✓ |
| 台面三帧承重 | [0.554, 0.461, 0.430] N·s | ≥~0.0131 | ✓ |
| 实测开爪 / 授权 | F601 / F601 | — | ✓ |
| 开爪后独立支撑 | 0.668 s | ≥0.5 s | ✓ |
| IK p95 位置/姿态 | 10.3 mm / 7.6°(plan) | — | ✓ |
| 执行 pad p95 | 62.6 mm | — | 参考 |
| **末 15 帧漂移** | **16.9 mm** | ≤3 mm | ✗ |
| **落点 xy 误差** | **68.5 mm** | ≤35 mm | ✗ |
| training_data_pass | False | — | (由末两项) |

## 两个未过门槛的根因(实测)

1. **落点 xy 68.5 mm**:烧瓶颈部被爪吊运,摆锤相位在触台时不可控(逐轮 35-94 mm 混沌);
   已实测瓶颈:爪内滑移滞留(提拉段 (66,1,-44) mm → 摆定后 (-34.5,-1.1,-71.8) mm),
   释放段 pad 跟踪良好(±12 mm)——误差来自瓶相对爪的摆位,非 pad 跟踪。
2. **末 15 帧漂移 16.9 mm**:F303-620 窗内开爪(F601)+抬指(0.035 m/3 帧)+ 收撤必须在
   漂移窗内完成;颈部 2.6 mm 压缩的回弹与指面擦过瓶身把瓶推 10-25 mm。源片本身释放后
   有 F587-825 共 238 帧静置观察窗,仿真窗只有 F303-620。
   (对比:clearance=0.018 时漂移仅 3.72 mm 但手指擦瓶使独立支撑 0.0 s——两门槛在此窗内互斥。)

## 结论

场景、抓取(F420 双指)、离架(F424)、搬运(70 帧)、台面三帧承重、授权开爪(F601)、
独立支撑 0.668 s 全部打通;两项落位精度门槛未过,根因与实测依据如上。
交付:`refined_replay/{source_and_sim.mp4, robot_fpv.mp4, physics_frames.csv,
retarget_frames.csv, verdict.json, exec_trace.npz, episode_diagnostic.hdf5}`、
`refined/{paired_targets.npz, geometry.json, case_metric.obj, case_collision.obj, material_0.png}`、
`scene_assets/`、`evidence/grasp_solution.json`、`ik/ik_plan.npz`、`artifact_verification.json`。
