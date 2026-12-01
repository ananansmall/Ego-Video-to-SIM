# 移动抓放主管线与模块快测

```text
一条主管线
  原片 + 源帧时钟
   ├─ 原 RAS mainv3 → 相机、米制 Z-up、final_scene.glb、同源 RGB 背景
   │                 → z=0 地板、实际支撑和障碍碰撞、可运动物体
   └─ EgoFound3R → 同源手部 / 物体观测、接触窗、缺帧标记
                     → MANO 腕点与旋转轴映射到 R1 夹爪参考
                     → AGILE 短窗微调 → 冻结同源 pair
   场景 + pair → 底盘站位和避障 → 连续全身 IK → 腕部平滑与物理控制
               → 双指稳定后抬升 → 闭爪搬运 → 实测承重后开爪 → 放稳

快测 1 复用场景导出和碰撞加载，隔离重力、地板、支撑
快测 2 复用重定向和控制入口，固定支撑、落点及物体碰撞
```

## 快测 1 · 重力、背景和支撑碰撞

改配准时先复用同一批源帧和 VGGT 缓存。用原 RAS 的地板/墙面掩膜和对齐结果，对比源片里的地板、墙、桌面、架板。记录外参方向、对齐旋转与米制比例。同步变换相机、点云和几何时，回投可以完全相同。重力要再用可信的地板/墙面方向或独立的传感器参考验证。验 z=0 时从实际楼面提取连通范围，按证据覆盖有效活动区域。原片 RGB 背景保留颜色、尺度和同一外参，排除手、被操作物体等动态内容。支撑面高度从对应的原片证据及配准产物读出。

改碰撞时直接喂静态网格给 SAPIEN，不启动 R1、VLM 或 AGILE。用开启和抬高碰撞体两次自由落体，检查重力、上向承重、实际落点高度和静止漂移。下列台面高度是已冻结 ep5 台架的配置，只用于重跑该对照。新增样本应传自己的测量值。

```bash
set -euo pipefail
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
ep="$repo/examples/egoexplore/ep5"
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
out=$(mktemp -d "$ep/module-floor.XXXXXX")
stage2="$ep/ras-mainv3-gravity-luna-xhigh.20261116/ras_stage2_complete"
"$py" "$repo/scripts/analysis/probe_scene_floor.py" \
  "$stage2/floor_collision_estimated_m.obj" "$out/floor.json"
"$py" "$repo/scripts/analysis/probe_scene_floor.py" \
  "$ep/replay-oven-agile.high/scene_assets/chair.obj" "$out/countertop.json" \
  --height 0.7747670662403107
```

每个正例在所有选中的面内采样点都须连续获得 20 个物理子步的向上承重。底部误差须小于等于 2 mm，末段漂移须小于等于 1 mm，抬高 120 mm 的反例须被检出。历史输出 `examples/egoexplore/ep5/module-floor.jfWG8k` 的两个网格分别实测到约 −9.81008 和 −9.80990 m/s²，两个落点各连续承重 20 子步。这个探针测的是网格和引擎。通向原片的几何验收还须复查楼面覆盖、支撑面定位、背景配准和落点附近的实际物体碰撞。槽、环或内壁等有结构的支撑，用真实物体碰撞体额外验证。

同目录 `render_source_cloud_probe.py` 用 SAPIEN 原生点云实体和 `point` 相机 shader，把 Stage2 的原片 RGB 点渲染到同一相机和外部视角。普通 GLB 网格加载器会忽略 `POINTS`，默认相机 shader 也可能把被遮点画在模型前。脚本先用遮挡对照确认 RGB 点参与正确的深度测试，然后导出 F508 的真实源图与点云。快测使用未去动态点的缓存，主场景应先剔除人的手和将由独立刚体渲染的物体。

ep5 的隔离场景还提供同一坐标系下的地板、烘箱架板、台面和按原掩膜去掉手套、瓶子观测的 RGB 背景。单次资产失败时，可以从同源 Stage2 缓存复原去重 masks，再继续原 `mainv3` 的 Stage3。`recover_stage2_masks.py` 保留原候选、并查集合并顺序和阈值，用缓存的近邻树重算。实测约 20 秒复原 42 个实例，实例和可见源行与原运行逐项相同。背景只做显示，支撑实际承重由 `drop_test_sapien_floor_results.json` 核对。源场景仍需检查残留动态点和错误合并的资产。

## 快测 2 · MANO 到 R1 和固定支撑抓放

先输入同一源帧、同一只手、可靠的腕点与旋转、拇指和食指、相机和可见性。显式记录刚体变换的方向、单位、手侧、基向量及手的观测来源。R1 指垫参考从 URDF FK 和指垫几何给出。腕部原点和指间中心分别保留。先做同帧回投和留出帧的平移及旋转误差，再比较旋转相邻帧跳变。无可靠同侧观测的区间标出补帧范围和不确定性。

同一校准下冻结物体、起始支撑、落点和非接触段参考。短窗内可比较几何抓姿和 AGILE 微调，开闭由接触事件驱动。搬运期间保持闭合，只调整腕部轨迹；把腕部参考和全身 IK 分开记录，比较规划腕位姿、FK 指垫和物理实测的偏差。仿真由双指实测稳定授权抬升，目标支撑实际承重授权开爪，释放后继续运行并量化漂移。

现有 ep5 台架可快速复跑相同 pair 和 IK 计划，先验收物理和控制指标。它使用已经校过的参考目标来定位控制误差。评估 MANO 跟随时还要通过上面的同帧和留出检查。

```bash
set -euo pipefail
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
ep="$repo/examples/egoexplore/ep5"
fixture="$ep/hoi-module-fixedep.4Uwlnf"
out=$(mktemp -d "$ep/module-hoi.XXXXXX")
py=/tmp/embodiedgen-local/bin/python
codec=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="$codec:$PATH" IMAGEIO_FFMPEG_EXE="$codec/ffmpeg"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$fixture"
"$py" runtime_replay.py "$fixture/package" "$out/legacy" \
  --plan "$fixture/plan/ik_plan.npz" --arm-control legacy
"$py" runtime_replay.py "$fixture/package" "$out/hermite" \
  --plan "$fixture/plan/ik_plan.npz" --arm-control hermite --control-window 499 520
"$py" "$repo/scripts/analysis/audit_pickplace_trace.py" \
  "$out/legacy" "$out/hermite" --out "$out/event_audit.json" --require-pass
```

## HOT3D 和 AGILE 的用途

- HOT3D-Clips 适合快测多视角相机到 MANO 腕点、手侧、旋转和对象位姿。可选有接触的短片，用已知对象网格和留出相机复核。dgx56 的 `clip-002083` 已读验 150 帧、三相机和 MANO 标注。若需要独立重力方向，找有原始 MPS 重力对齐轨迹的完整 Aria 记录，并验证它与测试坐标系间的变换。短片需要另行核查这一来源。长距离移动、场景生成和实际承重仍用原始长片、RAS 和物理验收覆盖。 [HOT3D-Clips 格式](https://github.com/facebookresearch/hot3d/blob/main/hot3d/clips/README.md) · [HOT3D 论文补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Banerjee_HOT3D_Hand_and_Object_Tracking_in_3D_from_Egocentric_Multi-View_CVPR_2025_supplemental.pdf)
- AGILE 用于从原片接触窗提出手物几何微调。已有标注和碰撞台架足以先验腕轴、控制和承重；接入 AGILE 时再用同源短窗做开关对照，比较窗内几何及实际接触，检查窗外参考未变。 [AGILE 官方方法](https://github.com/aim-uofa/AGILE/blob/main/README.md)

两项快测通过后，用一份共享米制坐标系和源帧索引接回整段。新地板或支撑改变了规划/物理输入时，重新解 IK 并重新执行物理回放。整段交付同源回投、左原片右四视图、独立右腕和逐帧接触、滑移、承重、开爪、放稳数据。底盘大范围移动及连续多次接触由主管线验收。
