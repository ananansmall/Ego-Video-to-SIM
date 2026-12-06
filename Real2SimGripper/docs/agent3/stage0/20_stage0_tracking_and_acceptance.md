# RAS → R1 移动抓放 · Stage 0、轨迹误差与验收

新运行的四视图、黑红轨迹、验收门槛和执行交接见 [R1 重定向视频交付与验收](../stage2/21_retarget_render_acceptance.md)。

更新于 2026-11-16。本文按原片去重，覆盖当前在推进的 456、7、Chairbottle、EgoExplorer ep5、ep4 和 file-015。历史 mocap、ee17 和其他夹具结果见项目测试清点。一个样本有多种运行时，在同一行记录各自适用范围。

## 主管线

```text
同一原片、source_frame 与源时间
 ├─ ReplicateAnyScene mainv3 → RAS 相机、米制 Z-up、GLB / 原片 RGB 背景
 │                            → z=0 地板、障碍与实际承重碰撞、SAM3D 活动物体
 └─ EgoFound3R → 同帧手/物观测、MANO 腕和指节、接触候选、观测及补帧标记
                 → 用相机和同帧深度注册 → 原 R1 重定向
 Stage 0  冻结并逐帧重放原重定向、底盘参考和独立物体观测轨迹
 Stage 1  按源证据确认对象/支撑/接触窗，规划站位、进出爪、持物避碰
 Stage 2  接触窗内 AGILE/夹爪几何微调 → 按源帧与对象 ID 写进同一个 pair
 Stage 3  持物全身 IK → 关节限位与连续速度控制 → SAPIEN 250 Hz 物理
          → 双指稳定后抬升 → 闭爪搬运 → 支撑承重后开爪 → 放稳/下一次接触
```

Stage 0–3 指移动操作流程。RAS 自己的建图阶段仍沿用原命名。

- Stage 0 重放使用真实 R1 网格、同源 SAM3D 物体和 RAS 场景，在画面上标出原观测、补帧与不可用区间。人手腕、指间中心和 R1 指垫在对应的坐标系下映射后再比较。相机回投用于查对应关系，地板法向、米制锚及真实支撑用独立证据核实。原片相机移动是底盘路线的参考，R1 路线受底盘及所持物的扫掠净空约束。
- Stage 2 的修改范围包括有源证据的短接触窗和窗边过渡。搬运期间用固定的物体系抓姿，Stage 3 可以为了避障、IK 和限速调整执行路径。保留 Stage 0 和 Stage 2 的原始版本，在报告中计量这些执行改动。短窗跟踪质量不足时可保留预览并记录那一窗的缺失证据。
- AGILE 提供人手与物体的局部几何候选。R1 接入前还要核对相向指垫、开口、进爪方向与净空。搬运阶段由夹持约束和物理接触持续持物。原片释放候选和实际目标承重分别是放置意图与开爪门限。连续多窗按每段证据处理。

## 代码入口的现状

| 入口 | 实际职责与限制 |
| --- | --- |
| [run_video_to_r1.sh](../../../examples/egoexplore/video_to_r1/run_video_to_r1.sh#L34) | 统一入口。EF3R → RAS → 注册之后，按 `SAMPLE_CONFIG`（默认 `$out/sample_config.json`）由公共 `scripts/stage0_trace.py` 冻结原重定向/站位/物体观测轨迹并写 `stage0/manifest.json`，`scripts/stage0_render.py` 渲染左原片右四视图与独立右腕（含指垫/物体轨迹与观测/补帧/不可用标注）；随后沿用 AGILE 合并器出同一份 pair，交 `R1_RUNNER`（可加 `R1_RUNNER_ARGS=--render`）跑物理，最后 `scripts/compat/unified_trajectory_report.py` 出 `report/trajectory_errors.csv` 与 `metrics.json`。仍等待外部 `retarget/paired_targets.npz` 与 `agile_windows.json`（样本专属重定向优化），这是设计内的外部证据。 |
| [run_pipeline.sh](../../../examples/456483158-mobile-grasp/scene_agile/run_pipeline.sh#L125) · [run_full_scene.sh](../../../examples/456483158-mobile-grasp/scene_agile/run_full_scene.sh#L9) | 456 的可复现路径，绑定历史包及样本特定帧窗。`replay_paired_scene.py` 已能用同个包做 IK、物理与渲染。 |
| [prepare_pickplace7.py](../../../examples/pickplace7-mobile-grasp/prepare_pickplace7.py#L314) · [run_chairbottle.sh](../../../examples/chairbottle/run_chairbottle.sh#L10) | 7 用手写进近/搬运/放置作为物理回归。Chairbottle 包装器有固定的原片、AGILE 资产与源帧上界。两者可作为输入样例与兼容性回归。 |
| [stage0_render.py](../../../examples/egoexplore/ep16/stage0-replay/stage0_render.py#L123) | file-015 已有读取 trace、场景点、资产与原片的全 R1 运动学渲染。抽出共用入口时把样本资源和物体名称参数化，复用现有求解与视图。 |
| [merge_agile_contact_windows.py](../../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py#L67) · [replay_multicontact.py](../../../examples/r1_multicontact/replay_multicontact.py#L81) | 合并器已经检查源帧、物体 ID、窗边权重和 AGILE 原生文件哈希。连续物理原型支持同一物体跨多个支撑，仍需真实长片通过才能验收多次接触。 |

## 当前逐片统计

轨迹数字为全区间指垫 **P95 位置 mm / 姿态 °**。IK 残差取已保存计划。物理对命令使用 `actual_pad` 对 `target_pad`。物理对仓库旧重定向使用 `actual_pad` 对同包 `T_world_pad_retarget`，由逐源帧矩阵重算。旧字段记录各版本的上游参考，来源及配准质量随样本变化。数字表示两条已保存轨迹的差异，作为真实视频偏差使用前须单独验收统一 Stage 0。源帧对齐后还有执行相位滞后的情况，下一版报告同时记同源误差和命令轴误差。

| 原片与区间 | IK / 物理跟踪 | 对上游旧重定向或 Stage 0 | 抓放和剩余问题 |
| --- | --- | --- | --- |
| **456** F0–299 | IK **65.70 / 28.39**。物理对命令 **74.10 / 31.79**，对同源帧的优化 pair **130.79 / 36.92**。 | 统一 Stage 0 已建立（300 帧，`runs/stage0-consolidation-v1`）：Stage 0 即同包 `T_world_pad_retarget` 冻结，实测对该参考 **304.76 / 106.02**，优化 pair 对它 **289.41 / 107.29**，参考身份与旧数字一致。偏差定位（P95 位置）：求解器 FK 对原重定向 **8.17 mm**（中位 0.47）→ pair 轨迹改写 **289.41** → IK **65.70** → 物理跟随 **74.10**。已保存轨迹之间最大的差值出在旧 pair 的目标改写。源片配准精度仍待独立检验。 | 复跑通过，F80–241 持物时底盘 1.053 m，盒子净移 0.961 m，滑移 4.90 mm，F242–244 椅面承重后 F245 开爪，独立支撑 1.836 s。上游手物坐标仍需按 Stage 0 原片画面对照复核；底盘计划路线对相机参考偏差 0.87 m（人走路径差异单列，物理对计划 ≤10 mm）。 |
| **7** F0–112 | IK **0.35 / 0.32**，物理对命令 **51.23 / 1.46**。 | 实测对保存的旧重定向 **387.27 / 150.29**，计划对同一参考 **395.50 / 150.09**。准备脚本使用手写搬运曲线。 | 固定场景回归通过，蓝盘 F93–95 承重，F96 开爪，独立支撑 0.532 s。去支撑对照保持闭爪。续跑 1 秒的末 15 帧漂移 **11.28 mm**，仍判失败并作为已知回归记录。 |
| **Chairbottle** F0–591 | 原路线 **34.95 / 9.92** IK、**160.83 / 11.04** 物理对命令。路线 B **17.41 / 10.81** IK、**704.09 / 11.50** 物理对命令。2026-11-17 退出短测四变体：A 160.8、B-拼接 725.6、C 西绕 650.3 mm（IK 均 ≤35.4）。 | 本次整段包缺可信的同帧 Stage 0 参考，先补重放。 | 整段失败，首次均 F89。2026-11-17 退出路线对比（固定抓姿/初始高度/控制器，只换路线，见 [runs/RUN_REPORT.md](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/runs/RUN_REPORT.md)）：A F89 转向电机碰木椅（跟踪挤压，参考线距椅西北角 160 mm）；B-拼接 F93 底盘碰桌（证明失败在路线非抬升）；C 真包络西绕规划可行（IK 35.3 mm）但 F128 撞椅且整机倾覆（躯干 55.7°>45°，431 帧着地）。东侧桌-椅间带仅 0.30 m < 0.74 m 底盘宽，无东向通路；持物退出在冻结前提下四条路线均不通，全段维持冻结，解锁需重选木椅站/拉长时间表/复核桌南缘网格证据之一。新增 `scripts/analysis/clearance_audit.py` 逐帧全身+持物净空审计（F89 真值校验通过）。 |
| **EgoExplorer ep5** F303–720 | 固定台架 IK **0.16 / 0.19**，物理对命令 **51.95 / 3.61**；2026-11-17 stage2 合跑 IK 0.235、物理对命令 40.02 mm。 | 台架实测对包内旧参考 **1091.13 / 177.02**。先查旧参考的坐标、相机和工具轴，取同源 Stage 0 后才评整片跟随（同源 Stage 0 仍未建）。 | 台架 F601–603 承重、F604 开爪，3.9 s 独立支撑（原样保留）。**2026-11-17 stage2 最终场景合跑通过**（[RUN_REPORT](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/runs/stage2-merge-f303-720/RUN_REPORT.md)）：最终 GLB + 重烘烘箱门/腔碰撞接入，重力找平配准（桥接 3.00° 竖直偏差校正、ψ=−81.4°、支撑间隔差 10.85 mm 分摊 ±5.4 mm、位姿底行约定逐键处理）；F420 双指、F458 带载抬升、**F600 承重授权并实测开爪**（前三帧台面冲量 1.79/1.87/1.53 N·s）、释放后独立支撑 4.036 s、放置 xy 4.79 mm、碰家具/着地 0 帧；烧瓶过门平面 F439–537 无卡滞。可播放: [左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/runs/stage2-merge-f303-720/physics/source_and_sim.mp4)、[右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/runs/stage2-merge-f303-720/physics/robot_fpv.mp4)。独立审计通过。F458–590 相对抬升帧最大滑移 1.67 mm，F420 首次双指接触参考的净空报告含约 11 mm 起夹偏移。此 GLB 是 RAS Stage2 派生场景，原 mainv3 Stage3 尚无原生最终输出。 |
| **file-015（EgoExplorer ep16）** F1980–4428 | 运动学 Stage 0 指垫 FK 对原重定向 **4.66 / 19.34**。409 帧、5 fps，367 帧有右手原观测；统一入口重跑（`runs/stage0-consolidation-v1`）与旧渲染数字一致，稀疏源帧映射保留，观测/补帧已标（手 367/42，物体锚 62/补 347）。 | 已有独立 Stage 0 MP4。瓶姿使用 28 个源深度锚及固定旋转，遮挡区有补值。全段物理对源 Stage 0 误差待测。 | 已有台架/几何预检。青色架承重核实维持 2026-11-16 结论（[file015-rack-calibration-v2/RESULTS.md](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/file015-rack-calibration-v2/RESULTS.md)）：单目深度只支持相对结构，F4284/F4296 与预测台面差 48–55 mm 非接触测量，跨视角 held-out P95 226.9 px、长基线对最高 ~559 px，时序 PnP 否决旧青色外角点（F4341 偏差 88.6/61.3 px）——架槽承重证据不足，不得开爪；F4269–4428 结尾仍持物，完整释放窗需另找原片。缺口照此记录，不重置场景缓存。 |
| **EgoExplorer ep4** | 缺齐可审计的物理和 Stage 0 记录。 | 待补同时钟的原相机重放及物体轨迹。 | **2026-11-18 场景重建完成**:`ep4/ras-ep4-run/run_ep4_cached_ras.sh` 按 docs/15 §6 已跑通配方(sam3d 环境 + `full-scene-dev.tYpPDq/ras_extra` 演进代码 + `RAS_FROZEN_MAP`=本片 ras_map + sam3d_shared 权重符号链接 + helper 校验放宽 table-only)一次性重建场景:ras-output/final_scene.glb(72bdca4c…,节点 table_0 + small black case_0 + 地面网格,manifest 同目录)。离线化补丁:torch.hub dino 加载加 skip_validation(本机无网络);ffmpeg/imageio 路径沿用已验证条目。仍缺:EF3R/ACE 双手观测接入与 R1 物理回放(BLOCKED,见 REPORT.md)。 |

数据出处：[456 复跑记录](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/RUN_REPORT.json) · [7 回归](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/pickplace7-mobile-grasp/regression-7.O6rrIV/refined_replay/verdict.json) · [7 续跑](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/pickplace7-mobile-grasp/settle-1s.boSXv8/refined_replay/verdict.json) · [Chairbottle F89](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116/physics/robot_contact_audit.json) · [ep5 250 Hz](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-release-upright-250hz.mbg1djn_/release_250hz_audit.json) · [file-015 Stage 0](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/stage0-replay/render_v2/stage0_render_metrics.json) · [file-015 青色架](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/file015-rack-calibration-v2/RESULTS.md) · [ep4 日志](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/ras-ep4.1BaO9z/mainv3.log) · [456 统一 Stage 0 报告](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/report/metrics.json) · [file-015 统一 Stage 0 报告](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/runs/stage0-consolidation-v1/report/metrics.json)

已有可播放的 Stage 0 是 [file-015 左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/stage0-replay/render_v2/stage0_replay.mp4)、[独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/stage0-replay/render_v2/stage0_wrist.mp4)，以及统一入口新版：[456 左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/render/stage0_replay.mp4)（[右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/render/stage0_wrist.mp4)）与 [file-015 新版](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/runs/stage0-consolidation-v1/stage0/render/stage0_replay.mp4)——两版都画出原重定向指垫轨迹与独立物体轨迹，时间条上以绿/橙/红标原观测、补帧与不可用段。[456 的旧原重定向回放](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/reference_replay/source_and_sim.mp4) 运行的是早期 R1 回放，仅作对照。

## 固定输出和验收

每个原片只有一个样本配置，记录原片、有效区间、场景/物体、手侧、已审查的接触证据和推理环境。帧号作为观测证据写进数据，公共代码按输入消费。新运行用 `examples/<sample>/runs/<run-id>/` 存放数据、日志和产物。算法和复现入口收敛到仓库持久路径并纳入版本控制，复用有效缓存前比对原片、模型、参数、相机、场景和相关代码身份。

| 固定产物 | 核对内容 |
| --- | --- |
| `manifest.json`、`stage0_trace.npz` | 源片哈希、代码版本、帧映射、场景与物体资产、重力及尺度变换、观测/补帧标记。 |
| `stage0_replay.mp4`、`stage0_wrist.mp4` | 左原片右四视图和独立右腕。标注源帧、物体和视图标签。Stage 0 保存源轨迹，Stage 3 可用慢速执行。 |
| `trajectory_errors.csv`、`metrics.json` | 源帧、命令帧、仿真时间、有效性、接触窗、Stage 0、优化 pair、IK FK、物理实测。记录指垫平移与 SO(3) 旋转、物体位姿和底盘 XY/朝向。底盘世界轨迹偏差按对计划计算，跟人走过的路径差异单列。物体不可见的时刻标为未测。按全段及进近/搬运/放置等实际分段报中位、P95、max 和有效样本数。 |
| `source_and_sim.mp4`、`robot_fpv.mp4`、`verdict.json` | Stage 3 原片四视图与右腕。同帧看抬升、滑移、净空、关节限位、目标承重、实际开爪、放稳，存在重抓时继续核验下一窗。 |

验收分别记录来源/配准、轨迹跟随、物理任务判定。先把几十到几百毫米的偏差、失夹和整机碰撞定位到对应模块。已稳定的亚毫米落座作为回归值保留，用它检查退化即可。7 的末段 3 mm 门槛和无支撑门槛沿用已有回归定义。长片另外审查不同工位与每次接触。

## 给执行 agent 的起步命令

在 dgx56 运行。先验证公共入口候选和已通过的原长回归。审计输出进稳定的 `runs/`，也可替换为该次计划的运行 ID。

```bash
set -euo pipefail
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
codec=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="$codec:$PATH" IMAGEIO_FFMPEG_EXE="$codec/ffmpeg"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=examples/456483158-mobile-grasp/runs/stage0-consolidation-v1
mkdir -p "$run"
bash -n examples/egoexplore/video_to_r1/run_video_to_r1.sh
"$py" test/stage1/stage2_contact_smoke.py
"$py" scripts/analysis/audit_pickplace_trace.py \
  examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/physics \
  examples/pickplace7-mobile-grasp/regression-7.O6rrIV/refined_replay \
  --out "$run/frozen_regressions.json" --require-pass
for clip in stage0_replay stage0_wrist; do
  ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames,avg_frame_rate \
    "examples/egoexplore/ep16/stage0-replay/render_v2/$clip.mp4"
done
```

统一 Stage 0 与统一报告（2026-11-17 已实际执行；样本配置只给输入、原片证据与运行产物，帧号/物体/支撑/站位/抓姿由样本数据驱动）：

```bash
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 456：300 帧 F0–299，Stage 0 = 冻结的原重定向（T_world_pad_retarget），底盘参考来自原片相机路径
run=examples/456483158-mobile-grasp/runs/stage0-consolidation-v1
"$py" scripts/stage0_trace.py --config examples/456483158-mobile-grasp/configs/stage0-consolidation-v1.json --out "$run/stage0"
"$py" scripts/stage0_render.py --trace "$run/stage0/stage0_trace.npz" --video examples/456483158.mp4 \
  --config examples/456483158-mobile-grasp/configs/stage0-consolidation-v1.json --out "$run/stage0/render"
"$py" scripts/compat/unified_trajectory_report.py --stage0-trace "$run/stage0/stage0_trace.npz" \
  --stage0-csv "$run/stage0/render/stage0_frame_errors.csv" \
  --pair examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/paired_targets.npz \
  --ik examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_ik/ik_plan.npz \
  --physics examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/physics --out "$run/report"
# file-015：同一入口，保留稀疏源帧映射（409 帧 @5fps）
run15=examples/egoexplore/ep16/runs/stage0-consolidation-v1
"$py" scripts/stage0_trace.py --config examples/egoexplore/ep16/configs/stage0-consolidation-v1.json --out "$run15/stage0"
"$py" scripts/stage0_render.py --trace "$run15/stage0/stage0_trace.npz" \
  --video /cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4 \
  --config examples/egoexplore/ep16/configs/stage0-consolidation-v1.json --out "$run15/stage0/render"
"$py" scripts/compat/unified_trajectory_report.py --stage0-trace "$run15/stage0/stage0_trace.npz" \
  --stage0-csv "$run15/stage0/render/stage0_frame_errors.csv" --out "$run15/report"
```

入口侧（`run_video_to_r1.sh`）在注册后按 `SAMPLE_CONFIG` 自动调用同样的两个脚本，物理后调用同一报告；`R1_RUNNER_ARGS` 默认空，渲染需 `--render`。

1. 优先用文件已冻结的 456 和 file-015 接通同一个 Stage 0 与报告入口。保留 file-015 的稀疏源帧映射，给 456 生成 300 帧的统一 Stage 0。再接 7、Chairbottle、ep5。样本配置提供模型输出/资产路径。补齐命令轴映射、工具轴和深度锚验证，滚动更新上表和逐帧报告。在共享入口里按源帧接 AGILE 与物理，使用现有合并器和控制器。每个修改说明走了哪些公共函数，列贴有权限的可播放 MP4、当前 Git 提交与复现命令。
2. Chairbottle 用已有场景和两条整段失败的相同起点做持物绕桌短测。沿用同一抓姿、初始高度和控制器，只换进出站路线，扫掠全身和所持物，复核首次碰撞与最小净空。短段过再验证桌面→木椅→白椅，检查原片 F222–228 附近可证实的重抓和每次承重开爪。
3. ep5 从已有 RAS 缓存续出最终场景，把地板、架板、台面和烘箱门/腔体碰撞一起接入。先用真实烧瓶碰撞验证承重点和进出净空，再接已验证的台架控制。比较 F303–720 的实测运动与 Stage 0，记录接触窗证据，保留原来放稳的台架回归。
4. file-015 优先用原片多视角复核架槽的实际承重。若仍缺可靠深度，交付 Stage 0 和已证实的搬运/重抓段，标记原场景释放待验证。ep4 通过固定 ffmpeg 路径从缓存接回 RAS，复核物体连续跟踪，接同一入口。从有至少两段可信源接触的原片做连续回归，既测重新闭爪，也测带载移动和实测承重后开爪。

## 2026-11-17 · 当前续跑与验收

- 456 和 file-015 已用同一套 Stage 0 及报告代码交付。456 的原片段为 300 帧，file-015 保留 409 个稀疏源帧。报告器的 Stage 0 分段位置统计已逐段核对，并增加物理 CSV 的命令源帧与实际仿真时间。所有全段误差与原报告一致。
- 当前 dgx56 工作树存在注册与 AGILE 合并脚本。它们仍为 Git 未跟踪文件，需纳入版本控制后在干净检出中验证公共入口。端到端执行还需要同源的重定向和有原生证据的接触窗输入。
- 456 的存档 Stage 0 与当前 pair 在 F75 的指垫相差 320.20 mm。根据当前包的接触优化元数据，盒子轨迹被保持在桌面直到 F78，而前序 AGILE 对齐包在 F75 已给出较高的盒姿。F75 的 Stage 0 FK 残差为 0.30 mm。现有 456 Stage 0 的物体位姿列读取的是改写后 pair，不能用于独立验证视频中物体的原轨迹。下一轮先按原片复核抓取到抬升边界，用前序同源独立物体轨迹替换该列并正确标出无观测尾段，再做局部目标改写对照。 [改写来源审计](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/stage0-deviation-audit-20261117/pair_provenance.json)
- ep5 合场景物理的载物与释放通过独立 trace 验收。RAS 原生 Stage3 资产和同源 Stage 0 仍待补齐；当前视频使用 Stage2 派生 GLB 及实测碰撞。

- Chairbottle 对西绕路线 C 做了独立速度对照。只把保存目标的执行节奏从 30 Hz 降到 20 Hz，源帧 F0–591、所有姿态目标与碰撞资产一致，物理步长保持 4 ms。两次首碰均在 F128，为轮组与木椅；躯干中段峰值从 55.7° 到 63.3°（上限 45°），木椅和白椅均没有释放授权。下一轮应复核木椅接近站位与实际持物扫掠净空。 [20 Hz 物理判定](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/runs/luna-c-slow20-20261117/physics/verdict.json)

- ep4 原建图日志走到 RAS Stage3 并在 nvdiffrast 编译失败。独立预检已用现有 CUDA 12.6 工具、Linux 目标头文件与库编译并加载 GPU 光栅化插件。09:55（上海时间）从同一 file-003.mp4、同一采样配置在 GPU 4 发起新输出运行，保持旧缓存独立。已验证 PID 3651062 启动，场景仍待生成。 [新运行日志](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954/mainv3.log)

## 2026-11-17 · 456 原片接触窗与 250 Hz 物理对照

### Stage 0：原始盒轨迹和观测标记

- 新基线按同一源帧把 `paired_refined` 的盒体轨迹接回 Stage 0。F0–285 有前序姿态数据，其中 **20** 个源锚点、**266** 个插值帧。F286–299 **14 帧无观测**，渲染隐藏盒体，物体误差不统计这些帧。核对两份包使用同一世界变换和同一盒网格、原指垫/开口全段逐项相等。
- 原片 F64–66 仍能看到窄缝，**F68–69** 可能首次触碰，**F70** 首次明确看到夹持。F74–78 盒底和接触面受遮挡，可能有轻微抬升。到 **F82** 已明确看到手和盒子一起移动，F90 的阴影与盒体分离。F75 前序 3D 高位锚点不能确定真实离台帧。
- [原片证据与命令](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-evidence-20261117/README.md) · [Stage 0 四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/stage0/render/stage0_replay.mp4) · [Stage 0 独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/stage0/render/stage0_wrist.mp4)

### Stage 1–3：同窗修改、重新求解、连续物理

A 保留旧接触窗目标，B 按原片在 F70 完成闭合目标。两版均仅允许改 F64–90，F64、F90 两端以及整个窗外的指垫目标和开口指令逐帧等于原重定向。共用同一自由动力盒体、标定场景、物体参考和控制器。分别从 F0 重新解 IK、以 250 Hz 推进到 F299。Stage 0 的独立盒轨迹仅用于原片比较，未用于驱动物理盒体。

| 验收项 | A 旧逻辑局部版 | B 原片证据局部版 | 历史完整回归 |
| --- | --- | --- | --- |
| F64–90 实测对命令 P95 | 184.64 mm / 49.56° | 149.10 mm / 26.38° | 独立回归 |
| F64–90 实测对 Stage 0 指垫 P95 | 299.24 mm / 90.18° | 298.94 mm / 90.27° | 独立回归 |
| 首次双指 / 抬升 | 无 / 无 | F72 / F74 | F69 / F80 |
| 实际搬运 | 无 | 双指 F72–134 持物，盒体净平移 0.738 m。F135 失夹、F148 起盒体触地 | F80–241 持物，盒体净平移 0.961 m，最大滑移 4.90 mm |
| 承重、授权及实测开爪 | 无目标面承重/授权 | 无目标面承重/授权 | F242–244 椅面承重，F245 授权并实测开爪，独立支撑 1.836 s |
| 物理验收 | 失败 | 失败 | 通过，使用较大范围的历史抓放修正 |

B 改善了实际指垫对命令的跟踪并建立夹持。恢复窗外原腕轨迹后，持物段中断，释放门按预期保持未授权。F90–91 旧通过版和此轮恢复后的原重定向仍差约 293–296 mm。本轮也撤回了历史通过版在后续搬运和放置段上的修正，现有 A/B 只能定位整段原重定向与局部抓姿的衔接问题。下一轮优先核对窗后腕/盒坐标和持物约束的连续性。本次 A、B 包和运行结果保留供回归。

- [两版精确窗外断言](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidate_packages.json) · [A 左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/A_old_local/refined_replay/source_and_sim.mp4) · [A 独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/A_old_local/refined_replay/robot_fpv.mp4) · [A 逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/A_old_local/report/trajectory_errors.csv)
- [B 左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/B_source_local/refined_replay/source_and_sim.mp4) · [B 独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/B_source_local/refined_replay/robot_fpv.mp4) · [B 逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/B_source_local/report/trajectory_errors.csv)

共享 Stage 0 输入配置为 [stage0-independent-object.json](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/configs/stage0-independent-object.json)。通过 `scripts/stage0_trace.py --config <配置> --out <新目录>` 生成 trace，再由 `scripts/stage0_render.py --config <配置> --trace <trace> --video examples/456483158.mp4 --out <视频目录>` 生成两个 MP4。

### EgoExplorer ep4 场景恢复与最终资产

- 旧 `file-003.mp4` 任务计算完 57 个 SAM3D 实例后，在工作进程退出时未完成队列交接。已停止等待中的旧进程，保留其 Stage 1/2 文件。恢复时重新核对 41 帧 RGB、置信度及外参，对齐点云抽样的逐坐标 P95 差为 0，57 个实例的可见帧与最佳视角逐项匹配。
- 在 GPU 3/4 按原模型逐个重算并原子保存 **57/57** 份实例，随后按原顺序合并，由 RAS 完成原有验证、尺度校准及 floor/wall 基础精修。**12:23:33（上海时间）导出最终 GLB**。文件 **76.2 MB**，GLB 2.0 容器长度与实际文件一致。文件内有 **58** 条 mesh 记录，Trimesh 解出 **57** 个三角几何、**532,624** 个三角面，场景边界均为有限值。
- GLB 读取验收通过。原尺度校准对部分纸张、窗、带状物及管件触发保留原尺度的保护，仍有各向异性残差。ep4 的 R1 支撑、碰撞和抓放需在接入时逐项复验。
- [ep4 final_scene.glb](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/ras/final_scene.glb) · [GLB 校验 JSON](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/native_glb_validation.json) · [恢复运行日志](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/driver.log) · [恢复任务脚本](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ep4-ras-05a6120-20261117-0954-stage3-recovery/recover_stage3.py)

### 456 慢速搬运与 ep4 原生场景预检

2026-11-17 在 dgx56 验证。Stage 0 仍用于原重定向与独立物体轨迹的同帧比较。新物理 trace 同时记录源视频时间、控制回放索引和模拟秒数。旧 B 的 24 个 trace 字段在兼容性复跑中逐数组相同。

- 原 B 以 F82 盒系夹持为基准，F124 首次持续偏移 ≥2 mm，F129 首次持续 ≥5 mm，F135 失去双侧接触。该时实测开口仍减小。半速版 F0–81 物理前缀与 B 一致。F82 起按实测盒系锁定生成持物腕部目标，目标每个 30 Hz 回放行前进 0.5 个源帧；物理每步 4 ms。整段 517 行、4,308 个物理步。
- 半速版盒子未触地，搬运到椅边；约 F220 时出现夹爪与椅面碰撞，最终盒底比椅面高 27.16 mm，椅面未承重，释放门保持关闭。F90–120 实测腕线速度 P95 由 1.600 降至 0.442 m/s，角速度 127.1 降至 38.9 °/s，角加速度 1007 升至 1122 °/s²。该比较同时换了持物腕部目标。全段实测对本版命令位姿 P95 从 118.20 mm / 26.59° 变为 30.65 mm / 7.22°。实测对原重定向从 361.60 mm / 84.87° 变为 401.44 mm / 109.67°。
- ep4 用原 RAS 轴约定将原生 GLB 转回 Z-up。原生网格中的 z=0 网格线是可视辅助几何，测试使用单独的地板碰撞。F543、F621、F699、F777 支持黑台面局部深度估计，250 Hz 球体落体通过地板、台面及错误高度对照。原生大烧瓶真实碰撞在黑台面末 125/125 步承重，其初始到最终转动 16.4°。结果限定在原生重建单位与单独支撑面。
- ep4 全片 EF3R↔RAS 相机配准留出 P95 约 518 mm / 47.9°。F531–840 右手操作小烧瓶，原生 GLB 的 `bottle_0` 是不同的大烧瓶；现有瓶类实例没有独立小烧瓶掩膜。黑台面窗口四个精确同源相机未求出正平移尺度，原片物理抓放仍受对象和局部尺度约束。

- [456 半速左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_2x/render_parent/source_and_sim.mp4) · [半速独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_2x/render_parent/robot_fpv.mp4) · [同源逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_2x/report_parent/trajectory_errors.csv) · [原 B 失滑诊断](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/b-f90-135-diagnostic.csv)
- [ep4 地板和黑台碰撞来源](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/scene_preflight/geometry_evidence.json) · [原生大烧瓶落体验证](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/scene_preflight/native_bottle0_bench_probe.json) · [分窗配准](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/registration_window.json)

#### ep4 R1 台架结果

- 为检查 R1 物理接入，使用原 GLB 提取的大烧瓶视觉网格及凸包，原片深度重建的黑台面局部支撑和 z=0 地板。台架采用 1 RAS 单位 = 1 仿真米、瓶体质量 0.2 kg 及人工编排目标。原片 F531–840 仅提供事件视频上下文。
- 0.5× 回放执行 310 行、5,171 个 4 ms 物理步。F611–665 双指都有接触，起始台面始终承重，瓶体未抬升，目标台面无接触，释放门未授权。指垫对台架目标的实测位置误差中位数 4.8 mm，P95 11.6 mm；原片手轨迹误差无法从这组台架记录取得。
- 另以静态图像特征及深度对应检查配准。台面内四个留出视角的 3D 残差 P95 约 73–110 mm（按拟合尺度换算到 EF3R 单位）；离开台面的 F854 约 730 mm。相机轨迹稀疏与对象缺失仍阻挡原片抓放验证。

- [ep4 左原片右台架四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/replay_2x_attempt1/source_context_r1_sandbox_labeled.mp4) · [独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/replay_2x_attempt1/robot_fpv.mp4) · [逐帧误差与承重](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/replay_2x_attempt1/per_frame_trace.csv) · [复现命令](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/replay_2x_attempt1/RUN_REPORT.md) · [静态深度配准复核](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/registration/depth_correspondence_probe.json)

- 同一台架实测 trace 补渲染原生 GLB 的 56 个静态三角网格，移除旧的 `bottle_0` 静态副本和可视地板网格线。环境只参与渲染，原台架物理和指标一致。[带原生背景的四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/render_native_background/source_context_r1_sandbox_labeled.mp4) · [带原生背景的独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/ras-native-r1-20261117/bench_native_bottle0_sandbox/render_native_background/robot_fpv.mp4)

#### 456 三分之一速对照

0.5× 与 0.33× 在 300 个原片整数帧的物理指垫目标逐元素相同，分别从各自源时间网格重解全身 IK。持物目标来自历史通过版盒路线与 B F82 实测盒系抓姿，故与原重定向有较大偏差。两版 F0–81 的实测指垫、盒位姿、关节和接触数组均与原 B 相同。三分之一速实际以 250 Hz 执行 6,116 步、24.464 s，视频 734 帧。

| 指标 | 0.5× | 0.33× |
| --- | --- | --- |
| F90–120 实测腕线速度 P95 | 0.442 m/s | 0.399 m/s |
| F90–120 实测腕角加速度 P95 | 1122 °/s² | 388 °/s² |
| F90–210 盒系平移滑移 P95 / 峰值 | 21.55 / 28.43 mm | 2.51 / 20.61 mm |
| F90–210 双指全物理步保持接触的回放行 | 237/241 | 361/361 |
| 同源实测对本版指令 P95 | 30.65 mm / 7.22° | 27.24 mm / 5.76° |
| 同源实测对原重定向 P95 | 401.44 mm / 109.67° | 400.93 mm / 108.74° |
| 最终盒底高于椅面 | 27.16 mm | 16.08 mm |
| 椅面承重、授权并实测开爪 | 无 | 无 |

- [三分之一速左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_rate_parent/physics/source_and_sim.mp4) · [独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_rate_parent/physics/robot_fpv.mp4) · [逐源帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_rate_parent/report/trajectory_errors.csv) · [速度滑移复核](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/rate_comparison.json)

#### 456 保留实际搬运的末段落座诊断

把已经保持持物的三分之一速实测前缀保持到 F180，F180–202 平滑接入 72° 局部腕姿解。F0–180 的实测指垫、盒体、底盘、关节、双指及接触数据与三分之一速对照逐数组相等。72° 为相对历史盒姿参考的候选旋转，属较大末端姿态改动。误差表以执行轨迹为准，未使用混合计划的占位 IK 误差。

最后双指接触在 F230.000（17.564 s）。F230.333（17.600 s）首先达到椅面载荷门限，实际竖向冲量 0.02288 N·s，同一回放行的最低载荷门限为 0.01413 N·s。**全段通过承重门限且双指接触的回放行数为 0**，无授权、无实测主动开爪、未执行撤离尾段。盒子随后由椅面单独承重 6.80 s，独立承重末段相对最终点的最大平移 2.06 mm，末端落点平面误差 9.97 mm。本次验证了碰撞体能接住盒子并放稳，受控释放仍未通过。

同源帧实测对本版指令 P95 为 **28.34 mm / 27.07°**，实测对原重定向为 **387.64 mm / 113.13°**。不改变椅面碰撞、躯干限位或开爪门限。

- [左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_prefixexact_parent/physics/source_and_sim.mp4) · [独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_prefixexact_parent/physics/robot_fpv.mp4) · [逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_prefixexact_parent/report/trajectory_errors.csv) · [椅面载荷、双指与开口逐帧](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_prefixexact_parent/seat_gate_frames.csv) · [接触与放稳审计](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_prefixexact_parent/seat_gate_audit.json)

### 基于物理接触的释放回归、小烧瓶源视频接入

2026-11-17 在 dgx56 复跑。释放门使用同一 4 ms 物理步的双指有效冲量和目标支撑的竖直冲量。R1 多接触回放单独记录实测开口、完全离指且独立承重和夹取期间的支撑碰撞。456 的撤离尾段由包内时间区间决定，已授权的开爪使用原有渐开命令。

- 历史 456 通过版在授权前的实际指垫、盒位姿、关节、控制和接触与历史 trace 逐数组相等。重新编号源帧 +731，全部对照物理数组逐元素相等，仍通过训练验收。移开椅面或用夹持和承重错开的旧候选，均未授权开爪。旧 ep4 大烧瓶台架过去记录了 55 帧触碰，在新口径下测到 0 帧同一物理步内的双指有效受力。
- 456 新 0.33× 候选保留 F0–180 的实际搬运。在末段用盒底到椅面的测量和指尖净空改底盘站位与下放目标。F200–240 的 121 回放行都有双指，目标家具碰撞、椅面负载和开爪授权均为 0。F230 仍距椅面 2.76 mm，最终约 2.35 mm。全段实测对本版命令 P95 为 28.22 mm / 18.99°，对同源原重定向 P95 为 400.77 mm / 114.36°。后续小转腕诊断也没有满足承重门。
- ep4 右手小烧瓶独立从同帧 RGB、SAM3 掩膜和 EF3R 深度重建，共 30,178 面的带纹理网格。台面约束后同帧 IoU 0.816、留出 F531 IoU 0.653，原片放下后的独立回投锚 IoU 0.844。黑台面同坐标深度在四个 RAS 视图复核，22 个 EF3R 同帧深度视角估计局部尺度。留出深度误差 P95 约 44.7 mm。碰撞足底修平 0.5 mm 后，250 Hz 落体末 125/125 步有效承重，倾斜 0.48°。质量和材料采用测试参数。
- R1 以原片两端物体锚、同源右腕观测及显式标记的缺测插值建包。短接触窗用重建瓶颈几何定义指垫姿态，未模拟液体和左手承托。半速物理跑完 310 行、5,171 步，只有 2 行双指有效接触，瓶子未被双指抬离台面，也没有授权开爪。实际腕部相对命令 P95 为 44.28 mm / 5.85°，相对有原始右腕观测的 248 行 P95 为 410.74 mm / 177.35°。两口误差保留各自坐标参照和有效覆盖。这里的抓取阻塞出现在手部深度、腕轴到物体的接触配准及稳定闭合阶段。

- [456 物理四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected/render/source_and_sim.mp4) · [独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected/render/robot_fpv.mp4) · [逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected/report/trajectory_errors.csv) · [正反回归](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/support-transfer-20261117/gate_regression/checks.json)
- [ep4 局部尺度与网格](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117/asset/registered/registered_asset.json) · [独立落座锚](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117/tracking/release_seed/release_asset_pose.json) · [真实物理逐帧误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent/physics/per_frame_trace.csv) · [左原片右四视图](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent/physics/source_and_sim.mp4) · [独立右腕](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent/physics/robot_fpv.mp4)

### 通用 R1 双臂与底盘共同拟合

在 `scripts/compat/large_range_track.py::solve_wbc_track` 中，左右指垫共享底盘 SE(2)、四个躯干关节和两组臂关节。相邻源行的实际位移及位移变化进入残差，保留底盘、关节和躯干约束。`examples/r1_multicontact/replay_multicontact.py` 读取同源帧的双腕目标和左腕有效掩膜，在 250 Hz 子步插值关节指令。当前物体释放门只由右指和目标承重条件控制。

ep4 保持同一小烧瓶、台面、原片帧、腕指令和碰撞几何。默认腕姿权重 4、底盘参考权重 3 的半速版把底盘从 0.32 m 提高到 1.74 m，可保持双指离台 284 行。仅降低底盘参考权重到 0.75 后实测只走 0.46 m，未抬离。三分之一速把默认版实测腕角加速度 P95 从 753 降为 379 °/s²，末态瓶子倒下。半速腕姿权重 10 对照保持 268 行夹持离台，F827 承重授权，F828 实测开爪并独立承重，持续 217/217 步、0.868 秒，末态倾斜 0.83°，横移 0.18 mm，落点距原片锚点 8.83 mm。该版实测相对指令 P95 为 109.59 mm / 11.79°，相对原片 248 行有效腕观测为 478.52 mm / 175.33°。整段视频腕轨迹误差和短尾窗以外的放稳持续时间仍需验收。

bp14 原双映射共 61 行，13 行源左臂关节超限。Luna 在其余 48 行对比原有固定底盘独立解与新联合解。权重 3 的规划 P95 左腕 3.47→1.54 mm，右腕 0.052→5.14 mm；通用 SAPIEN 回放同一段实测左/右 15.55/14.46 mm，确认双臂均实际被驱动。bp14 只验运动执行。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run=examples/r1_multicontact/runs/wbc-20261117
runner=examples/r1_multicontact/replay_multicontact.py
/tmp/embodiedgen-local/bin/python "$runner" "$run/ep4_reference3/package" "$run/repro_ep4_default" --speed 0.5
/tmp/embodiedgen-local/bin/python "$runner" "$run/ep4_pose10_confirm/package" "$run/repro_ep4_upright" --speed 0.5
/tmp/embodiedgen-local/bin/python "$run/prepare_dual_motion_check.py"
/tmp/embodiedgen-local/bin/python "$runner" "$run/bp14_production/package" "$run/repro_bp14"
/tmp/embodiedgen-local/bin/python examples/r1_multicontact/cycle_gate.py
```

- [ep4 全部物理对照](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/wbc-20261117/ep4_wbc_ab.json) · [直立放稳逐帧记录](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/wbc-20261117/ep4_pose_ori10/physics/per_frame_trace.csv) · [双臂独立复核](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/wbc-20261117/independent-bp14/independent_report.json) · [双臂控制执行](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/wbc-20261117/bp14_production/physics/dual_motion_audit.json)

### 三条原片的统一接触约束回放

`examples/r1_multicontact/replay_multicontact.py PACKAGE OUTPUT --contact-policy` 先保留旧物理输入跑出接触试验，再用真实双指受力与离台事件选择搬运抓姿。指垫在同一物体系保持固定相对位姿和开口，已有刚性目标逐数组保持。实测和命令抓姿分别记录，后处理可验锁姿是否真的保持。观测不足的左腕保持缺测。多个支撑按原始源行绑定到各自的真实碰撞 actor，授权还需实际目标承重和双指同时受力。

复现与逐帧日志统一存放于 `examples/r1_multicontact/runs/contact-policy-20261117/`。`audit_contact_replay.py` 同时输出实测相对输入 pair、相对本版命令两套腕部误差与覆盖、线和偏航角加速度、授权前接触载荷、独立承重及站位提前量。原片与仿真按同源行并排，播放速度使用实际仿真时间。`contact_probe/` 可与同次新回放逐数组比较。

ep4 保留刚性指令后，实测抓姿漂移 P95 为 0.93 mm / 1.77°（276/276 锁定行双指接触）。黑台承重后授权开爪，独立承重 217/217 步、0.868 秒，末态倾斜 0.83°、落点偏差 8.83 mm。右腕对输入 pair 的有效源行误差 P95 为 105.64 mm / 11.17°。左腕缺测。底盘线加速度 / 偏航角加速度 P95 为 2.03 m/s² / 169.79°/s²，站位提前量未通过。

- [通用运行与渲染命令](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/README.md) · [ep4 本轮验收](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/contact-policy-20261117/ep4/physics-preserve-rigid/contact_replay_audit.json)

#### 选中的三条原片报告

| 样本 | 实测右腕对 pair P95 | 底盘线 / 偏航加速度 P95 | 放置证据与未通过项 |
| --- | --- | --- | --- |
| 耳机盒 456 | 66.72 mm / 38.82° | 5.54 m/s² / 542.66°/s² | 椅面承重后开爪，467 步独立承重，1.868 秒。落点偏差 5.71 mm，盒底与水平面夹角 1.25°，完整朝向对 pair 偏差 21.11°。抓取站位提前 0.47 秒，放置站位未验到提前。26 行机器人与家具接触。 |
| Chairbottle 木椅到白椅 | 22.52 mm / 19.60° | 0.61 m/s² / 10.07°/s² | 放置站位提前 0.93 仿真秒。白椅承重后开爪，216 步独立承重，0.864 秒，末态 0.32°、落点偏差 1.68 mm。家具碰撞为 0，实测躯干峰值 34.39°/44.42°/17.23°，保持原硬限位。 |
| ep4 | 105.64 mm / 11.17°（248 有效源行） | 2.03 m/s² / 169.79°/s² | 217 步独立承重，0.868 秒，末态 0.83°、落点偏差 8.83 mm。底盘提前到位未通过，未处理的原始腕轨迹误差仍大。 |

三条均只有右腕目标。左腕不伪造，双手接触优先级在有双腕目标的包中生效。Chairbottle 592 行全段在第一程失夹，498 行机器人碰家具、454 行物体触地，未授权释放；原片相机配准不足，路线仅用于失败诊断。

耳机盒复用旧成功版的站位，只在输入处把内部 XY 转到世界坐标，原偏航保留相对 R1_BASE_Q 的表达。椅面曾有实测载荷，进入既有站姿后按负载反馈做最多 8 mm 的小步下探，求解腕部时允许使用限幅的躯干。Chairbottle 通过版把临落座前实测的稳定瓶系抓姿和落座高度修正编译到 `placement_refinement.npz`。44 行按同源帧写入，必须落在试跑验证的实际夹持窗以内。物理仿真使用同一入口，碰撞、支撑和原躯干硬限位均参与回放。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
r=examples/r1_multicontact/runs/contact-policy-20261117
s=examples/r1_multicontact
python=/tmp/embodiedgen-local/bin/python
$python $s/replay_multicontact.py $r/headset/package-world-base-v2 $r/repro-headset --contact-policy
$python $s/replay_multicontact.py $r/chairbottle/wood-white-376/package-verified-tracking-margin $r/repro-chairbottle-wood-white --speed .5 --contact-policy
$python $s/replay_multicontact.py $r/chairbottle/route-b-592/package $r/repro-chairbottle-full --speed .5 --contact-policy
$python $s/replay_multicontact.py examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package $r/repro-ep4 --speed .5 --contact-policy
$python $s/audit_contact_replay.py PACKAGE OUTPUT
$python $s/render_multicontact.py PACKAGE OUTPUT --source ORIGINAL_VIDEO
```

### 渐增运动代价的同输入物理对照

`--contact-policy --progressive-motion` 保持物理试跑和场景资产。偏离参考路线的速度修正和实际底盘加速度使用渐增代价 `e²(1+(e/s)²)`，上身使用每段累计俯仰。物理同输入测试的全段渐增方案导致耳机盒和 Chairbottle 后半段都失去承重释放。只在证实搬运的中间段接入，并固定前后接触站位，可保住这两个版本的落座。耳机盒实际底盘线/偏航角加速度 P95 从 5.54 / 542.66 降至 4.41 / 367.45，第三段躯干俯仰角加速度从 390.36 降到 330.04°/s²。独立承重 467 步，26 行家具碰撞。Chairbottle 后半段的相应底盘指标从 0.61 / 10.07 增至 0.62 / 15.40，继续用原版本。默认控制入口维持不变。

- [全部同输入 A/B 数值](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/progressive-body-20261117/ab_summary.json) · [耳机盒渐增且锁接触版本](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/contact_replay_audit.json) · [Chairbottle 后半段对照](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/progressive-body-20261117/chairbottle-protected/contact_replay_audit.json)


### 456 · 共享时钟与全身分窗物理 A/B/C

耳机盒同一份 RAS 场景、pair 和全身路径在 DGX56 完成 300 源帧、2,500 步、10 秒的 SAPIEN 对照。A 精确复现历史实测。B 在历史双指无支撑搬运窗内只重排时间。两个窗的实际底盘线 jerk P95 为 240.60 → 182.49 m/s³，总行程约 1.88 m。第三段躯干角 jerk 为 13,127.41 → 10,002.79 °/s³，角加速度 P95 为 247.61 → 265.42 °/s²。两版自由搬运 1,216/1,216 步都保持双指接触，实际夹持相对位姿偏差略增。椅面承重后实测开爪分别为 F244、F239，独立支撑为 1.868、2.036 秒。撤爪后横移为 1.04、2.01 mm，机器人碰家具各 26 行。这一结果仅用于 Stage 3 平滑回归。

- [复现命令和指标定义](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/headset/README.md) · [完整 250 Hz 统计](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/headset/summary.json) · [原时钟逐帧 CSV](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/headset/A/measured_frame_deltas.csv) · [共享时钟逐帧 CSV](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/headset/B/measured_frame_deltas.csv)

C 复用 B 的 2,500 步时间表，在两段自由搬运调整 73 行全身目标。相对冻结路径的夹爪正运动学最大偏差为 0.884 mm / 0.081°。C 的搬运窗底盘线 jerk P95 进一步降到 136.12 m/s³，夹爪相对盒姿偏差由 B 的 14.62 mm / 29.17° 降到 12.57 mm / 26.44°。F238–240 椅面与双指同时受力，F241 实测开爪。1.968 秒椅面独立支撑，横移 1.74 mm、末态落点误差 6.30 mm。仍有 24 行机器人与家具碰撞，底盘累计行程约 1.88 m。C 重跑的 250 Hz 指令、关节、接触和物体位姿数组完全相同。


#### HOT3D clip-002088 · 真实双手同杯的平滑对照

DGX56 筛查本地 10 条 HOT3D Aria 原片，选 clip-002088 F0–19 的同一只花纹杯。原片三相机关键帧可见双手接触杯体。以官方 MANO 与杯子模型配对估计，两侧手的最近采样表面距离均低于 0.5 mm。源数据无受力标签。

在同一 30 Hz 时间网格按 UmeTrack 腕坐标比较。逐腕独立平滑后的最大相对腕姿变化为 87.02 mm / 26.85°。平滑杯子并固定两只手在 F0 的杯系腕姿，可以按构造维持双腕相对刚性，左/右实际腕部观测的 RMS 偏差分别增到 45.1 mm / 25.9° 和 20.4 mm / 13.4°。两个手接触同一目标可作为接触约束的证据，整段恒定杯系腕姿在此窗口不成立。该对照验证运动学，未运行双臂 R1 物理。

- [同源三相机关键帧](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual/clip002088_source_montage.jpg) · [逐帧接触几何](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual/clip002088_object8_geometry.csv) · [双腕 A/B 与原片误差](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/shared-time-20261117/bimanual/clip002088_umetrack_ab_closure.json)

### 同源手观测到夹爪的尺度

先将手部接触点、物体网格和相机外参配准到同一 VGGT 世界，留出同帧检查手物接触及场景深度。Stage 0 的 `scene_scale.hand_to_gripper` 接收经核对的同世界对应跨度。提供 `registered_geometry_sha256`、`hand_contact_span_map`、`gripper_pad_span_m`、`max_usable_pad_span_m`、`max_span_residual_m`，以及上层 `evidence`。目标跨度取 R1 指垫对应的已测工作距离。多个匹配跨度的比例取中位数，若不服从同一尺度或超过有效开口则拒绝。统一缩放网格、支撑、手物轨迹平移、底盘 XY 与注册相机平移。头高从 R1 FK 获取。旧版以实测支撑高度作尺度锚的入口仍可用。

Chairbottle 的同源 VGGT 相机存在，部署家具做过逐物体修补，旧手轨迹跨链配准未过。继续使用该包做执行诊断时保持原尺度，请在原图同源深度中验证新的手物注册后再提交上述跨度。[实测证据](../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-vggt-相机轨迹手到夹爪尺度与公共入口整段对照)
