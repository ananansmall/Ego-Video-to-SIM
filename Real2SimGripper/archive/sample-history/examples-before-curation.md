# examples/ — 本仓库使用的源视频与产物对照

两个源视频驱动了本仓库的全部验证链路。复制于此便于打包分享
（原始位置在 `3d_ws/` 根目录，勿删）。

| 源视频 | 用途 | 数据链 | 产物位置 |
|---|---|---|---|
| `456483158.mp4` (720×1280, 300帧) | 大范围跟随主验证视频 | ① HaWoR → `hawor_to_traj.py` → `seq456483158`<br>② **EgoFound3R** → `ef3r_to_targets.py` → `ef3r456`<br>③ EF3R + F2G-Pose → 物体实例 + 抓放<br>④ **AGILE 物理链** → `agile_to_targets.py` + `agile_object.py` → `agile456` (docs/12) | `output/456483158_hawor/`<br>`output/456483158_ef3r/`<br>`output/456483158/`<br>`output/456483158_agile/` |
| `7.mp4` (113帧, 左手) | 粉鸭 pick-place（fixed 后端）+ mint 重建演示 | RAS+MANO → GLB 场景 → `build_episode` | `output/7/`、`demo_output/duck/` |

## 相关数据目录（3d_ws 下）

| 目录 | 内容 | 生成模块 |
|---|---|---|
| `3d_ws/456483158/` | HaWoR demov2 输出 (tracks/SLAM/cam_space) | HaWoR |
| `3d_ws/7_mint/`, `mint_as_hawor/` | mint 手部重建 (113帧左手) | mint |
| `mano_ws/EgoFound3R/outputs/` | EgoFound3R: pickplace_456483158 / chest_kettle / chairbottle / opentouch_demo14 | EgoFound3R (arXiv 2610.01210) |
| `mano_ws/AGILE/output/456483158/` | AGILE 物理优化手-物交互 (aligned MANO+物体6D, 一键链 tools/run_456483158.sh) | AGILE (aim-uofa, SIGGRAPH 2026) |
| `3d_ws/F2G-Pose/outputs/video_456483158/` | 物体 6D 位姿逐帧轨迹 (300帧) | F2G-Pose (arXiv 2610.31623) |
| `3d_ws/traj_data_min/` | 7.mp4 的 RAS 场景 + mano 轨迹 (粉鸭任务输入) | vggt-omega + RAS |
| `3d_ws/_scratch/chairbottle/` | chairbottle 的 SVD 重定向 targets | cb_svd_retarget.py |

## 7.mp4 MINT×GLB 质检产物（已归档）

- 23 个 MINT 手部重建 × VGGT/RAS GLB 对齐质检图/视频（含 `mint_2d_overlay.mp4`、
  `mint_in_glb.mp4`）已归档至 `3d_ws/_archive/20261009_mint_glb_qc/`，
  生成脚本见其 `scripts/` 子目录（7.mp4 的重建质量检查产物，非管线输入输出）
- `ego_demo_output/*.mp4` — 早期 ego 管线演示视频（历史）

以上均为可视化演示产物，不属于任何管线的必需输入输出。


## 456483158 移动抓放对照

`examples/456483158-mobile-grasp/` 保存这条 300 帧原片对应的实验。`reference_replay/` 是现有管线对照，`final300_stowed/` 是桌面到椅座的移动抓放。`archive/sample-history/ee17-fixture-verification/` 保存 EE17 的定底盘夹持验证。

对照视频左侧显示完整源画面，右侧显示仿真正面、侧面、机器人第一视角和俯视。俯视中的青色点来自 EgoFound3R 场景点云，前三个视图显示仿真几何。底盘按轨迹移动，夹爪关节由驱动控制，小盒全程受重力和碰撞接触。

```bash
python scripts/render_source_and_sim.py \
  --source examples/456483158.mp4 \
  --sim examples/456483158-mobile-grasp/final300_stowed/four_views.mp4 \
  --out examples/456483158-mobile-grasp/final300_stowed/source_and_sim.mp4
```


### 手部重定向对照

456 的 AGILE 原轨迹对照位于 456483158-mobile-grasp/agile_tracking_clear/ 和 456483158-mobile-grasp/agile_contact_clear/。两版均覆盖 F0–F285。前者用于查看逐帧手腕和夹爪轨迹，后者检查物理接触。其他样例在 retarget-checks/。


### 456 场景生成与 AGILE 联合回放

`456483158-mobile-grasp/scene_agile/README.md` 说明同一原片时间轴上的建图、AGILE 接触优化、R1 重定向和物理验收。点云、支撑碰撞体和活动物体分别导出。回放以逐帧接触和落座报告为准。

进入该示例后运行 `bash run_pipeline.sh --help` 查看分阶段入口。各阶段读取已有上游产物，IK 计划、物理执行记录和视频可以分别重跑。

复跑 456 的正式移动抓放流程见 [ReplicateAnyScene + R1 移动抓放](../docs/archive/mobile/15_RAS_R1移动抓放.md)。

## EgoExplorer ep5

[运行目录索引](egoexplore/ep5/README.md) 记录冻结对照、早期回放与诊断证据。[代码阅读与验收](../docs/archive/mobile/EgoExplorer_ep5.md) 从原片追到场景、AGILE 接触窗、全身 IK、PhysX 和渲染。
