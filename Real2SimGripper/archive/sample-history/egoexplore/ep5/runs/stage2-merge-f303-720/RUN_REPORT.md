# ep5 F303–720 · stage2 最终场景合跑报告 (2026-11-17)

## 场景与配准

最终场景 = `ras-mainv3-gravity-luna-xhigh.20261116/scene_assets_stage2_final/final_scene_world.glb`
(19 MB,节点 background/oven_rack/black_countertop/oven_cavity/oven_door,重力 Z-up、地板 z=0,
sphere-drop 抽测通过)。烘箱门/腔碰撞由旧执行帧的密集 `oven_door.obj`/`oven_cavity.obj`
(`replay-oven-agile.high`,门 15335 顶点/腔 9039 顶点)经刚体重配准变换到 stage2 帧重烘;
架板/台面棱柱同样由旧 `table.obj`/`chair.obj` 重烘。

配准(`register_pair_to_stage2.py`,变换与哈希见 `registration_manifest.json`):
1. 桥接旋转取 `module-floor.jfWG8k/bridge_audit.json` 的 stage2→old R/t;
2. **重力找平**:桥接后旧 Z 在 stage2 中偏 3.00°(正是世界桥直接注册时烧瓶滑 408.7 mm 的根因),
   用 3° 旋转找平,合成 M 为绕 Z 的 −81.402° 旋转(行 2 = (0,0,1),纯竖直映射);
3. **xy 拟合**:平移 xy 由旧烘箱门/腔几何中心对齐 stage2 点云包围盒中心拟合,c_xy=(0.041, 0.0285) m,
   对齐后旧架板/台面中心与 stage2 点云中心差 ≤2 cm;
4. **z 分摊**:旧架板-台面竖直间隔 0.3404 m 与 stage2 的 0.32955 m 差 10.85 mm,均分 ±5.4 mm
   (架板顶落在 1.0600 m,台面顶 0.7196 m,均记录);
5. **位姿约定修复**:该包 `T_world_pad/_gripper` 为规范齐次矩阵,而 `T_world_object/_pad_object/
   _gripper_object` 底行为 [0,0,0,0](旋转相对、平移列为世界系,使 `T_world_pad @ T_pad_object ==
   T_world_object` 按普通矩阵乘成立)——逐键按各自约定变换,变换后两条恒等式按 1e-9 复验通过。

## 合跑结果(F303–720,418 帧,250 Hz,hermite + F499–520 控制窗,烘箱门/腔碰撞接入)

| 指标 | 台架回归(旧帧,保留) | **stage2 合跑(本次)** |
| --- | --- | --- |
| training_data_pass | true | **true** |
| IK p95 | 0.16 / 0.19 | **0.235 mm / 0.223°** |
| 物理对命令 p95 | 51.95 mm / 3.61° | **40.02 mm** |
| 首次双指接触 | — | F420 |
| 带载抬升 | F459 | F458 |
| 释放授权 / 实测开爪 | F604 | **F600 / F600** |
| 授权前三帧台面承重 | — | **1.79 / 1.87 / 1.53 N·s** |
| 释放后独立支撑 | 3.9 s | **4.036 s** |
| 放置 xy 误差 | 2.11 mm | 4.79 mm |
| 机器人碰家具 / 着地 | 0 / 0 | **0 / 0** |
| 躯干俯仰峰值(限 [22,26,26]°) | — | [18.9, 25.0, 24.8]° |

## 净空与接触(逐帧,`clearance/`)

- 真实碰撞对:0(全程);机器人碰家具/地面 0 帧。
- 烧瓶在腔内贴壁:F303–467(165 帧,含抬升退出),与腔体表面最小 0 mm(擦碰,无接触对);
  退出门平面:F439–537(44 帧),门最小 0 mm; Finger↔门 0.1 mm @F648;全程无卡滞。
- 烧瓶 vs 台架(F303–458 静置段)最小 3.0 mm——接触偏置内的静置,无穿透。
- 从 F458 抬升到目标支撑开始承重前的 F590，以 F458 的物体系夹持位姿为基准，最大滑移 **1.67 mm**，期间无失夹。以 F420 首次双指接触位姿为基准的原净空报告记录了约 **11 mm** 的偏移，包含起夹贴合阶段。F594 仍有双指接触，实际开爪为 F600。两种测量定义分别保留。 [承重及搬运审计](trace_audit_20261117.json)

## 复现

```bash
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" examples/egoexplore/ep5/register_pair_to_stage2.py      # 重配准 + 重烘碰撞
"$py" examples/egoexplore/ep5/hoi-release-upright-250hz.mbg1djn_/runtime_release_readback.py \
  examples/egoexplore/ep5/runs/stage2-merge-f303-720 \
  examples/egoexplore/ep5/runs/stage2-merge-f303-720/physics \
  --arm-control hermite --control-window 499 520
"$py" scripts/clearance_audit.py \
  --trace examples/egoexplore/ep5/runs/stage2-merge-f303-720/physics/exec_trace.npz \
  --package examples/egoexplore/ep5/runs/stage2-merge-f303-720 \
  --mesh-dir examples/egoexplore/ep5/runs/stage2-merge-f303-720/scene_assets \
  --supports table chair oven_door oven_cavity \
  --out examples/egoexplore/ep5/runs/stage2-merge-f303-720/clearance --slip-limit-mm 10
```

## 可播放媒体

- [左原片右四视图](physics/source_and_sim.mp4)(file-005.mp4 F303–721 同帧合成)
- [四视图物理回放](physics/four_views.mp4) · [右腕](physics/robot_fpv.mp4)

## 遗留

- ep5 同源 Stage 0(原片 EF3R 手/物观测 → R1 重定向冻结)仍未建,整片"实测对 Stage 0"评价
  按文档要求推迟到同源 Stage 0 建立之后;台架回归数字原样保留。
- F420 首次双指接触到 F458 抬升之间有约 11 mm 相对位置变化，后续可核对落在瓶底初始间隙、指垫贴合和场景配准的哪一步。
- `flask_load_probe.py` 的独立落体探针受烘箱烘焙面重叠干扰,承重证据以合跑释放门
  (三帧台面冲量 + 实测开爪)为准。
