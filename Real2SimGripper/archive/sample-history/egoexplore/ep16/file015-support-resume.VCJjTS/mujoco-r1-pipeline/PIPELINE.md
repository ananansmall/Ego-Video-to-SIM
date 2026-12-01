# file-015 从视频到 R1 的 SAPIEN 与 MuJoCo 接口

```text
原片
  ├─ RAS、SAM3、SAM3D、同帧深度 ─→ 米制 Z-up 场景、相机、同一物体和支撑证据
  └─ EgoFound3R ─→ 源帧索引、原始重定向、手和接触观测
           ↓
按事件找抓取、放置和重抓窗口
           ↓
AGILE 提供局部手物关系及接近方向
           ↓
用瓶网格与 R1 两个实际指垫求一次物体系抓姿、开口
           ↓
抓取后沿物体参考传播同一抓姿，放置窗处理进退净空和承重
           ↓
按源帧冻结 pair、底盘站位、R1 关节控制与碰撞资产
           ↓
  SAPIEN 全身回放                  MuJoCo 回放
           ↓                             ↓
同样核对实测双指接触、滑移、承重、实际开爪、撤离后的静置
```

只有抓取、放置和重抓附近需要精修。物体系夹持变换 `T_object_pad` 在同一次搬运中固定。世界系的指垫目标由参考瓶轨迹 `T_world_object @ T_object_pad` 给出。回放时瓶作为自由动力学物体，用接触传递夹持和承重，逐步读取实际瓶姿。事件之外保留原手重定向，局部过渡也受其源帧窗口约束。

| 模块 | 输入与输出 | 现有入口 |
| --- | --- | --- |
| 感知与注册 | 同源相机、重力、米制尺度、物体 ID、物体和手姿、观测质量 | `register_video_observations.py`、`reconstruct_sam3d_track.py`、现有 RAS 和 EgoFound3R |
| 接触窗与手物微调 | 源帧窗、物体姿态、AGILE 优化手物导出 | `plan_contact_windows.py`、`refine_agile_windows.py` 与 native AGILE |
| 双指抓姿 | 物体网格、原始进爪参考、URDF 指垫与行程；输出固定的物体系位姿和两指滑块位移 | 本例 `gripper-geometry-review/file015_object_pinch_probe.py` 已测，保留为隔离诊断 |
| pair 与全身 IK | 原始目标和局部更新、物体／支撑 ID、底盘参考、关节约束 | `compile_stage2_contact_windows.py`、`replay_multicontact.py` 内关节求解 |
| 引擎回放 | 同一份已验收目标与碰撞资产；输出实际关节、物体位姿、接触和支撑数据 | 现有 SAPIEN 连续入口，MuJoCo 的双指夹具及整机运动学探针已单独实现 |

## 接口约定

- 目标包沿用 `paired_targets.npz` 的 `src_frames`、`video_fps`、`grip_states`、`T_world_pad`、`T_world_object`、`grip`、`object_ids`、`support_ids` 和 `base_reference_se2`。两个指关节的 `grip` 表示以米为单位的行程，实际内侧开口由 URDF 几何计算。
- `geometry.json` 保存物体、质量、实际碰撞、显示资产及已校准支撑的 ID。将架内承重面和可见外缘分别记录。整身控制和夹具用各自的接触验收，夹具台架不进入 file-015 的场景包。
- 引擎侧用关节名找 `jnt_qposadr` 和自由度地址，驱动通过 actuator 名称绑定。MuJoCo 模型恢复平面底盘 x/y/yaw，指垫位置用同一个 `right_gripper_link` 加局部 x 偏移。渲染相机位姿与像素证据使用源帧索引。
- 物理 trace 保留实际子步时间。记录两侧指垫接触和同一指定支撑的竖直承重。MuJoCo 可由 `mj_contactForce` 读接触坐标系中的力，转换为世界坐标并按子步累积冲量，供既有承重开爪规则使用。开爪输出和实测开口单独记录。

## 已执行的整身模型检查

使用实际 R1 URDF 的原碰撞资产导入 MuJoCo 3.4。隔离模型保留固定连杆名字，增加平面底盘和 15 个命名驱动。碰撞模型用于对齐检查，显示网格仍来自原渲染入口。以 F4326、F4338 的同一份 D 版 IK 关节角、双指开口及底盘输入，检查手掌、前移指垫和双指原点。两引擎的指垫最大位置差 0.000497 mm、姿态差 0.000030°，双指原点最大位置差 0.000512 mm。此项验证包含模型、关节索引、驱动绑定和 FK；整身带物动力学另行验证。

相邻项目的 `Ego-Video-to-SIM/combination/trajectory_optimization/mujoco_backend/mujoco_env.py` 可作参考。该后端现有 `set_root_pose` 以 `nq>=7` 推断根为自由关节，若装入平面底盘会误写机器人其他状态。当前探针改用按关节名的地址映射，在各自隔离模型里核对。

碰撞预检由 `file015_render_mujoco_r1_fk.py` 读取真实 R1 碰撞几何和同一个瓶凸包。F4338 最初两帧单独求解记录在 `mujoco_r1_kinematics_v2.json`，瓶和 `torso_link4` 有 45.36 mm 的几何重叠。同一底盘和指垫目标以连续参考中的关节角作热启动，复查帧只剩两指与瓶的几何接触，未出现躯干碰撞。这个结果表明规划需要把持物与躯干的净空纳入 IK 候选检查。关节角精度和单帧无躯干碰撞不足以证明整段净空。热启动结果见 `mujoco_r1_kinematics_warm.json` 和 `warm_geometry_joints.csv`，其中瓶仍以参考姿态放在画面里，用于查几何。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
E=examples/egoexplore/ep16
S=$E/stage0-replay
D=$E/file015-r1-abc-diagnostic-20261116-luna-max
W=$E/file015-support-resume.VCJjTS/mujoco-r1-pipeline
U=/cto_studio/linzhengan/3d_ws/Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf
O=$(mktemp -d "$W/fk-check.XXXXXX")
for engine in mujoco sapien; do
  env=retargeting
  if [ "$engine" = sapien ]; then env=robotwin_curobo; fi
  "/home/linzhengan/miniconda3/envs/$env/bin/python" "$W/file015_mujoco_r1_fk_probe.py" \
    "$engine" "$D/D_geometry_contact_target.npz" "$D/render_D/stage0_frame_errors.csv" \
    "$O" --stage "$S" --urdf "$U" --pad-forward .0369
done
cat "$O/fk_cross_engine.json"
```

现有精确源帧仅覆盖局部诊断。整段 MuJoCo 仍需已验收的连续接触窗、架内实际承重面、动态执行器参数和完整接触日志。两帧 FK 一致后即可复用已有姿态和参考包，实测接触指标继续决定通过条件。

## 双指物理短测

Luna max 用 MuJoCo 3.4.0 读取相同的瓶凸包、URDF 指垫尺寸和物体系抓姿。质量 0.08 kg、摩擦系数 0.5、重力 −9.81 m/s²、步长 0.004 s。原控制时序闭合后抬升 6.5 cm，再水平搬运 12 cm。瓶是自由动力学刚体，由接触带动。SAPIEN 指垫用运动学目标，MuJoCo 夹具用 x/z 及双指滑块位置执行器，控制方式差异需要考虑。

| 夹具 | 搬运双指接触子步 | 最大相对平移 | 最大相对旋转 | 最大瓶轴倾斜 |
| --- | ---: | ---: | ---: | ---: |
| SAPIEN 原夹具重测 | 260/260 | 0.263 mm | 1.068° | 0.806° |
| Luna MuJoCo 原开口 | 260/260 | 4.498 mm | 29.824° | 29.752° |
| MuJoCo 按碰撞凸包重新标定开口 | 241/260 | 21.654 mm | 9.310° | 9.104° |

原开口跑完搬运，瓶实际平移 119.66 mm、抬升 63.89 mm，中途倾斜明显。按碰撞凸包查询单指间隙后，将两个指关节的接触行程分别标定为 26.561 和 23.945 mm，对应约 0.1 mm 接触搜索容差。两帧独立标定的行程一致。重标定降低了倾斜，但瓶实际抬升约 43.1 mm，滑移增大。两次结果均应保留，便于核对抓取预紧和实际指垫受力。

原开口结果、60 帧渲染和复现命令见相邻 `file015-mujoco-geometry-fixture-20261116-luna-max` 目录。凸包开口对照在 `hull_calibrated_run`。

```bash
E=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16
F=$E/file015-mujoco-geometry-fixture-20261116-luna-max
W=$E/file015-support-resume.VCJjTS/mujoco-r1-pipeline
M=/home/linzhengan/miniconda3/envs/retargeting/bin/python
O=$(mktemp -d "$W/pinch-check.XXXXXX")
MUJOCO_GL=egl "$M" "$F/file015_mujoco_pinch_fixture.py" --out "$O/original" --render
MUJOCO_GL=egl "$M" "$F/file015_mujoco_pinch_fixture.py" \
  --geometry "$W/hull_opening.npz" --out "$O/calibrated" --render
```

另有以瓶重与摩擦估算的固定夹持力对照，使用同一凸包开口。启动时进程仍在等待 dgx56 共享文件系统读入，尚无可验收结果。保留 `prepare_mujoco_contact_force_probe.py` 和 `force_hold.log` 供追踪。
