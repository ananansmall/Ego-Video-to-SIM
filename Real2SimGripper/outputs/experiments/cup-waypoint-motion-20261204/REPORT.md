# 双桌水杯 · 途中双航点与观测扰动

本次从[已验收的手部输入基线](../hand-input-cup-20261204/REPORT.md)派生一条移动变体。前桌抓取、转身、后桌放置和原夹持几何沿用基线，新增两个绕行航点与持杯段的小幅高度变化。作为 A3–6 的受控实验，使用合成右手执行抓放；HOT3D 002075 官方双手只提供手间距的时间变化。参加物理交互的是一只 R1 夹爪。

## 方法与验收口径

- **A4 派生。** 搬运路径在直行距离的 1/3 和 2/3 处分别向侧面偏移 140 和 120 mm。用保形三次插值连接，首尾回到原线路。双手的 150 行标注均有效。对双手平均点之间的距离作短、长尺度滤波差，重采样到搬运段，加边界窗并缩放至峰值 4 mm。手与杯施加同一平移，物体系抓姿和开口保持原值。起抓和落座段沿用原始样本值。
- **A3 航点。** 用实测底盘按次序核验，要求仍处于已确认夹持的搬运阶段，经过各点时 XY 偏差 ≤20 mm、偏航偏差 ≤5°。同时给同源行误差，以区分空间走偏和经过时机的变化。
- **A3 IK。** 以位置 ≤10 mm 且姿态 ≤5° 作为本轮逐控制行统计口径。分别算规划 FK 到其求解目标、运行时目标改写、下发 FK 到运行时目标，以及实测相对下发或原始参考。姿态参考、机械余量和抓放结果单独记录。
- **A5/A6。** 导出同次 HDF5，固定相同初始场景与物体，逐子步回放已下发指令。在物理与回放通过后，可签收本例的离线环节。实机和 RoboTwin 策略评估分开验收。

[变体定义及源数据哈希](fixture/motion_variant.json) · [双手标注](../bimanual-lookahead-20261203/hot3d-002075/official_hand_landmarks.npz) · [手到夹爪映射](hand_mapping_check.json) · [执行包回执](package_receipt.json)

## 实测结果

两处新航点均在已确认持杯的搬运段按序经过。底盘净移 1.100 m，实际路径从 **1.107 m 增至 1.160 m**，转向 179.994°。杯子实测抬升 267.01 mm，293 行确认搬运。F456 后桌承重授权，F464 实测开爪，F465 撤腕清空；随后连续独立支撑 1.000 s，杯心位移范围 0.149 mm。提前搬运、自碰和碰桌均为 0。最终杯心 XY 误差 17.33 mm，基线为 21.94 mm。两次路线不同，本对照只验证可通过性。

| 航点 | 实测最近执行行 | 最近空间误差 | 同名未重采样行上的误差 |
|---|---:|---:|---:|
| (0.340, 0.183) m | F304 | 4.03 mm / 0.012° | F309，66.46 mm |
| (0.320, −0.183) m | F332 | 3.95 mm / 0.010° | F338，68.46 mm |

F304、F332 分别对应控制器重采样后的源进度 309.11、338.14。源轨迹和实测核验都使用世界系，保留执行行与源行两种编号。

| IK 与跟随检查 | 基线达标行 | 航点变体达标行 | 变体位置 / 姿态 P95 |
|---|---:|---:|---:|
| 规划 IK 对其任务目标 | 491/491 | 491/491 | 0.40 mm / 0.59° |
| 下发 FK 对运行时目标 | 491/491 | 491/491 | 0.54 mm / 0.56° |
| 实测指垫对下发 FK | 463/491 | 462/491 | 11.83 mm / 1.05° |
| 实测指垫对同名源行 | 105/491 | 104/491 | 89.54 mm / 3.18° |
| 实测搬运指垫对重采样源进度 | 46/293 | 46/293 | 64.45 mm / 2.03° |

运行时目标对同名源行的位置 P95 为 91.70 mm，主要差距在下发 IK 以前。按搬运进度对齐后，实测的 X/Y/Z 绝对误差 P95 分别为 2.62/7.63/64.36 mm，其中运行时目标的 Z 误差已达 66.00 mm。下一轮优先核对实测抓姿锚与落座高度如何改变搬运参考，并在原净空和承重门控下复跑。[搬运参考的生成](../../../pipeline/agent3/stage2/contact_replay_policy.py#L82)实测机械限位通过，最小余量仅 0.0036°。实测躯干峰值 16.57°、20.35°、15.41°，前两段高于姿态参考，未达到完整质量验收。

4 mm 的垂直扰动在实际搬运中可测。在 157 个相同重采样源进度的控制行上，相对基线的实测指垫 Z 变化绝对值 P95 为 2.29 mm，杯心同为 2.29 mm。实际指垫的变化值对输入变化的 RMS 误差为 0.41 mm。这组读数来自本次绕行与手部扰动叠加变体。

[航点和分层误差](waypoint_ik_audit.json) · [物理判定](physics/verdict.json) · [移动摘要](physics/motion_summary.json) · [逐帧 trace](physics/multicontact_trace.npz)

**离线交付。** A5 HDF5 读回 74/74，文件包含本次合成手点和执行行映射。A6 在重置场景按同一驱动重放 13,257/13,257 子步，关节、杯姿和支撑冲量与原 trace 一致，双指接触子步 10,625 对 10,625。本例离线链完成验收，训练姿态、外部策略和实机另行判定。

[全局与顶视 GIF](physics/overview_and_overhead.gif) · [四视图](physics/four_views.mp4) · [头部](physics/robot_head.mp4) · [右腕](physics/robot_wrist.mp4) · [HDF5](a5a6/issued_drive_episode.hdf5) · [读回](a5a6/readback.json) · [独立回放比对](a5a6/agent6_comparison.json)

## 复现

在仓库根目录执行。从[单卡手册](../../../docs/agent3/SINGLE_GPU.md)设置 R1_PY 与 PINK_PYTHON。生成执行包时 R1 环境需能导入 Pinocchio。

```bash
ref=outputs/experiments/hand-input-cup-20261204
observed=outputs/experiments/bimanual-lookahead-20261203/hot3d-002075/official_hand_landmarks.npz
out=outputs/experiments/cup-waypoint-motion/rerun-01
"$R1_PY" pipeline/agent4/test/vary_cup_hand_motion.py "$ref/fixture" "$observed" "$out/fixture"
"$R1_PY" pipeline/agent3/test/checks/cup_r1_prepare.py "$out/fixture" "$out/package" \
  --hand-input "$out/fixture/hand_landmarks.npz"
"$R1_PY" pipeline/agent3/test/cup_tables/check_hand_input.py "$out/fixture/hand_landmarks.npz" \
  "$out/package" "$out/hand_mapping_check.json"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --record-issued-drives --config configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent4/test/check_cup_waypoint_motion.py "$ref" "$out" "$out/waypoint_ik_audit.json"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics"
"$R1_PY" pipeline/agent3/test/cup_tables/show_public_turn.py "$out/package" "$out/physics"
```

A5/A6 复用[手部输入基线的回放与导出命令](../hand-input-cup-20261204/REPORT.md#复现)，将 `out` 指向本次变体目录。


## Agent 6 直接读 HDF5 独立复跑

从已有指令 HDF5 恢复初态，按原有 250 Hz 时序重新执行 13,257 个子步。新证据 HDF5 的 74 项读回全部通过，关节与物体位姿的最大差值为 0，支撑冲量差值为 0，碰撞与双指接触记录一致。将首个关节驱动指令改动后，执行器在进入仿真前拒绝该文件。[执行摘要](a5a6/hdf5-direct-replay.json) · [复现命令](../../../docs/agent6/agent6_README.md#从已交付-hdf5-重发同一组控制指令)

## 2026-12-06 从 e2e1803 复跑 Agent 3–6

本轮暂停 Chairbottle。双桌杯保留独立的手、杯和桌面输入，用来查后半管线。手输入是世界系的 **431 行合成右手关键点**与杯子 6DoF 参考，场景资产另有可视网格、碰撞网格、0.09 kg 动态杯与两张桌的支撑几何。杯把出现在渲染，杯身碰撞体采用圆柱近似。两桌中心间距 **2.60 m**。从这批手关键点重新生成同一执行包，手输入和 pair 文件均与已发布基线逐字节相同。左臂驻停。HOT3D 双手标注提供扰动的时间变化。

- **Agent 3。** 生成 60 行进抓接近与 431 行手输入跟随。杯子实际抬升 **267.01 mm**，底盘净移 **1.100 m**、转向 **179.993°**。F456 承重授权，F467 实测开爪，F468 开始独立支撑，满 250 个物理子步，杯心位移范围 **0.0115 mm**。碰支撑、自碰和提前搬运各 **0 行**。
- **Agent 4。** 从双桌基线重生成两个绕行航点及搬运段峰值 4 mm 的扰动，物体系抓姿保持一致。实测先后通过两个航点，最近 XY 偏差 **4.03／3.95 mm**。桌面、杯子和背景的仿真画面使用测试夹具，环境重建的质量单独判断。
- **Agent 5。** 本次 HDF5 **74/74** 读回通过，保存新回合下发与实测、原始手观测及源行映射。
- **Agent 6。** 从重置物理场景重发本次 trace 的 **13,332** 个下发子步，杯姿、机器人状态和支撑冲量等于本次原始 trace，双指接触 **10,775 对 10,775**。同一回合的实测躯干峰值 **15.96°／20.21°／15.68°**，前两段超过记录中的 **12°／16°** 姿态验收参考，抓放成功和训练资格分开记录。
- 本次与历史回合使用同一手、同一 pair，物理结果有变化，旧版 F464 开爪，本次 F467 开爪。零差值结论限于重发本次已执行的指令。

[独立手点](fixture/hand_landmarks.npz) · [独立场景几何](fixture/geometry.json) · [本次全局与顶视 GIF](recheck-e2e1803/full-3456/physics/overview_and_overhead.gif) · [本次 HDF5](recheck-e2e1803/full-3456/a5a6/issued_drive_episode.hdf5) · [逐帧 CSV](recheck-e2e1803/full-3456/physics/contact_replay_frames.csv) · [独立重发比对](recheck-e2e1803/full-3456/a5a6/agent6_comparison.json)

### 其他原片的物理 GIF

以下 GIF 从 e2e1803 已复验的原片测试包物理 trace 渲染。左为仿真全局，右为 R1 实体机头。本批独立重新渲染 HOI4D，并对机头做物体像素核对。

- **HOT3D。** F263 实测开爪，独立放稳 **1.004 s**，保住 **44 个撤腕点**，机头 **27/27 个实测开爪行**能看到物体。 [GIF](recheck-e2e1803/dataset-gifs/hot3d-third-and-head.gif)
- **HOI4D。** F184 实测开爪，独立放稳 **1.000 s**，提前搬运拦截 **16 行**，未授权下发／实测为 **0／0**。三个实测开爪行中机头 **0/3** 看到纸盒，躯干姿态也未通过。 [GIF](recheck-e2e1803/dataset-gifs/hoi4d-third-and-head.gif) · [机头像素 CSV](recheck-e2e1803/dataset-gifs/hoi4d-head.csv)

[输入、回放与视频哈希核对](recheck-e2e1803/verified.json) · [完整复现脚本](recheck-e2e1803/reproduce.sh)。从项目根执行，设置带 SAPIEN 的 `R1_PY`、带 Pink 的 `PINK_PYTHON` 和可导入 Pinocchio 与 SAPIEN 的 `PIN_PY`；给脚本一个新的输出目录。

另从新导出的 HDF5 直接恢复场景并独立重发，确认执行器实际读取 HDF5。**13,332** 个子步的机器人关节位置与速度、杯位姿与速度、接触冲量和碰撞标志等 14 个数组，与本次 trace 指令重发数组逐元素一致。[HDF5 直接复跑回执](recheck-e2e1803/direct-hdf-final/replay_receipt.json) · [逐子步等值检查](recheck-e2e1803/direct-hdf-final/comparison.json)

## 2026-12-06 躯干撤腕 A/B 和远高桌联合变体

从 `1b7622b` 开始，Chairbottle 本轮暂停。A/B 冻结同一份右手关键点与 pair，沿用同一场景、Pink 首抓和 PhysX 配置。A 第 468 行开始下发越界的躯干解，实测随后越线。B 启用 `--keep-torso-on-withdrawal`，承重并实际开爪后保持刚落座时的躯干指令，右臂从上一控制周期连续求解，限制撤腕目标步长。50 mm 离台确认、40 mm 搬运保持、机械限位及 12°／16°／18° 姿态验收值均沿用。规划侧继续使用躯干软代价。本次未执行其他物体的回归。

| 回合 | 桌距／落桌高度 | 250 Hz 实测躯干三段峰值 | 底盘净移 | 承重授权／实测开爪／独立支撑开始 | 独立放稳 | HDF5 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2.60 m／0.72 m | 16.08°／20.26°／15.69° | 1.100 m | 456／467／468 | 前 1 s 杯心位移范围 0.011 mm | 74/74，13,332 子步 |
| B | 2.60 m／0.72 m | 11.15°／13.54°／15.69° | 1.100 m | 456／467／468 | 前 1 s 0.020 mm | 74/74，13,332 子步 |
| B 远高联合变体 | 3.20 m／0.80 m | 11.15°／13.54°／8.97° | 1.700 m | 493／507／508 | 前 1 s 0.002 mm | 74/74，13,475 子步 |

B 两例均保持双指夹稳后离台才允许搬运，碰支撑、自碰及提前搬运均为 0 行。两例从 HDF5 恢复初态后逐子步重发驱动，时间索引、机器人关节、杯位姿与速度、接触冲量和碰撞标志等 14 个数组与从本轮 trace 重发的结果完全相同。该结果是仿真指令重放验收。

| 回合 | 左第三人称、右机头 | 逐帧与回放 |
| --- | --- | --- |
| A | [GIF](recheck-e2e1803/full-3456/physics/third_and_head.gif) | [接触 CSV](recheck-e2e1803/full-3456/physics/contact_replay_frames.csv) · [机头像素 CSV](recheck-e2e1803/full-3456/physics/head_object_pixels.csv) |
| B | [GIF](posture-range-20261206/baseline/physics/third_and_head.gif) | [接触 CSV](posture-range-20261206/baseline/physics/contact_replay_frames.csv) · [机头像素 CSV](posture-range-20261206/baseline/physics/head_object_pixels.csv) · [HDF5](posture-range-20261206/baseline/a5a6/issued_drive_episode.hdf5) · [核验](posture-range-20261206/baseline/a5a6/verification.json) |
| B 远高 | [GIF](posture-range-20261206/far-high/physics/third_and_head.gif) | [接触 CSV](posture-range-20261206/far-high/physics/contact_replay_frames.csv) · [机头像素 CSV](posture-range-20261206/far-high/physics/head_object_pixels.csv) · [HDF5](posture-range-20261206/far-high/a5a6/issued_drive_episode.hdf5) · [核验](posture-range-20261206/far-high/a5a6/verification.json) |

### 输入、相机与交接

| 工序 | 实际输入 | 实际交付和接收方 |
| --- | --- | --- |
| Agent 1、2 的输入边界 | 本例用独立编写的杯和两桌资产以及世界系右手 3D 关键点，跳过 RAS 和手部检测。包含腕点、掌部关键点、拇指／食指、杯参考位姿和任务阶段。 | `geometry.json`、杯可视／碰撞网格、`hand_landmarks.npz`。右手进爪轴和闭合轴由手点构造。场景对象和动作共用 `cup_synthetic`。 |
| Agent 4 输入变体 | 移动后桌到 3.20 m 并升至 0.80 m，重算基于几何的手与杯路径，再用同一航点和时间扰动生成器。 | `fixture/geometry.json`、`fixture/hand_landmarks.npz`、`fixture/motion_variant.json`。真实 HOT3D 双手跨度只用于小幅时间扰动。生成后回到同一个 Agent 3 入口做物理验证。 |
| Agent 3 目标与接触 | `cup_r1_prepare.py --hand-input` 将指垫目标、底盘走廊和手给出的接触／释放意图装入同一源帧轴。本例接触窗来自合成任务标签。 | `paired_targets.npz`、`execution_seed.npz`、`agile_pair_manifest.json` 和几何资产。Stage 2 核对加载 pair 哈希，记录实测开爪、物体承重、撤腕和关节。 |
| Agent 3 相机 | 回放逐帧从物理 trace 读出 R1 实测关节和杯刚体位姿。机头挂在 URDF 的 `zed_link`，另有右腕相机与全局相机。 | `camera_poses.npz`、`robot_head.mp4`、`robot_wrist.mp4` 和全局视频。这里的机头是 R1 仿真相机，源相机有效行数为 0。 |
| Agent 5、6 | Agent 5 封装本次初态、下发、250 Hz 实测、接触与源手索引。Agent 6 从 HDF5 恢复相同初态，按原控制周期重新执行。 | `issued_drive_episode.hdf5`、读回 JSON、直接重放回执和逐帧 CSV。相机位姿和视频在本批作为同帧外置文件。 |

**机头取景验收未通过。** A、B 分别为 34/491 个控制行看到杯子，远高版为 34/521。三版实测开爪行的杯像素均为 0。B 和远高版开爪时杯心沿机头前向分别为 −86.4 mm 和 −36.5 mm，位于相机前向平面背侧。上述 GIF 右侧使用装在 R1 上的实际仿真光学相机，分割审计逐帧复核了挂载位姿。此前全局＋顶视 GIF 的右格是俯视。

原片路径另有相机输入接口。Stage 0 的 [`head_ik_reference`](../../../pipeline/agent3/stage0/stage0_spatial.py#L200) 使用注册后同源帧的世界 XY 位移与光轴 yaw/pitch，头部高度留给机器人 FK。Stage 2 可从 pair 中的 `head_reference_pose` 或通过 `--head-camera-track` 读取该参考。源相机仿真视角和 R1 机头各有自己的外参。本次双桌杯无同源相机指导，`--no-head-ik` 保留在冻结 A/B 中。下一轮可用物体在机头图像中的可见度联合筛选到站和释放姿态，验收仍须使用实体机头画面。

**双手跟随和物体交互分别在哪里。** 本例输入右手、右夹爪实际搬运，左臂驻停。另一个 HOT3D 002078 样本有左右手各自的官方 3D 点、有效掩膜和两条独立末端目标。左手前 12 帧缺有效观测。该样本的右手操作生成圆柱，左手参与双腕跟随，双夹爪共同承重尚无验收。 [双腕跟随 GIF](../observed-hand-object-20261204/bimanual-prepared-preview.gif) · [左右手输入和映射核对](../observed-hand-object-20261204/bimanual-dense-package-v2/mapping_audit.json) · [已有圆柱物理抓放 GIF](recheck-e2e1803/dataset-gifs/hot3d-third-and-head.gif)

[HOT3D 双腕逐帧对照](../observed-hand-object-20261204/neighbor-ik-ab/crosscheck.csv)对应 299 个 Stage 0 控制点，该次 B 的 FK 误差 P95 为右腕 0.099 mm／0.028°、左腕 0.104 mm／0.042°。这是无交互运动学对目标的误差。其[物理 B 回读](../observed-hand-object-20261204/neighbor-ik-ab/physics-b/evidence/verdict.json)记录右夹爪有 190 行双指接触，左夹爪为 0 行。

在仓库根目录运行下面的复现命令。环境变量 `R1_PY` 指向可导入 SAPIEN 的 Python，`PIN_PY` 可导入 Pinocchio 和 SAPIEN，`PINK_PYTHON` 可导入 Pink。两例可在同一张卡上先后运行。每次给新输出目录。

```bash
recipe=outputs/experiments/cup-waypoint-motion-20261204/posture-range-20261206
for mode in baseline far-high; do
  run=outputs/experiments/cup-waypoint-motion/rerun-${mode}
  bash "$recipe/reproduce.sh" "$run" "$mode"
  bash "$recipe/render_review.sh" "$run"
  "$R1_PY" "$recipe/check_replay.py" "$run"
done
```

## 2026-12-06 到站取景与双夹爪接触

从 `7a16fec` 开始固定双桌杯原距版的手、杯网格、场景和 pair。保持机械限位、12°／16°／18° 躯干验收，以及 50 mm 真实离台确认和 40 mm 载物保持门槛。本轮暂停 Chairbottle。

基线 F427–467 共 41 个下放及开爪行，机头杯像素 **0/41**。F467 的杯心在相机前向轴上为 −86.36 mm。只在下放时加现有的 release-frustum 目标，F427 后有 74/94 行看到杯子，F450 承重授权时 52 像素。没有测到开爪或独立放稳。这个对照说明需要在到站前协调底盘和躯干。 [基线像素](arrival-gaze-20261206/before-lowering.csv) · [仅下放视锥对照](arrival-gaze-20261206/release-frustum-only/verdict.json) · [像素回读](arrival-gaze-20261206/release-frustum-only/head_object_pixels.csv)

单手工位筛选保留闲置左臂在机身系的停放关节，联合比较 125 个放置端 XY/yaw 与机头躯干构型，40 个候选同时通过腕部可达、5° 筛选余量及视锥检查。物理候选在符合条件的集合中优先给三段躯干留下余量，选择世界 X **+87.5 mm**、Y 保持原值、yaw **−7.5°** 的工位。底盘站位和躯干参考都随原路线的平移里程平滑接入，保留原地转身的前缀。较早把整个搬运段一起调整的诊断在前桌发生 40 行左臂碰撞。新的工位与时序在整回合没有再产生这类碰撞。

| 验收 | 实测结果 |
| --- | --- |
| 原装机头 | F427–488 的 **62/62 行**有杯像素，最少 24 像素，F488 开爪也是 24 像素。开爪时杯心在画面外缘，露出部分杯身。 |
| 搬运、开爪 | 保住真实离台和 293 行搬运，碰支撑、自碰、提前搬运都是 0 行。F458 承重授权，F488 实测开爪，F489 实测撤腕净空。 |
| 躯干与落座 | 250 Hz 峰值 **11.15°／13.54°／16.29°**。片尾从实际状态继续推进，验证 250 个独立承重子步，首秒杯心位移范围 **0.0076 mm**。 |
| HDF5 | 原样例输入与物理配置绑定到工位回执，HDF5 **74/74** 读回通过，直接读 HDF5 重发 **14,100 子步**，与 trace 重发的 14 组数组逐元素相同。 |

逐 4 ms 复核发现，初次候选撤腕的右臂第二关节有一个子步超过 URDF 停止位约 0.00013°。最终版复用现有的撤腕跟随余量，在同一机械范围内留出执行余量。到实测开爪为止的 13,775 个子步与初次候选逐项相同。最终 250 Hz 旋转关节最小机械余量 **+0.00649°**。

本轮只在配置副本增加 `observe_released_tail`，开爪较晚时续采一秒。续采不添加任何源手观测。下放窗口由实测开始下放和实测开爪计数，相机分割 CSV 绑定当前 trace 哈希。 [工位回执](arrival-gaze-20261206/station.json) · [物理配置](arrival-gaze-20261206/config.json) · [第三人称＋机头 GIF](arrival-gaze-20261206/result/physics/third_and_head.gif) · [下放到开爪逐帧 CSV](arrival-gaze-20261206/result/lowering.csv) · [物理逐帧 CSV](arrival-gaze-20261206/result/physics/contact_replay_frames.csv) · [HDF5](arrival-gaze-20261206/result/a5a6/issued_drive_episode.hdf5) · [重放核验](arrival-gaze-20261206/result/a5a6/verification.json)

从项目根目录运行，设置 `R1_PY` 与 `PINK_PYTHON`，并传入新目录。

```bash
recipe=outputs/experiments/cup-waypoint-motion-20261204/arrival-gaze-20261206
bash "$recipe/reproduce.sh" outputs/experiments/cup-waypoint-motion/rerun-arrival-gaze
```

同轮的 [HOT3D 双夹爪验证](../observed-hand-object-20261204/REPORT.md#2026-12-06-hot3d-双夹爪接触)包含整段失败与同物体接触快照，以及逐子步冲量和机头／第三人称。
