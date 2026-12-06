# Agent 3 · 移动执行测试与交接

[如何运行与修改](../../../docs/agent3/agent3_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 同帧相机与双手轴

Chairbottle 用同一 pair 重跑原路线、相机朝向和相机侧站位三个 592 帧运动学对照。HOT3D 用官方双手核对源轴、SVD 目标轴和实际求解关节的 FK，再做初值单因素对照。两条均在运动学阶段保留，失败原因和下轮检验已写入[原实验报告](../../../outputs/experiments/mobile-iteration-20261203/REPORT.md#agent-3-同帧轴与相机站位复核)。

## 2026-12-03 · 同输入的移动操作迭代

在当前公共入口比较默认搬运和局部支撑几何搬运。先验指令与实测，再验物体对源路径和每次承重释放；新加的最近折线距离限制在每段搬运内。未完成木椅重抓的候选另存实验补丁。[本轮物理 A/B、动图、命令与失败记录](../../../outputs/experiments/mobile-iteration-20261203/REPORT.md)

## 从仓库根目录验证

~~~bash
source pipeline/portable_env.sh
PY="${R1_PY:?请设置为已安装项目物理依赖的 Python}"
bash pipeline/run_mobile_suite.sh check
"$PY" pipeline/agent3/test/checks/contact_merge_smoke.py
"$PY" pipeline/agent3/test/checks/stage2_contact_smoke.py
~~~

## 测试按阶段执行

主管线代码在相邻的 stage0、stage1、stage2 目录。本目录的 [checks](checks/) 存可重跑的检查，[delivery](delivery/README.md) 说明交付格式。本页按时间记运行与结论。大文件和同批逐帧证据继续保存在批次／样本目录，通过相对链接从此处进入。

| 阶段 | 问题和控制变量 | 运行后读什么 |
|---|---|---|
| 运动学预检、Stage 0 | 锁定原片、双手身份、尺度及坐标系；空载看原手映射和连续 IK。 | [轴与坐标检查](checks/stage0_kinematic_axes.py)，同帧的源参考、目标、IK，缺观测行单列。 |
| Stage 1 | 同一冻结参考，只改已确认接触窗内的物体系夹姿及开口。 | [合并检查](checks/contact_merge_smoke.py)，逐元素窗外差分、接触手、物体 ID、新 pair SHA。 |
| Stage 2 | A/A 固定输入与执行器重新规划并推进物理；A/B 每次登记一个变量。固定站位诊断用可选的 `--fixed-base`，移动回放用通常的全身规划。 | [分层误差](checks/compare_carry_layers.py)、工位事件、底盘／夹爪回读、瓶姿、独立承重秒数。A5 复核 episode、时钟与任务结果。 |

每次验收记录提交号与输入 SHA、命令、开始／结束时间和时区、实际用时、物理模拟秒数、首个偏差与判定。固定初态 A/A 量重复性；对原片的轨迹误差另列。脚本退出、视频解码、完整物理任务各自给结果。

### 2026-12-02 · 移动复现和固定底座对照

本轮代码只为 Stage 2 增加固定站位对照。从输入第一行读取站位，全身求解除去底盘三个变量，搬运再规划沿用固定站位，驱动目标与 PhysX 平面关节使用同一站位。该选项默认关闭。Chairbottle 移动 A/A 使用[原版本的复现命令](../../../outputs/experiments/chairbottle-episode-20261202/chairbottle/head-ab/reproduce.sh)，以历史物理回合为对照；HOI4D 使用同一固定底座开关测试接触窗前后两份包。

**实测结果（2026-12-02，UTC+8）。** Chairbottle 同输入复算完成，木椅／白椅两次开爪及木椅重抓复现。直接沿冻结路径搬运的单因素对照在 F38 被净空门控拦截。[时序、F97 误差、原因与命令](../../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md#2026-12-02--同输入独立复现和原路径对照)

HOI4D 的 A、B 只有登记的 18 行接触窗允许更改；窗外 251 行一致，初始实测关节、底盘与物体位置一致。两版使用相同的自动试抬选姿与闭环控制。B 在 23:01:59–23:03:55 执行（物理 19.356 s），A 在 23:03:56–23:05:57 执行（物理 19.520 s）。底盘实测相对固定站位的最大平移均为 0 mm、偏航均小于 0.000017°。两版都在源帧 F67 首次达到 50 mm、F184 实测开爪。A 的独立支撑为 1.004 s、位置跨度 0.0014 mm；B 为 1.064 s、3.940 mm。本例两版均完成抓放，接触窗修正版在独立支撑期间的位置跨度更大。首次环境预检缺 Pink，正式 A/B 共用已安装 Pink 的解释器。[输入差分与实测](../../../outputs/regression/five-intake-20261202/hoi4d/fixed-base-ab/comparison.json) · [两版 trace 与判定](../../../outputs/regression/five-intake-20261202/hoi4d/fixed-base-ab)

从仓根设置 R1_PY、PINK_PYTHON 后运行。A 恢复窗内原始重定向，B 保留冻结抓姿。两版使用同一筛选逻辑，其选出的实际抓姿可以不同。

~~~bash
source pipeline/portable_env.sh
export R1_PY PINK_PYTHON
run=$(mktemp -d)
"$R1_PY" pipeline/agent3/test/checks/prepare_fixed_contact_ab.py inputs/frozen/hoi4d/package "$run/inputs"
for v in B A; do
  "$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$run/inputs/$v/package" "$run/$v" \
    --fixed-base --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release \
    --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config configs/mobile/mobile_physics_gates.json
done
~~~

本次轻量回归包括接触窗合并、Stage 2 交接检查和 5 项公共入口单元测试，均通过。新一轮五样本完整物理回归安排在移动接回修正之后。

## 本次结果

五条冻结输入检查通过。HOT3D 002078 两窗重建的 pair 与基准 SHA-256 一致，窗与登记过渡之外 118 帧相等。物理 verdict 单列在本轮报告。 [实测证据](../../../outputs/portable-verification.HifBNQdI/REPORT.md)

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。

dgx59 的 R1 执行器读回同一份新 pair，150 帧、2,500 个物理子步完成。该次 HOT3D 右手双指接触为 0 帧，机器人碰支撑 46 帧，释放事件 0 个。目录交接已验，物理抓放失败；下一次从进抓取窗的指垫、物体和支撑相对位姿查起。[实际读包哈希](../../../outputs/portable-verification.HifBNQdI/hot3d-002078-150f.dgx59.YWpSGJQv/execution/physics/pair_handoff_check.json) · [物理 verdict](../../../outputs/portable-verification.HifBNQdI/hot3d-002078-150f.dgx59.YWpSGJQv/execution/physics/verdict.json)

脚本别名移除后在 dgx59 重新运行 HOT3D 002078。Stage 1 和物理执行均成功退出，执行包 SHA-256 与冻结基准一致。物理回放 150 帧、2500 子步，双指接触 0 帧，碰支撑 46 帧，释放事件 0 次。[运行日志](../../../outputs/experiments/link-cleanup.JiKHu1Rg/hot3d-002078/regression.log) · [判定](../../../outputs/experiments/link-cleanup.JiKHu1Rg/hot3d-002078/physics/verdict.json)。

公开发布版在 dgx59 从 GitHub 下载后完成五条冻结回放。三条离台、两条释放，放稳 0/5。HOT3D 的首次成片遇到共享存储 EBUSY，复用 trace 重试成片和报告成功。[发布验证](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)

在 dgx59 用 96484b7 加公共修复复跑五条，预检与回放均退出 0。四条通过离台，456 通过独立支撑 1.004 秒。其余释放、碰撞与跟随问题见[本轮前后对照](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

发布 9c824e5 后在 dgx59 验证公共落座和试抬延续策略，456 放稳及 HOT3D 离台得到复现。新批次的五条物理及逐帧证据、渲染复查和待验的开爪回读补丁见 [原回归 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

单侧已张开回读在 dgx59 先通过 Chairbottle 木椅段验收，再通过五条完整执行回归。Chairbottle 独立放稳 1.000 秒，456 保持 1.004 秒，HOT3D 保持离台。发布提交为 6e3ff59。 [批次、逐帧与视频](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md#单侧开爪修正的五样本回归)

6e3ff59 的后续五样本验证中，Chairbottle 木椅 F224 真实重抓、F231 跨过 50 mm 并搬运到白椅，白椅连续承重仍未通过。456 保留放稳，HOT3D 保留离台。技术原因、五条视频和逐帧证据见 [原回归报告](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md#6e3ff59-放稳后重抓与失败分层)。

## 2026-12-01 实测落座续跑回归

五样本视频、逐帧证据和复现命令见[原批次 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。ep4 的承重释放与独立放稳通过。Chairbottle 木椅放稳退化，实验代码与证据留在对应批次，主管线保留通过木椅放稳和重抓的实现。

## 2026-12-01 从实测末态续跑落座

五条从同一入口回归，原片段下发和物理读回逐行一致。Chairbottle 保住木椅放稳与重抓，白椅新增承重后开爪与独立放稳；ep4 进入实际台面后放稳。完整证据和复现命令见[原批次 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01 公共抓取试抬回归

冻结五样本从同一配置串行通过运行和成片。456、Chairbottle、ep4 的实测 trace 与保留版逐字节一致，HOT3D 和 HOI4D 共用短试抬并完成承重释放。HOT3D 撤腕仍有五帧腕相机连杆碰支撑。[完整证据和命令](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)

[Chairbottle 工位搜索、绕行与头部可见性验收](../../../outputs/experiments/station-search-20261201.ZffjAC/REPORT.md)

[标注输入、Stage 1 两模式与已加载 pair 复核](../../../outputs/experiments/station-search-20261201.ZffjAC/REPORT.md#标注输入复核)。

## 2026-12-01 HOT3D 接触窗对照与原片回投

严格窗和带过渡的两份真实执行包均通过物理离台、搬运、承重开爪和一秒独立支撑。躯干验收另列。Chairbottle 同源原片上的 RAS 掩膜提示瓶姿或注册仍有偏差；ARCTIC 双手序列用于独立核验标注。[逐帧实测、视频和复现命令](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md)

2026-12-01，dgx59 五条实测均离台，四条在指定支撑独立放稳满 1 s。ep4 在 F827 获得授权，片尾未测到开爪。[搬运三模式视频、逐帧证据和复现命令](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md)


## 2026-12-01 Stage0.0 target, IK and jaw-axis check

Reusable check: pipeline/agent3/test/checks/stage0_kinematic_axes.py

Run from the repository root:

    /home/linzhengan/miniconda3/envs/embodiedgen/bin/python pipeline/agent3/test/checks/stage0_kinematic_axes.py --self-check
    /home/linzhengan/miniconda3/envs/embodiedgen/bin/python pipeline/agent3/test/checks/stage0_kinematic_axes.py --source outputs/experiments/registered-handoff-20261201.IRuyCNkY/regression/final-code/five.xm30zcK3 --out outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five

The self-check passed its signed/unordered-axis, package-hash mismatch and source-frame mismatch checks. The five-case run passed the package identity and FK-versus-prior consistency gate over 1,621 frames. No physics steps, Stage 1 or Stage 2 ran. In 456, six consecutive frames (129–134) preferred swapped physical pad endpoints and seven frames (128–134) had a lower local-X half-turn orientation candidate. This compares the frozen Stage0.0 retargeted target to its saved IK FK; source-hand identity, physical side and source-camera/global registration remain unverified.

Per-frame matrices, error summaries and input identities are in the [kinematic axes output](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five/stage0_kinematic_axes_REPORT.md).

### HOT3D 002078 · 同一输入分开验手轨迹与物理执行

测试目标是定位冻结手轨迹、搬运重定时、下发和实测之间的偏差。按源帧核对已加载的包，按规划器登记的动作进度另算实测物体偏差。后者只在有进度的源片执行行统计。新版 trace 另列暂态右手任务目标到下发 FK 的距离，历史缺字段记 NaN。先以公开冻结包复跑，再只改释放后的轨迹接回；同一物体、场景、控制器、开爪与承重判据。历史仿真包的手来自 HOT3D 官方 MANO，002088 的 ViDiHand2 短片属于 Agent 2。来源见[冻结场景说明](../../../inputs/frozen/hot3d/package/geometry.source.json)。

**实测（2026-12-02 23:56 至 12-03 00:18，UTC+8）。** 002078 的加载包 SHA 以 54ac6b0b 开头，右手取自官方 MANO 的关节，物体为罐子 obj_000012。复算指垫时需包含沿进爪轴 36.89 mm 的工具偏移；150 行与存档的源指垫相符。另从 clip-002078.tar 读取 150 个同帧官方物体 6DoF，用 F0 的单一刚体变换对齐到冻结坐标，后续帧位置最大残差低于 0.000001 mm；两路罐中心相对起点最远均为 0.806745 m。该检验覆盖物体米制轨迹，独立双手识别准确率仍未测。支撑为近似台面，质量采用名义值。原片展示为原生鱼眼，仿真头部使用机器人相机；本次 Stage 0 配准相机观测为 0 行。不能把两个像素位置之差当作米制误差。

| 同一冻结输入 | 原执行 | 场景几何修正，片尾续验 |
|---|---:|---:|
| 搬运比较区间 F42–117，罐中心相对同帧冻结目标 P95 | 233.65 mm | 143.06 mm |
| F85 罐中心相对同帧冻结目标 | 247.32 mm | 47.17 mm |
| F149 实测指垫相对冻结指垫 | 847.21 mm | 725.94 mm |
| 机器人碰支撑帧；撤离后机器人碰罐记录 | 5；0 | 0；0 |
| 承重授权／实测开爪 | F120／F125 | F121／F139 |
| 连续独立承重 | 1.000 s | 1.000 s，其中使用片尾续跑 |

Stage 0 空载运动学位置 P95 4.92 mm、姿态 P95 22.95°，角度仍需改善。原物理执行 F149 的冻结目标到暂态任务目标约 844.6 mm、任务目标到下发 FK 约 0.1 mm、下发到实测约 3.3 mm。大误差已经进入执行目标。场景几何开关同时影响落座参考、局部搬运净空等，本次只能归因到这组处理。不开续验时修正版也在 F139 开爪，片尾观测不足 1 s；开启后持续同一场景 15 行。前 150 行的实测和下发是否一致由下述复核记录说明。五条历史 trace 的新诊断列均可计算，缺失的真实任务目标保留 NaN。

**撤腕尝试的去留。** 旧开关实际激活 0 行。修正状态判断后，单独启用逐步方向检查的候选在 F127 开始改变运动；与基线 F0–126 的 95 组逐行数组相同。它降低了 F149 指垫偏差，但释放后再碰罐、未能放稳。与场景几何修正合用时虽最终独立承重 1 s，F143 仍有腕相机连杆碰物。保留提交与实验数据供追溯，主管线撤回本次撤腕修改。下一次在 Agent 3 的检查里用实测撤离姿态、两个指节和腕相机碰撞体，对空手到原轨迹的候选接回做全段扫掠校核，并验证同初态下的独立承重、撤离后零再接触及跟随误差，再决定是否进入公共入口。[各版本判定与首个再接触](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/variants.json)

[原执行四视图](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/baseline/source_and_sim.mp4) · [几何修正四视图](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/local-support/source_and_sim.mp4) · [机器人头部](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/local-support/robot_head.mp4) · [右腕](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/local-support/robot_wrist.mp4) · [来源及分层实测](../../../outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203/local-support/layers.csv)

从仓根执行，R1_PY 指向 SAPIEN 环境、PINK_PYTHON 指向已安装 Pink 的解释器。共享 50/40 mm 净空和离台门控沿用已有配置。正式比较的基线使用 mobile_physics_gates.json，未传 scene-geometry-correction。选中对照的配置只增加 observe_released_tail。

~~~bash
source pipeline/portable_env.sh
export PINK_PYTHON OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=inputs/frozen/hot3d
d=outputs/regression/five-intake-20261202/hot3d/stage2-ab-20261203
run=$(mktemp -d)
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$f/package" "$run/physics" --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --scene-geometry-correction --config "$d/local-support/config.json"
"$R1_PY" pipeline/agent3/test/checks/compare_carry_layers.py "$f/package/paired_targets.npz" "$run/physics/multicontact_trace.npz" "$run/layers.csv"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$f/package" "$run/physics" --source "$f/hot3d_002078_214camera.mp4" --stage0 "$f/stage0_trace.npz"
~~~

**最终代码复验。** 撤回实验改动后的公共执行器重新运行上述命令，165 行 trace 和 verdict 与交付的几何修正版逐字节一致。比较续跑开关时，原片范围内 150 行的全机器人实测关节、底盘目标、手臂指令、实测罐姿与指垫、双指接触子步数、物理子步数均逐元素一致。交付四视图、头部、右腕均已逐帧解码。修正版仍有 143 mm 的搬运 P95 和 726 mm 的末帧撤腕偏差，保留为物理对照；五样本本轮只做分层检查回归，其余四条未重新推进物理。

### HOT3D 002078 · Stage 0 双手与源相机方向

已发布的物理对照使用原生 214-1 鱼眼 RGB，画面侧转。此次预览独立读取同一 150 个源帧。用每帧 Project Aria FISHEYE624 标定反投到 512 像素针孔画面，再顺时针旋转 90°；主点和世界相机外参一起变换。验证同一个罐中心在转正前后的投影等价，同时逐帧核对官方物姿与冻结 pair。原生像素空间、展示相机空间和 R1 世界分别记录。该操作只改变观测展示。Stage 0 双手测试以同帧官方左右 MANO 为输入，右手的已登记接触窗保留，左手按有效观测参加运动学跟随。

### HOT3D 002078 双手映射

**来源核对。** 本片 150 帧是官方 HOT3D MANO，两手均有 150 个 3D 姿态；按 RGB 214-1 的 modeled visibility，右 150 帧、左 138 帧参加运动学预检。冻结物体使用同一只罐的 6DoF。旧构建器将 HOT3D 20 点当成另一种关节顺序，取 0/4/8；对应拇指尖、小指尖和食指根部。按官方名称取腕/拇指尖/食指尖应为 5/0/1。上节的「复算吻合」只验证旧数据可复现。修正三点后，和旧的未做接触修正的右手源目标相比，指垫位置差 P95 54.57 mm、旋转差 P95 120.49°。冻结世界由抓取种子、竖直轴与持物朝向登记，本次沿用同一变换以隔离手部映射。[旧取点及配准](../../../examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/build_hot3d_pair.py#L130) · [官方关节命名](https://github.com/facebookresearch/hot3d/blob/main/hot3d/data_loaders/hand_common.py)

**方法核对。** 子仓基线在手腕到两指中点的方向上构造 X 轴，再正交化开合轴；父仓 `compute_analytical_gripper_pose` 用带左右手符号的开合轴和进爪轴做加权 SVD，返回夹爪根位姿和双指行程。两者都要转换到同一个 R1 指垫中心。此处 SVD 不估房间尺度。本次没有重跑 Agent 1、2，没有给 002078 使用 002088 的 ViDiHand2 缓存。接触窗仍须用对应样本和物体的证据，双手运动学可回放并不证明双手夹稳。[父仓函数](https://github.com/ananansmall/Ego-Video-to-SIM/blob/9b21986358f980b7b5461de0e437bde6648458cd/combination/trajectory_optimization/data_loader.py#L422-L476) · [子仓函数](../stage2/large_range_track.py#L1719) · [本次对照入口](checks/hot3d_bimanual.py)

**A · 正确关节，子仓原求轴。** 共 150 帧。右手目标到 FK 的位置/姿态 P95 为 12.02 mm / 29.98°；左手 138 个有效帧为 31.13 mm / 109.10°。左手 F114 姿态误差达 112.00°。原生鱼眼依同帧标定去畸变、顺时针转 90°，RGB、主点、外参和关节投影一起变换。视频源栏蓝为左手、绿为右手；机器人机身使用朝向任务的预览相机，此次 IK 未加源相机朝向约束。可移植入口重建的 24 个 trace 数组逐元素一致；独立重跑的 150 行 FK CSV 哈希一致。[正向双手四视图](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/stage0_0_replay_gt_upright.mp4) · [头部](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/stage0_0_head.mp4) · [右腕](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/stage0_0_wrist.mp4) · [逐帧 FK](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/stage0_0_frame_errors.csv)

复现时进入子仓根目录，载入 R1 安装环境。B 使用上文所链提交的父仓，以及其中 `data_loader` 的 Python 依赖；在独立 Python 进程生成目标，物理环境不共享父仓的 SAPIEN 模块初始化。A 与 B 都保留原始 package 和原片哈希。测试入口仅在新的运行目录生成供运动学查看的 package、双手 trace 和方法记录。

~~~bash
source pipeline/portable_env.sh
f=inputs/frozen/hot3d
d=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203
run=$(mktemp -d)
python pipeline/agent3/test/checks/hot3d_bimanual.py "$f" "$d/official_landmarks.npz" "$run/A"
python pipeline/agent3/test/checks/hot3d_bimanual.py "$f" "$d/official_landmarks.npz" "$run/B" --ego2sim "$EGO_VIDEO_TO_SIM"
for arm_map in A B; do
  python pipeline/agent3/stage0/stage0_render.py --stage 0 --whole-body --ik-preflight \
    --trace "$run/$arm_map/dual_stage0_trace.npz" --package "$run/$arm_map/package" \
    --video "$f/hot3d_002078_214camera.mp4" --out "$run/$arm_map/render"
done
# 使用 Project Aria 与 ffmpeg 的环境，从授权原片生成转正的 RGB、双手叠加及相机 NPZ
python pipeline/agent3/test/checks/hot3d_upright.py "$HOT3D_CLIP_TAR" "$f/package" "$run/upright" --world-landmarks "$d/official_landmarks.npz"
~~~

**B · 实际调用父仓加权 SVD，全身 IK 与 A 相同。** 采用上文父仓提交的 `trajectory_optimization/data_loader.py`，SHA-256 为 `9966a7b83a98b6ab1c0cc78239cd8eb0af732a330ffabb43ca8d3d5f629da685`；其 `grasp_hawor.py` 调用此函数。该版本父仓的 `04_physics_simulation.py` 还有不同的求轴实现，应按函数和提交登记。两版双手目标的中心位置最大差低于 0.000001 mm；逐元素核对开口、可见掩膜、源帧、物姿、参考底盘相同。底盘和关节是 IK 求解变量，解可以随目标朝向改变。双臂在同一运动学预检中求解，左侧进入 `secondary_tgt`，缺测行跳过左手观测。

| 同源 F0–149，有效观测帧的 P95 | A · 原求轴 | B · 父仓 SVD |
|---|---:|---:|
| 右手源拇食方向与目标开合轴的有向夹角 | 54.92° | 1.83° |
| 左手同项，按左指编号取反号 | 56.19° | 1.86° |
| 右手目标到机器人 FK，位置／姿态 | 12.02 mm／29.98° | 5.39 mm／13.08° |
| 左手目标到机器人 FK，位置／姿态 | 31.13 mm／109.10° | 80.80 mm／94.87° |

源手到目标的开合轴明显改善。B 的左臂在 F110 距离目标 112.16 mm，最大姿态误差在 F12，为 114.47°。同一位置与开口下，左侧 FK 的退化发生在目标给出之后，不能用它反推 ViDiHand2 的误差，也不宜据此缩放场景。下一项固定 B 的双手目标和机械约束，用同一站位比较左臂单独 IK 和双臂联合 IK，再检查同一姿态的可达站位、左右关节限位余量。当前两版均只执行了运动学预检。Stage 1 要将确认窗与新目标合并，Stage 2 要用新 pair 实测接触、离台、承重和释放，才能评估换映射对抓放的影响。[B 正向原片与全身四视图](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/stage0_0_replay_gt_upright.mp4) · [B 机身](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/stage0_0_head.mp4) · [B 右腕](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/stage0_0_wrist.mp4) · [B 逐帧 FK](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/parent-svd/stage0_0_frame_errors.csv) · [双手源轴对照 CSV](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/opening_axis_ab.csv) · [正向 RGB 与官方关节叠加](../../../outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_two_hands_upright.mp4)

供展示的四视图保留公共渲染的三维画面，按同一源帧将左侧原片换为校准转正的版本。查看复现的 A/B 时可用下列命令合成相同布局，保留渲染器原有的底部观测状态带。

~~~bash
for arm_map in A B; do
  ffmpeg -i "$run/$arm_map/render/stage0_0_replay.mp4" -i "$d/official_two_hands_upright.mp4" \
    -filter_complex "[1:v]scale=360:360,pad=640:360:140:0,crop=640:318:0:0[panel];[0:v][panel]overlay=0:180:shortest=1[v]" \
    -map "[v]" -an -c:v libx264 -pix_fmt yuv420p "$run/$arm_map/upright_replay.mp4"
done
~~~

## 视野与交互分开验收

HOI4D 有搬运可见且放稳的对照，HOT3D 有只在视锥外纠偏后成功释放的对照。全程注视负例也留在同一批次。这里登记方法入口，逐项数字、媒体和回执统一在[本轮报告](../../../outputs/experiments/agent4-1-20261203/REPORT.md#station-view)。原始成功回放和原默认配置继续作为复验基准。
