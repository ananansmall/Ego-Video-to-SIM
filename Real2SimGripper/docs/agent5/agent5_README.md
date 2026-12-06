# Agent 5 · Episode 交付与外部评测

核对一条 Episode 的状态、时间轴和媒体，再做外部评测。 [运行命令](#从仓根核对一条完整回合) · [阶段职责与交接](../plan/deepplan/agent5_robotwin_eval.md)

## 调用效果与验收

### 通过示例 · HDF5 读回和机头解码

HOT3D 488 行 HDF5 通过 96 项读回，从文件内解码实际安装的机头视频。 [原证据](../../outputs/experiments/observed-hand-object-20261204/release-transport-gates-20261205/hot3d/candidate/readback.json)

![Agent 5 通过示例 · HDF5 读回和机头解码](../../outputs/showcase/agents/agent5/success.gif)

### 失败或拒收示例 · 视频时轴错一行被拒收

在合成视频检查端注入 66.67 ms 后按预期拒收。GIF 的机头画面是同次原数据，判定来自时轴负例。 [原证据](../../outputs/regression/five-intake-20261202/hot3d/episode/negative-pts-one-row.json)

![Agent 5 失败或拒收示例 · 视频时轴错一行被拒收](../../outputs/showcase/agents/agent5/failure.gif)

[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

## 到哪里看验收结果

[成功](../../pipeline/agent5/test/success/README.md) · [失败与拒收](../../pipeline/agent5/test/failure/README.md)。同一回放按具体指标分别登记。原视频、HDF5 和逐帧证据保留在原批次。

从 Agent 3 基线或 Agent 4 变体各接收一次完整执行。桌面到木椅、重抓到白椅属于同一回合，用一个 HDF5 保存。消费者同时需要来源 trace、事件、视频及身份清单。[移动导出器](../../pipeline/agent3/stage2/export_mobile_episode.py) · [读回检查](../../pipeline/agent5/test/robotwin/check_mobile_episode.py)

## 从仓根核对一条完整回合

~~~bash
ep=outputs/experiments/chairbottle-episode-20261202/chairbottle
"${R1_PY:-python3}" pipeline/agent5/test/robotwin/check_mobile_episode.py "$ep/episode.hdf5"
~~~

这条冻结基线的预期为 98 项通过、0 项失败、637 行，其中 592 行对应原片、45 行是末态续跑。检查使用同目录的 evidence 和四条视频逐项比对。读者可以核对发令与实测、左右臂有效位、释放后撤离、相机时轴及文件哈希。此 HDF5 对应本目录的历史基线；新物理变体有各自的 trace，须另行导出。[原 HDF5 与实测边界](../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

## 交给执行 Agent

> 选一条有相机、trace、加载 pair SHA 和两次交互事件的实际回合。先复核上述基线，再导出新回合并在新批次按控制时钟检查关节顺序、单位、双臂任务有效位、底盘命令及实测位姿、相机、物体、承重及实测开爪。写清可直接读回的字段、按执行行采样的字段和缺失的子步指令。只有恢复初态后按保存的控制命令和时序完成两次放置，才填写“指令重放通过”。RoboTwin 需要实际可调用的策略、任务资产和官方运行环境；具备条件后，冻结任务、策略和种子，在另一栏报真实尝试数、成功数及失败阶段。

[导出与独立评测命令、HDF5 字段和所需资产](../plan/deepplan/agent5_robotwin_eval.md) · [交付给 Agent 6 的观测约定](../agent6/agent6_README.md)

验双臂下发可直接运行下面的例子。六列左臂指令和左指驱动开口分开保存；查看 `validity/left_arm_action`、`validity/left_finger_action`、`validity/left_pad_pose` 即可区分哪些行有实测来源。要从原记录重新导出，运行公共发布自检。[单臂和双臂验收、数据和视频](../../outputs/experiments/mobile-iteration-20261203/REPORT.md)

~~~bash
ep=outputs/experiments/scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode
"${R1_PY:-python3}" pipeline/agent5/test/robotwin/check_mobile_episode.py "$ep/episode.hdf5"
~~~

Agent 4 改了放置目标时，导出器须使用派生的 `paired_targets.npz`、该次执行的 trace、相机和视频。读回成功表示文件与回放证据一致。训练资格按该次执行的滑移、落点、碰撞和姿态另审。HOI4D +25 mm 保留了同一派生 pair 的对照，可用 [Agent 4.1 报告](../../outputs/experiments/agent4-1-20261203/REPORT.md) 定位对应 HDF5、媒体和命令。

针对还没有注册原片相机的派生回放，使用 [prepare_derived_episode.py](../../pipeline/agent5/prepare_derived_episode.py) 校验父示范、派生 pair、执行 trace 和媒体，再导出同一回合的 HDF5。输入参数可用 `python pipeline/agent5/prepare_derived_episode.py --help` 查看。导出目录可以放在新建的临时目录；带原片相机外参的回合仍走原公共导出流程。[对照、运行命令与独立回读](../../outputs/experiments/agent4-1-20261203/REPORT.md#agent3456-followup)

对只改变控制、保持原输入包的回放，给同一装配工具传 `--frozen-parent` 和 `--parent-package`。它逐文件比较原回执里的几何、种子和 pair，并核对 Stage 0 与原片，再从新回放导出状态。新回执用 `frozen_replay` 标识。只有经过 Agent 4 生成的变体才传 `--variant-package`。

## HDF5 回放与 LeRobot 训练导出

保留两种现行 HDF5 profile。移动观测由 `export_mobile_episode.py` 按执行行保存实测状态、动作、相机外参、物体和事件，视频用同批媒体清单关联。`r1-public-issued-drive-v1` 由 [issued_drive_episode.py](../../pipeline/agent5/test/robotwin/issued_drive_episode.py) 保存初始状态、逐物理子步实际下发的驱动、时钟及独立复跑对照。连同同一 pair、场景几何及其资源交付给 Agent 6。只有执行行观测的旧 HDF5 仍可读回，逐子步命令缺失时报告“无法重发原指令”。

LeRobotDataset v3 用于训练。首个导出以已通过物理和 HDF5 回放的回合为输入，新增一个数值可读回的固定采样率视图，保留以下对应关系：

| LeRobot 特征 | 来源 |
|---|---|
| `observation.state` | 同一时刻实测双臂、躯干、头部、双夹爪、底盘状态。关节顺序与单位来自 episode 元数据。 |
| `action` | 按训练时钟采样实际下发动作，以元数据明确关节位置、夹爪开口及底盘指令所用的控制方式。原 250 Hz 驱动保留在回放 HDF5。 |
| `observation.images.*` | 同一执行回合的头相机和右腕等原始相机观测。四视图是诊断视频。 |
| 回合与同步清单 | 同一抓放链为一个 episode。保存原回合与派生条件、物体 ID、每条训练记录所用物理子步和相机帧索引，有效观测缺失按有效位或明确拒收。 |

用官方 `LeRobotDataset` 按回合读回，逐字段核对首帧、接触、释放、末帧及相机时间偏差。当前步骤保留为计划，双腕移动 episode 的 LeRobot 数值往返仍待验证。 [LeRobotDataset v3 官方格式](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)

### 合并交付为一个 HDF5

`issued_drive_episode.py attach OBSERVATIONS.hdf5 DRIVES.hdf5 EPISODE.hdf5` 按 pair、物理 trace 与公共时钟校验两个输入。合并文件根目录保留观测结构，`/issued_drives` 含同一次执行的初态和子步下发，Agent 6 可直接读取。交付时把总览 MP4 与合并文件放在同一回合目录，并关联冻结场景。机头和右腕视频已嵌在观测组内。[HOT3D 合并与重放命令](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#整段合成视频与单文件回合)

新导出的移动观测 HDF5 含 `timeline/carry_reference_source_frames` 与 `validity/carry_reference`。这两列用于按实际搬运动作进度比较，`timeline/source_time_frames` 继续用于原片同步。旧回合可照常读回。
