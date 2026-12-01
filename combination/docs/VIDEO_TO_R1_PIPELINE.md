# Ego-Video-to-SIM 全流程编号与房间重建验收

更新于 2026-11-20，dgx56。整条流程分成两个大阶段。**A01–A04 从已有模型产物整理出可用的手、物体和房间。B05 用同一个输入合同运行 R1，其内部沿用 Stage 0–2。** RAS、InstaScene、EgoFound3R 各自已有的内部阶段编号属于上游文档。

```text
原片、相机时钟、已有模型产物或独立标注
    ├─ 房间与物体：RAS / 可替换的场景重建模块
    └─ 手部：EgoFound3R / 已有手部轨迹 / 独立 3D 标注
                       ↓
 A01 收输入 → A02 时空配准 → A03 手部平滑 → A04 场景仿真资产验收
                       ↓
 B05 R1：Stage 0 冻结重定向 → Stage 1 局部 HOI → Stage 2 全身执行和物理验收
```

## A · 输入准备与产物检查

| 编号 | 读取什么 | 我们执行的任务 | 交付与验收 |
|---|---|---|---|
| **A01 收输入** | 源 RGB、真实帧号和时间戳、相机内参/外参、场景模型、目标物体模型与轨迹、手模的输出。独立标注字段由清单注明来源 | 锁定视频、帧轴、数据类型、单位、导出版本和哈希。场景和手可以各自从缓存或上游导出进入 | 输入清单可复现；每帧的手侧、物体 ID 和有效性可追溯 |
| **A02 时空配准** | A01 的相机、手、房间、物体回投证据，以及允许用于配准的尺度锚 | 对齐源帧时间，确认旋转方向和尺度。在米制 Z-up 中把手、物体和支撑对到同一世界；登记坐标变换和不确定帧 | 变换、尺度来源、重力与留出帧回投误差；单位、镜像、取样区间失配必须可定位 |
| **A03 手部清理与第一遍平滑** | 同帧世界坐标的 EgoFound3R 手轨迹或同结构的参考输入 | 保留原始手腕和关节轨迹；排查跟踪跳帧和轴翻转，短缺口用位置插值及旋转 Slerp，仅在自由段做按源秒数定义的平滑，保护潜在接触和端点 | 原始与处理后两份轨迹、缺测掩码、首个异常帧、位置/角度改动、速度与接触候选时序。验处理后抖动下降且有效运动保留 |
| **A04 场景可仿真验收** | A02 登记的几何、目标物和支撑 | 为房间壳体、目标对象、桌椅等输出可分实例的视觉资产、碰撞代理和支撑 ID；记录由观察得到与生成补全的区域，用小刚体验证应承重的接触面 | 场景能载入 SAPIEN；主要支撑的法向、高度、净空和虚实对齐可复核；以碰撞和小落体试验检查支撑及穿模 |

A03 消费手模型的输出，仓库已有清理工具 `Real2SimGripper/scripts/large_range_track.py` 的 `clean_pose_sequence` 与 Stage 0 的冻结接口。模型输出原样保存；只有实测运行记录出现清理调用及参数，才计该轮做过 A03。A03 平滑手部观测；B05 Stage 0 固定机器人指垫参考，Stage 2 在允许区间对机器人执行轨迹重定时。

## B · R1 机器人任务

| 编号 | 我们执行的任务 | 验收 |
|---|---|---|
| **B05.0 / Stage 0** | 已配准并清理的手轨迹通过既有手到 R1 映射，冻结底盘参考、指垫 SE(3)、开合、物体和观测掩码 | 同帧 3D 映射、工具轴、手侧、FK 残差。冻结目标有独立身份 |
| **B05.1 / Stage 1** | 局部 HOI，生成有证据的抓取与放置窗、物体系抓姿、站位，合并成 pair | 窗外逐元素等于 Stage 0，窗和过渡区的位姿与速度连续，接触面、净空、站位可达 |
| **B05.2 / Stage 2** | 全身 IK 选连续可行解，底盘先停稳再交互，稳定搬运和自由段重定时，仿真实际运动 | pair 读入哈希一致，真双指夹稳再抬，滑移、扫掠碰撞和限位过关，承重才开爪并续跑验放稳 |

现有父仓入口 `combination/00_run_pipeline.py` 已消费 HaWoR 和 RAS 导出，含旧场景对齐、渲染和物理入口。当前五样本验收的执行脚本位于相邻的 `Real2SimGripper/examples/egoexplore/video_to_r1/run_pipeline.py`，已有上游导出、注册、Stage 0、pair 合并、物理与报告步骤。A01–B05 是跨仓交付编号。五条逐阶段证据与实际命令见 [R1 服务器验收报告](../../../Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round3/REPORT.md)。

## 真值输入和真值评分

| 测试 | 输入怎么选 | 用什么判断 |
|---|---|---|
| **A 前半链盲测** | 给各候选相同 RGB 与已知相机配置，或另开 RGB-D 组。允许共享的配准锚点在开跑前固定。目标布局、物体姿态、手 3D 真值留出 | 预测锁定后，用留出的深度/网格/姿态/手标注做评分。没有真值的字段只记有证据的尺度、重投影、支撑或覆盖检查 |
| **B 后半链独立测试** | 有独立标注的手、相机、物体、场景与支撑字段，直接走相同接口进入 B05。缺参考的字段沿用经核对的输入，标明混合来源 | 用真实仿真接触和 R1 实际状态验收。逐字段保证参考身份和覆盖。跑通后端只证明这份输入可以执行 |
| **A→B 端到端** | 替换回 A 的预测输入，保持同一个后端、时钟、资产条件及配置 | 分别比较首次失败出自场景、手部准备、映射、HOI、IK 或物理。三个结果独立登记 |

样本口径为 HOT3D 002078 用既有官方手、相机、目标标注，HOI4D 按项目实际接入逐项核对官方标注和代理几何。ep4 的现有右手 248 帧属于有观测行，需逐字段核实独立参考。456、Chairbottle 使用核实过的原片与测量证据，当前没有完整独立三维真值。历史 HOT3D 002088 的 GT/估计对拍属于 A03 诊断附件，当前交付以五样本的 B05 三维物理为主。

## 房间方案调研

本节汇总 Luna xhigh 的调研与作者原文核对，数字为论文报告值。

**优先对照项目的 RAS mainv3 与 SimRecon。** 两者要解决从真实采集重建可分物体的场景，更接近当前视频输入。InstaScene 评估预重建场景上的实例分解与补全。RGB-D 的 LiteReality-Agent 可作为有扫描输入时的房间资产对照。MASt3R-SLAM 可单独验证局部建图或跨工位相机定位。

| 方案 | 已公布输入与产物 | 论文数据及适用范围 |
|---|---|---|
| **本项目 RAS / ReplicateAnyScene** | 原论文从视频构建物体实例并装配三维场景。作者公开的是部分阶段；项目 fork 有 mainv3 和已有场景资产 | C3DR 表 1，实例 F1 **90.86**，PSNR **19.45 dB**；同表 SimRecon 为 **80.88** 和 **15.77 dB**，SimRecon 按评测提供类别。论文平均 **27 分钟/场**（RTX A6000）。这些是重建指标，机器人承重门槛由 A04 单测。[论文](https://arxiv.org/html/2604.10789v1#S4.T1) · [作者代码](https://github.com/xiac20/ReplicateAnyScene) · [项目 fork](https://github.com/ananansmall/Ego-centric-Video-to-Simulation) |
| **SimRecon** | 真实视频与语义输入，物体级生成后装入仿真。公开仓库提供 SGS 实现。其发布流程要求 COLMAP/HLOC 预处理和 2DGS，论文用 Rodin 生成资产，复现还需核对外部依赖及许可 | 作者表 1 同协议，20 条 ScanNet RGB 场景中 SimRecon F-Score **62.65**、PSNR **24.43**、21 分钟，InstaScene **49.69**、**22.35**、29 分钟。该表与 C3DR 是不同条件。[论文表 1](https://arxiv.org/html/2603.02133v1#S4.T1) · [代码](https://github.com/xiac20/SimRecon) |
| **InstaScene（IS 候选）** | 从已重建的 Gaussian 场景做实例分解、再补全；公开 README 提供 2DGS/实例分解步骤，in-situ generation 仍在待办。保留已出产的实例/网格作为可选 A01 输入 | LERF-Mask 三场景实例分割 mIoU **85.6%**，用于评价分解。在 SimRecon 表 1 的实现场景可作重建对照。碰撞体、尺度和承重另验。[论文](https://arxiv.org/html/2507.08416v2#S3.T1) · [代码发布状态](https://github.com/zju3dv/InstaScene) |
| **MASt3R-SLAM** | 单目 RGB → 相机轨迹和稠密几何。适合 A02 校准与地图对照；接触代理需在 A04 建立。代码许可 CC BY-NC-SA 4.0，模型许可另查 | 7-Scenes 平均 ATE **4.7 cm**（有标定）与 **6.6 cm**（无标定），是按论文协议带尺度对齐的相机定位指标，现场绝对尺度另测。[论文表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Murai_MASt3R-SLAM_Real-Time_Dense_SLAM_with_3D_Reconstruction_Priors_CVPR_2025_paper.pdf) · [代码](https://github.com/rmurai0610/MASt3R-SLAM) |
| **LiteReality-Agent / Open3D TSDF** | 有 RGB-D 时才放进同组。LiteReality-Agent 使用扫描包、RoomPlan 和生成服务，能输出家具、碰撞体与可动关节。Open3D 以 RGB-D 和相机姿态融合 TSDF，提供同帧测量的几何基线 | LiteReality-Agent 自有十场景，深度 MAE **10.50 cm**，支持近接触 **86/86**，检测到的家具相交对 **0**。这些分数对应其采集协议和物体集合。[论文表 3](https://arxiv.org/html/2610.01863v1#S4.T3) · [工具](https://github.com/LiteReality/LiteReality-Agent) · [Open3D TSDF](https://www.open3d.org/docs/release/tutorial/t_reconstruction_system/index.html) |
| **SceneScript / FunREC** | SceneScript 提供墙、门窗布局与包围盒，适合作为房间壳体的符号参考，运行时采用 Aria MPS 半稠密点云，代码和模型为 CC BY-NC；FunREC 需要 RGB-D 交互视频，可恢复可动部件和关节，项目页显示代码待发布 | SceneScript 的 ASE 布局 F1@5 cm，点云 **0.848**、lifted features **0.903**、image-only **0.661**，均值覆盖墙、门、窗。FunREC 为可动结构的阅读对照。[SceneScript 论文](https://arxiv.org/html/2403.13064#S5.T2) · [代码与许可](https://github.com/facebookresearch/scenescript) · [FunREC 项目](https://functionalscenes.github.io/) |

截至 2026-11-20，dgx56 父仓 `Ego-Video-to-SIM/.gitmodules` 的 RAS 指向 `ananansmall/Ego-centric-Video-to-Simulation`。父仓 `ReplicateAnyScene/` 是未初始化的目录，已运行的 mainv3 工作副本与产物在 R1 的 ep4 / Chairbottle 运行目录。检查父仓以及 dgx56 的 `3d_ws`、`mano_ws` 四层范围，未核实到 InstaScene checkout。IS 暂按 InstaScene 讨论，仍需核对实际 checkout 的仓库名和路径。旁边的 NVIDIA IsaacCapture 是采集组件。

### 如何在我们自己的输入上判定更好

在同一 RGB 视频、同一内参、预先固定的关键帧与独立参考上对比。RGB-D 候选独立分组。先用 ep4 单工位、Chairbottle 跨工位，再选一条有可复核整房间 RGB-D/网格的场景。分开报告全房间与 R1 实际操作区。每场用同一 SAPIEN 小测试检查资产，通过任务关键区的硬门槛后再比较外观和成本。

| 维度 | 报什么 |
|---|---|
| 相机、尺度、重力 | ATE / RPE，校准集之外的回投；绝对尺度误差百分比、重力夹角、跨工位漂移。自由 Sim(3) 对齐的分数额外注明；任务验收使用实际固定尺度 |
| 房间几何与覆盖 | 留出视角深度 MAE/P95、可见表面准确率与完整率、F1@2 cm 和 F1@5 cm。墙、地面、工位、操作物体分开。用可见区域做分母并披露不可见区域 |
| 实例与实物尺度 | 关键物体召回、重复 ID、三轴尺寸误差、对象位置/姿态误差、跨工位 ID 连续性。物体身份、实际承重面和扫掠区漏检阻断场景验收 |
| 支撑、碰撞与路线 | 支撑高度误差 P95、法向误差、底部悬空/穿透深度、碰撞代理相对视觉网格的偏差、底盘通道与进爪净空。关键接触面的误差预算来自本任务已知净空及测量精度，开跑前冻结。相同的重力落体/放置、导航走廊与刚体稳定性测试常设 |
| 外观与开销 | 留出帧 PSNR/SSIM/LPIPS，单场景墙钟、GPU 峰值、磁盘、人工修订时间、模型/资产许可和缺失组件 |

论文数字用于筛选候选，未在相同 dgx56 输入上比较时保持候选状态。A04 要求主要物体与支撑 ID 完整、任务路线与接触无禁碰、实际目标支撑有效；满足这些条件后看谁的几何误差、覆盖和成本更优。

## dgx56 当前输出

2026-11-21 的 Round 4 收尾已复核。五条有本轮 Stage 0 全段三维回放，456 与 ep4 有新的局部窗和物理执行，两条均未实际抬起物体。本轮两条 Stage 2 实际消费的 pair 仍绑定旧 Stage 0，HOT3D、HOI4D、Chairbottle 尚未完成本轮 Stage 1–2。完整抓放通过数仍为 0/5。

最新证据、视频与下一轮执行指令只在 [R1 五样本服务器报告](../../../Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round3/REPORT.md) 更新。后半须先用可核实的参考输入和同一条输入身份走通，再按 A→B 对照回接预测。整房间 A/B 按上方协议单独计分。
