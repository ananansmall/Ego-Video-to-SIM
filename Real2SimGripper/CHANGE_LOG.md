# Change Log


## 2026-12-04 · 到站前联合预选支撑工位

新增校核真实机头和双腕坐标的联合 XY／航向筛选，以及绑定 pair、场景、机器人和配置的站位收据。R1 持物阶段平滑接入选中的工位和躯干软参考。HOT3D 对照放稳 1.064 秒，开爪时圆柱进入机头画面。记录剩余遮挡及一次撤腕关节微超，保留 B 与 D 的视频和逐帧证据。[原批次报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#到站前联合选位对照--b-与-d)

## 2026-12-04 · HOT3D 撤腕连续性与机头视锥实测

同一冻结 pair 增加连续撤腕／回接和稳定下放的机头视锥两个可独立切换的选项。B 将关键下发步长从 17.32 mm 降至 8.75 mm，保留 1.004 秒放稳。C 只开启机头代价后 65／65 释放行看到圆柱且放稳 1 秒，视野居中与关节验收仍待解决。逐行核对四层腕点误差、步长、相机分割和物理事件，发布三版媒体及复现说明。[原批次报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#撤腕连续性与机头-ab)



## 2026-12-04 · HOT3D 002078 的 Agent 2–6 仿真复验

重建双手输入并核对冻结 pair，SAPIEN 从相同输入复现 6,965 个子步及 1 秒独立放稳。新增 Agent 4 实测释放姿态的支撑扰动检查，0／+20 mm 保留和撤掉支撑共四项通过，错配收据被拒。新 HDF5 观测 96/96、指令 74/74，直接恢复初态重放的 13 组测量逐元素相同。交付四视图、机头和右腕及下一轮撤腕／视野计划。[原批次报告](outputs/experiments/observed-hand-object-20261204/REPORT.md)

## 2026-12-04 · 第一视角人体先验的独立 A/B

新增 Agent 2 CPU 腕点审计与夹具，自同源且已注册的双手按实际帧号比较可选人体估计，分开报告预测间分歧和独立真值误差。补齐计划入口、相机计划和 Agent 2 使用说明。既有交接与新夹具 8 项、收据 4 项通过。真实人体模型与物理对照待执行。[计划](docs/plan/egocentric_body_ab.md) · [测试](pipeline/agent2/test/REPORT.md#可选人体先验--2026-12-04)



## 2026-12-04 · 米制尺度、夹爪适配与相机交接

Agent 1 锚定米制场景，Agent 2 注册双手及接触，Agent 3 负责 R1 局部适配和相机软约束。修复 Stage 0 尺度在 Stage 1 到 Stage 2 的传递，以及读取外部相机时遗漏平移缩放的问题。验证 1.5 倍场景、已绑定相机、旧包系数、错误世界拒绝和同帧投影；冻结 HOT3D E 仍通过 96 项读回。[职责与实跑计划](docs/plan/camera_mobile_sim.md#尺度与相机联合对齐)


## 2026-12-04 · 双腕和支撑改动合跑

HOT3D E 合跑两项改善，左腕 P95 15.99 mm / 9.39°，圆柱同进度位置 P95 48.90 mm，撤腕后独立承重 1.000 秒。合成完整视频，交付合并 HDF5，96 项观测、74 项指令读回通过，6,965 个子步独立复跑一致。继续追踪撤腕回接和机头释物取景。[合跑证据](outputs/experiments/observed-hand-object-20261204/REPORT.md#两项改善合跑-e)


## 2026-12-04 · 同站位的左腕补解与局部支撑净空

Stage 2 增加同一底盘和躯干下的可选自由左腕补解。HOT3D C 左腕位置 P95 降到 16.80 mm，D 按现有支撑几何选持物高度，同进度物体误差降到 50.19 mm。两条均保留物理抓放和独立支撑。D 的统一 HDF5 已读回并直接复跑，释放阶段实测机头覆盖缺口已记入失败分类。[结果与复现](outputs/experiments/observed-hand-object-20261204/REPORT.md#物理执行的两项独立重跑)


## 2026-12-04 · HOT3D 整段对照与合并回合

测试渲染入口将预检、物理、机头和右腕合成 643 帧完整视频。Agent 5 增加观测加驱动的同回合合并与跨回合拒收。Agent 6 直接重放合并 HDF5，6,715 个子步的 13 组对照数组逐元素一致。更新 Agent 5/6 使用说明和交付计划。[视频、HDF5 与验证证据](outputs/experiments/observed-hand-object-20261204/REPORT.md#整段合成视频与单文件回合)


## 2026-12-04 · 冻结 HOT3D 双腕连续 IK 与物理回放

同一 299 点输入完成逆向初值和正向限步求解。Stage 2 接受按 pair 和 trace 校验的双腕初值，处理重定时底盘参考的步长越界，修复撤腕回接与站位目标混用。B 实测夹起、搬运、承重后开爪、撤腕并独立支撑 1.004 秒。同一 episode 观测读回 94/94，指令读回 74/74，从 HDF5 直接重放 6,715 个子步。整段原片保真与机械关节余量仍列为未通过。[原批次报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#双腕连续性复验与-agent-36-交接)


## 2026-12-04 · Agent 5/6 的 HDF5 驱动交接

Agent 6 可直接读取交付的指令 HDF5，在同一场景恢复初态并重发实际驱动。受控改动命令后的负例在仿真启动前被拒绝。双桌杯独立重放 13,257 个子步，74 项 HDF5 读回通过，关节、杯姿和接触一致。说明补充 Agent 3–6 的输入输出与 LeRobot 训练导出计划。[复现与证据](outputs/experiments/cup-waypoint-motion-20261204/REPORT.md#agent-6-直接读-hdf5-独立复跑)

## 2026-12-04 · HOT3D 双腕映射、时间细分和撤腕保护

新增同一世界系的双手完整位姿、时间细分及分轴预检。保留圆柱和原帧锚点。Stage 0 两手预备和时间细分均有实测运动学对照，完整姿态门槛还有未通过项。添加按物理独立支撑时间和有界步长保护回接的可选路径，已通过单元检查。[原回合报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#双手与时间细分)

## 2026-12-04 · 从真实右手轨迹生成交互刚体

新增 HOT3D 002078 的手部输入、圆柱代理与状态回读实验。首抓对照保持源手数据和场景，按指间距验证网格尺寸的敏感性。完整物理回放达到夹起、搬运和承重开爪，撤腕时发生支撑碰撞并掉落。保留逐帧的物体、手部与机械执行证据。[结果和复现](outputs/experiments/observed-hand-object-20261204/REPORT.md)。

## 2026-12-04 · 双桌杯的途中航点和手部观测扰动

在 Agent 4 测试目录加手部输入变体生成器和分层跟随检查。基线与变体沿用公共 R1，新增两处实测航点、搬运时的 4 mm 手部观测扰动、重采样源进度核验。试验保留 IK 的逐行分母、躯干偏差，以及后桌承重开爪和一秒放稳证据。HDF5 读回 74/74，同指令重放一致。[测试记录和复现命令](outputs/experiments/cup-waypoint-motion-20261204/REPORT.md)。

## 2026-12-04 · 双桌杯的 3D 手部输入

增加由合成手部关键点生成夹爪目标的测试入口，追踪原手帧和新增关节接近行。公共 R1 实测完成取杯、转身、搬运、承重开爪和放稳一秒，HDF5 读回及同指令回放通过。躯干姿态参考超限已单列。[输入、实测和复现](outputs/experiments/hand-input-cup-20261204/REPORT.md)。

## 2026-12-03 · 按 Agent 签收测试结果

Agent 3–6 的 test/success 与 test/failure 保存分项判定和原证据链接。四份使用说明链接到对应分类。[验收计划](docs/plan/agent_acceptance.md)列出下一次对照的输入、交付条件与尚缺证据。原批次报告更正了跨运行投影误差对应的行号。

验证覆盖变体来源、放置事件、机头可见性和八份 HDF5 的独立回读，每份 94/94。此次核对复用已有物理记录。

## 2026-12-03 · Agent 3–6 的站位、机头与回合读回

Agent 3 对照固定底盘、全程注视、仅搬运注视和视锥外纠偏。Agent 4.1 的生成器和测试分别归入子模块；Agent 5 逐文件验原包或派生包，Agent 6 从同次 HDF5 与分割回放检验目标可见性。公共发布自检已随目录迁移。HOI4D 与 HOT3D 的物理结果、命令、回合和视频统一登记在[原批次报告](outputs/experiments/agent4-1-20261203/REPORT.md#station-view)。

## 2026-12-03 · 搬运滑移、落座连续 IK 与回合交付

Agent 3 新增可选的搬运夹紧反馈和实测关节热启动的落座 IK。Agent 4.1 用同一条 HOI4D 原片验证三个落点，Agent 5 导出带可核对来源的 HDF5，Agent 6 独立重算相机安装位姿并核查目标可见性。HOT3D 独立原片验证了承重、开爪、撤腕和额外 1 秒放稳。两条原片的躯干参考均未全程通过。实测数据、负例和可复现命令见[同批次报告](outputs/experiments/agent4-1-20261203/REPORT.md#agent3456-followup)。

## 2026-12-03 · 承载时的指爪反馈和相机坐标复核

Agent 3 增加可选的持物滑移反馈；闭爪范围沿用注册抓姿。Agent 4.1 独立计算锁站期间实测漂移，保留被拦截的计划计数。Agent 6 可从 Agent 5 的同一 HDF5 独立重算机头与右腕的名义外参。

## 2026-12-03 · Agent 4.1 单片示范扩量

新增支撑局部落点生成、独立支撑预筛和完整回放对照。3 条原视频、3 个原布局对照、6 个非零变体；2 个纸盒变体完成放稳，严格验收后新增训练回合 0 条。保留派生 pair、实测 trace、视频和失败阶段。[方法与复现命令](docs/agent4/a4_1/README.md) · [逐项结果](outputs/experiments/agent4-1-20261203/REPORT.md)

## 2026-12-03 · 双手首见、落座站位及桌面评测

HOT3D 002078 用官方双手和尺度对比单站、双站、首见前预备三种运动学轨迹，保留了关节余量、自碰、逐帧误差和挂载相机视频。首见前预备显著改善了 F12 左手，放置端的姿态仍未达到准入值。增加一条 002075 官方双手取放数据供后续使用。桌面 7 复现原动作、驻点、摩擦对照与额外 1 秒续跑。修正桌面 HDF5 导出及单手物理审核中的两个运行错误，重新验了 HOI4D 物理和 episode。[原报告](outputs/experiments/mobile-iteration-20261203/REPORT.md#hot3d-002078-双臂预规划与可独立评测的数据)


## 2026-12-03 · 双手尺度、R1 双臂指令与回合回读

Agent 3 的同帧检查分开报告掌宽、开口、两手间距和各臂 FK 残差。物理执行器记录实际下发的左指命令，移动 episode 接受右臂或双臂执行，保留逐行缺失标志。发布自检新增 HOT3D 历史双臂回合的重建和读回。同一对双手目标的两帧可达性检查区分静态可达、从上一帧能否连续接入及两臂相互影响。实测范围与抓取失败均记入[原报告](outputs/experiments/mobile-iteration-20261203/REPORT.md)。

## 2026-12-03 · Agent 2 数据交接与独立真值

原片入口逐级核对原生双手、接触、RAS 世界注册、Stage 0 指垫和窗口锚点。续跑保留同一来源。独立参考可检查共同继承的尺度或平移偏差。HOT3D 002088 复核了官方标注下的 48 帧左右手，世界系注册停在缺少本段输入。修复读取历史 BF16 接触张量与依哈希恢复原片的兼容性。[原报告、逐帧结果和命令](pipeline/agent2/test/REPORT.md#hot3d-002088--逐级交接复核)

## 2026-12-03 · Agent 3 相机与夹爪同帧检查

全身运动学预检接通可选相机任务，使用已注册相对 XY 与光轴，Z 由 R1 运动学决定。增加双臂夹爪和机头 FK 的逐帧位姿导出，支持使用相同输入定位映射与执行误差。登记 Chairbottle 与 HOT3D 的同帧视频和失败对照；晋级检查核对每个有效左手目标与双侧姿态，运动学渲染标题标出相机模式。补充已存物理机头的四宫格和同帧投影验证。

## 2026-12-03 · 发布版六个 Agent 的入口与交接

根 README、安装说明、管线总览和当前计划已对齐六份使用页。补 A4–6 的换位、episode 和相机命令；A1–3 的使用页增加可直接接手的任务，修正 A1 指向未发布报告的链接。test 与 outputs 说明区分发布检查和新执行。跨 Agent 入口 `test/pipeline/run_release_smoke.sh` 复用各模块检查；`test_published_mobile_replays.py` 使用原三组对照的读回实现核对发布资产。CPU 依赖独立列出，Git 忽略 README 创建的发布环境。另验证了单条 trace 哈希登记错误会被检出。新建 Python 3.10 venv 只安装这些依赖后，六组检查全部通过。[检查项目、计数与覆盖范围](outputs/regression/release-20261203/REPORT.md)


## 2026-12-03 · HOT3D 官方轨迹与物理执行复核

给 A3 分层测试增加按动作进度对齐的罐中心误差、暂态任务目标到下发的误差。保留几何修正的 HOT3D 物理对照、视频与复现命令，撤回出现释放后再碰物的撤腕候选。[原报告](pipeline/agent3/test/REPORT.md)

## 2026-12-02 · 移动复现与固定站位对照

明确 A3 至 A6 的验收分工；Stage 2 支持通过可选参数锁住输入指定的底盘站位，同时锁定 IK 底盘变量和仿真平面关节。默认移动执行沿用原配置。[测试流程和结果](pipeline/agent3/test/REPORT.md)

## 2026-12-02 · 核对抓手身份与耳机盒尺度

从两份历史回放核对主抓手，比较耳机盒单独放大与场景、目标同步缩放时的闭合轴偏距。[同批记录](outputs/regression/five-intake-20261202/REPORT.md)

## 2026-12-02 · Agent 3 五样本执行分层验收

沿用冻结包，在同一物理行比较重定向、活动目标、下发关节 FK 与仿真夹爪的位置及朝向。补齐 ep4 未缓存相对位姿时的读回，发布五条逐帧表和 Chairbottle 三帧执行示意图。[批次报告](outputs/regression/five-intake-20261202/REPORT.md)

## 2026-12-02 · 区分 AGILE 源盒姿与执行盒姿

更正 456 的生产源版本。Stage 0 可按原片与对象身份接收经哈希复核的稀疏物体观测，缺帧保留缺测。新增三路同帧回投、闭合轴与源盒碰撞凸包几何检查。[实测证据](outputs/regression/five-intake-20261202/REPORT.md)

## 2026-12-02 · 456 稀疏手观测的夹爪朝向

加入保持观测锚点的两种旋转对照。三版都保留同一份冻结 pair，用全身 IK 逐帧比较。相机系插值改善了 F120–135 的跟随，姿态与动力学仍分别验收。[逐帧结果和视频](outputs/regression/five-intake-20261202/REPORT.md)

## 2026-12-02 · 用五条真实操作物体验支撑

Agent 1 的落体检查复用 R1 建场材料、动态物体和静态支撑，从每个工位的同一姿态对照保留与移开支撑。默认机器人场景仍带地面。[运行说明](docs/agent1/agent1_README.md) · [五条验收](outputs/regression/five-intake-20261202/REPORT.md)

## 2026-12-02 · 五样本运动学与历史回合导出

发布五条冻结轨迹的同进度运动学视频与 CSV。Agent 5 对缺少源相机注册的真实历史回合保留缺测，并核对每帧媒体 PTS 与执行行。详见[同批结果](outputs/regression/five-intake-20261202/REPORT.md)。

## 2026-12-02 · 五样本逐条输入验收

Agent 5 的 HDF5 读回按工位关联开爪和撤腕，防止后续工位填补上一次缺失的事件。只读输入检查逐条报告结果；运行阶段继续要求所有输入有效。安装手册和[六个 Agent 的交付计划](docs/plan/delivery.md)同步说明复核与产物位置。

## 2026-12-02 · 前期桌面仿真回放依据

在[后续计划](docs/plan/deepplan/README.md)补入父仓的场景初始化、相机外参与目标选择代码，核对 7 号桌面短程图例的物理事件和底盘行程。

## 2026-12-02 · 完整 episode 与同初态回放蓝图

补齐控制周期、信号语义、场景恢复、逐阶段失败诊断和变体来源要求，核对 Chairbottle 已有字段，更新 Agent 4–6 计划入口。[蓝图](docs/plan/deepplan/README.md)

## 2026-12-02 · Chairbottle 头部光轴与搬运误差 A/B

核对真实光轴、瓶体实例像素、实际下发和物理回读。保留 A，发布未通过的相机监督 B 的完整视频、逐帧证据和隔离复现命令。[报告](outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

## 2026-12-02 · Chairbottle 的连续移动 episode

新增 Agent 3 连续回放导出、Agent 5 读回检查和一个真实运行的证据包。637 行包括 45 行片尾续跑，保留右臂命令、双臂实测、底盘、承重、开爪和相机缺测。[报告和复现](outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

## 2026-12-02 · 六个 Agent 的交接与 episode 读回

将 7 号的 HDF5 写入移到公共目录，补齐物理时间、执行 trace 与冻结包身份。Agent 5 按执行行检查动作、底盘、指垫、物体、接触和相机。7 号 113 行读回通过，保留原诊断标签。总览、数据格式、计划与已测结果均链接到同一实例。[代码与样本](docs/plan/deepplan/agent5_robotwin_eval.md)

## [2026-12-01] HOT3D 释放后尾段续验

**类型**: 新增（验证产物）  
**影响范围**: outputs/experiments/annotated-ab-20261201.ApsxqF/hot3d/

### 修改内容
- 为 strict 与 corridor 分别运行 observe_released_tail 续验；新增尾段输出位于各自 tail-run 目录。
- 更新 tail-prefix-comparison.json，沿 95 个每帧字段各自的时间轴比较 150 行原前缀，并把静态字段和 released_rest_records 汇总项分开记录。

### 验证结果
- 两个 public physics pipeline 结果均 physics_pipeline_exit=0；外层 shell rc 未单独捕获。
- 两版原150行逐字段完全相同（equal_nan=true，数值 max abs diff=0）；各追加15行没有重抓、双指接触或碰撞。
- Strict 静置验证 1.064s；corridor 1.000s；两版 3 个指定 MP4 均完整解码165帧。
- 未修改生产代码；README 与 docs/ 无需同步。

## 2026-12-01 HOT3D 释放后的物理观测

在 Agent 3 公共物理入口增加可选的已释放末态观测。默认沿用历史回放长度，打开后在原场景中延长最多约一秒。两份 HOT3D 002078 pair 各运行开关对照；严格窗与带过渡的 pair 分别测得连续独立支撑 1.664 秒与 2.336 秒。Chairbottle 与 ARCTIC 的输入诊断单列。验收记录（历史路径 `outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md`）


## [2026-12-01] HOT3D / HOI4D 标注源核验

**类型**: 新增（验证产物）  
**影响范围**: outputs/experiments/station-search-20261201.ZffjAC/annotated-input-audit.json

### 修改内容
- 记录 HOT3D 002078 原始 clip tar 的 150 帧官方物体位姿、右手 MANO 与 214-1 相机字段；以首帧单一刚体世界对齐逐帧核对冻结物体位姿。
- 记录 HOT3D 模型字节哈希、MANO/相机窗口文件形状，以及支撑几何属于本地模拟代理。
- 记录 HOI4D 深度拟合盒代理尺寸、两个 observed 物体锚点与 267 个 filled 帧，以及原生注释缺项。

### 验证结果
- bash pipeline/run_mobile_suite.sh check：rc=0，5 个样本几何文件与 SHA-256 校验通过。
- python3 pipeline/agent3/test/checks/check_suite_geometry.py：rc=0。
- HOT3D 源到冻结矩阵最大绝对元素误差 6.67e-16；HOT3D 两个资产副本哈希相同；HOI4D 碰撞盒与源深度尺寸最大差 5.75e-9 m。
- 未改生产代码；README 与 docs/ 无需同步。

## [2026-12-01] 四样本渲染回归与 Chairbottle 站位预览复核

**类型**: 新增（验证产物）  
**影响范围**: `outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/other-renders/`、`final-stance/`

### 修改内容
- 历史记录 `outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/other-renders/results.json`：记录 456、ep4、hot3d、hoi4d 的原 compose 命令、rc、trace/verdict 来源及视频路径与解码信息。
- `other-renders/{456,ep4,hot3d,hoi4d}/`：生成四个标准渲染视频，并链接对应既有 `multicontact_trace.npz` 与 `verdict.json`；另存每样本命令和日志。
- `final-stance-manifest.json` 与 `final-stance/verification.json`：保存 Chairbottle 单样本配置副本与 CSV/视频核验结果。
- `final-stance/chairbottle/`：保存 public preflight 结果、CSV、metrics 和 replay/wrist/head 视频。

### 验证结果
- 四样本渲染顺序执行于 dgx59 GPU 4，所有命令 rc=0；`robot_head.mp4`、`robot_wrist.mp4`、`four_views.mp4`、`source_and_sim.mp4` 全部解码通过。相机字段缺省的四个样本未生成 registered-camera 视图；physics 未重跑。
- Chairbottle public `--phase preflight --plan-camera-stance` rc=0；候选 `base_fk`、头部角和 proxy clearance 与此前预览逐行一致，`base_ref` 与输入 package 路径逐行一致。没有运行 physics。
- 未修改 renderer 或其他生产代码；README/API 文档无需同步。

## [2026-12-01] Chairbottle 接触工位与转场预检

- Agent 3 在 `pipeline/agent3/stage0/station_search.py` 按复核窗和支撑 ID 搜索工位，以 R1 的关节、机身净空和头部视野检验站位与工位间路线。
- 公共预检 `stage0_render.py` 接入选项，头相机与物理渲染使用同一视场，逐帧输出目标可见像素。`pipeline/agent3/test/checks/check_contact_stations.py` 验证交互窗底盘保持、统计误差与净空。
- 同步 Agent 3 使用说明。592 帧预检，已验证 3 个工位、4 个接触窗。物理结论与复现命令见批次报告（历史路径 `outputs/experiments/station-search-20261201.ZffjAC/REPORT.md`）。

## [2026-12-01] 标注物体、冻结输入与执行验收

公共冻结套件校验 geometry 引用的资产和 SHA，五条清单共 17 个资产项。新增替换碰撞网格负例与 HOT3D 原生相机回投检查；公共视频入口支持显式仅合并接触窗。同步根 README、Agent 1/3 使用说明、移动工作流与交接文档。五样本输入检查、负例、HOT3D 150 帧回投和两次 Stage 1 复现结果见批次报告（历史路径 `outputs/experiments/station-search-20261201.ZffjAC/REPORT.md#标注输入复核`）。

## 2026-12-01 HOT3D 搬运路径与下放时序

**类型** 修改公共抓姿筛选、可选搬运几何修正和轨迹审计。涉及 `pipeline/agent3/stage2/{replay_multicontact,contact_replay_policy,audit_contact_replay}.py`。

source 与 reference 共用物理试抬；新增任务目标到下发 FK 的分层记录。在已有几何修正开关下按局部支撑净空生成搬运轨迹，并按实测网格运动分配对齐和下放时长。补充高低支撑扫掠的回归检查，同步 Agent 3 使用说明与三路交接文档。HOT3D 同一首抓从搬运到桌面独立支撑 2.204 s，落点误差 7.785 mm。批次、逐帧证据及命令（历史路径 `outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md#hot3d-搬运路径复测`）

## [2026-12-01] 澄清移动抓放主管线与搬运对照

在 docs/workflow/agent_handoffs.md 和现有批次 REPORT.md 记录搬运默认值、复现参数、HOT3D 原片显示方向与头部 IK 状态。根据执行器、三份清单、解码元数据及渲染代码核对，加入主管线思维导图。

## [2026-12-01] 复核 Stage 0 前交接、两个 IK 与 HOT3D 原片转正

更新 agent_handoffs.md 和批次 REPORT.md，核对冻结输入的平滑标记、接触窗、Pink 帧和本次调度范围。交付十张思维导图及直立观看素材。

## [2026-12-01] HOT3D 002078 三模式对照源面板转正

**类型**: 新增（复核产物）  
**影响范围**: outputs/experiments/annotated-ab-20261201.ApsxqF/mode-review/、本机 outputs/ras-r1-mobile/annotated-ab-20261201/mode-review/

### 修改内容
- hot3d-three-modes-upright.mp4：仅将原四格左上 HOT3D RGB 显示区替换为原生 1408×1408 帧的顺时针 90° 画面；固定相机的三个模拟面板及面板布局均从原片保留，标签遮挡保留。
- hot3d-three-modes-upright-F090.png：保存与校正视频第 90 帧完全一致的 PNG 静帧。
- 远端原 hot3d-three-modes.mp4 从本机原素材恢复，SHA-256 与改动前一致；未改 render_modes.py 或其他原证据。

### 验证结果
- 新视频 1120×858、15 fps、165 帧、11.0 秒，完整解码通过；PNG 与解码后的 F090 帧逐像素相同。
- F090 可见源图区域与顺时针旋转参考的 MAE 为 3.73，与逆时针参考为 59.26；未改面板经重新编码后 PSNR 为 39.04–39.27 dB。
- HOT3D Aria RGB 原图 150 帧按既有帧索引映射，之后保持最后一帧；原视频共 165 帧。2D 像素点用 (u', v') = (H-1-v, u) 变换，掩码同向旋转；3D 数据与模拟未重算或变换。
- 未使用 GPU；README.md 与 docs/ 无需同步。

## [2026-12-01] 复核无接触运动学的验收范围

原批次 REPORT.md 增补五条预检的姿态与位置门、456 冻结输入的相邻帧旋转角，以及预检与执行包之间的交接范围。比对预检 trace 哈希，复算 F127→F128 目标转角并读取 F132 FK 误差。


## [2026-12-01] Stage0.0 kinematic jaw-axis diagnostic

**Type**: New diagnostic
**Scope**: pipeline/agent3/test/checks and outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five

### Changes
- Added stage0_kinematic_axes.py to compare all five saved Stage0.0 IK rows with frozen trace targets and physical R1 pad collision geometry.
- Wrote per-frame pose, axis, pad-order, frame-flip and approach-path metrics; case summaries; input hashes; and a result report.

### Verification
- CLI self-check passed signed/unordered-axis math and rejected temporary bad-package-hash and source-frame-mismatch cases.
- Five-case Stage0.0 run passed package hash and FK-versus-prior recovery checks for 1,621 rows at 0.001 mm/deg tolerances.
- No physics steps, Stage 1, Stage 2 or production configuration changes.

## [2026-12-01] Gate fresh Stage0.0→Stage1→Stage2 handoffs

**Type**: Safety fix and targeted verification
**Scope**: pipeline/validate_mobile_suite.py, test/pipeline/test_validate_mobile_suite_handoff.py, and isolated HOI4D evidence under outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/handoff/

- --phase both now blocks historical package fallback unless the caller explicitly selects --regression-replay; historical executions record historical_regression_replay.
- Promotion checks bind residual P95/max, exact Stage0 trace frame coverage, approved station and initial joint receipt hashes, Stage1 native identities, and the Stage2 seed/trajectory chain. Stage2 may preserve the Stage1 pair hash when its identity chain is valid.
- Targeted tests pass. HOI4D Stage0.0 passed the existing numeric gate, but Stage1 contact geometry aligned 0/10 confirmed rows, so no Stage2 or physics run was made.

## 2026-12-01 · 源码发布与历史归档交付

根 README、SOURCE_RELEASE.md 和 docs/plan 对齐了桌面两个并列目录、1 GiB 归档分卷及 GitHub 的发布范围。独立克隆 6e2a434 实跑桌面 7，9 个冻结输入哈希一致，113 帧、941 次物理步进，末 15 帧漂移 3.801 mm。

补齐正式 inputs，加入逐文件 SHA-256、数据署名、工作流文档的目录图。五样本共同入口需额外提供 ep4 原片。

补齐成功案例所引用的原始物理审计、负例、续跑判定、456 trace 与复现命令，以及历史 IK Agent 源码包。7 号成功页补充复现经验。

2026-12-02：增加独立恢复 README，列明五样本输入、成功版本、模型与历史分卷的用途及核验顺序。

## 2026-12-02 离线恢复说明

- 补充浅克隆来源 Git bundle 的恢复步骤。在 dgx59 /tmp 恢复到 f96a5f6，移出 archive 并补入 ep4 原片后，五样本输入和 SHA-256 检查全部通过。

## 2026-12-02 按需恢复权重

- 更新恢复 README 和权重清单，核对 ViDiHand2 模型占用与官方下载入口。正式归档交付保留实验结果与复现文件。

## 2026-12-02 新服务器安装说明

- 新增 docs/INSTALL.md，更新根 README 的运行路径及解释器选择。
- 新机器完整依赖安装尚待验证。

## 2026-12-02 · 子模块使用文档

补充场景、双手与 HOI、R1 执行三份配置和调用手册，链接到相关实现、输入和验收产物。

## 2026-12-02 · 首次运行、结果阅读与后续验收

- README 按首次部署、桌面回放、五样本冻结回归和新片接入说明命令及预期结果。
- docs/plan/阶段验收与后续计划.md 区分部署、冻结基线、新目标、原片配准和完整移动抓放，链接真实阻塞。
- 更新 outputs/README.md、inputs/README.md 和桌面 7 的使用说明，使用仓内相对路径及当次产物。
- Agent 3 使用说明纠正 both 与 physics 的区别。入口检查覆盖桌面 7 的 9 项冻结输入与五样本命令；公开源树缺少单独恢复的 ep4 原片时，五样本 check 如预期中止。

## 2026-12-02 · 最少环境快速测试

- README、docs/INSTALL.md 与 docs/agent3/SINGLE_GPU.md 按任务区分系统 Python、R1 和按需启动的 Pink，给出命令、代码入口、证据与实测边界。
- pipeline/run_mobile_suite.sh 的 check 默认选择 python3；pipeline/validate_mobile_suite.py 仅在读取运动学批准轨迹时导入 NumPy。执行与验收标准沿用原实现。
- 验证：禁用 site-packages 核对随仓四条，完整清单定位 ep4 缺片；4 项交接测试通过。同一 R1 环境完成桌面 7 真实回放和 HOT3D 单窗合并，数值见安装手册。

## 2026-12-02 · 当前执行计划与历史基线

- docs/plan/README.md 汇总当前优先级、三个 Agent 的交接、五条样本的下一步与交付要求。项目首页链接到主计划。既有计划、报告、恢复说明和验证材料保留原路径与内容。

## 2026-12-02 · 相机与全身移动仿真计划

- 主计划新增相机适配与移动操作专题，核对 R1 URDF、已发布求解选项和 Chairbottle 原生相机观测，列出后续规划、物理对照与验收依据。

## 2026-12-02 · 移动操作验收任务书

- 主计划链接到 docs/plan/agent_acceptance.md。新增按现有证据给分的分模块评分、五种可派发任务、运行命令与报告格式。

## 2026-12-02 · Agent 4–6 后续研究与验收计划

- [deepplan 总览](docs/plan/deepplan/README.md)及三份任务书分别说明仿真随机化、RoboTwin 评测、Sim2Real 的研究依据、接口、实验设计和执行 prompt。主计划保留原有任务并增加入口。
- 发布前核对当前五样本入口及固定上游的评测参数；当前发布工作副本缺 ep4 原片，文档给出补齐方式。本次为文档更新。

## 2026-12-02 · 桌面 7 号物理增强示例

- 冻结回放支持可选的物体碰撞摩擦倍率，记录 PhysX 形状实测参数。新增 7 号单种子、成对物理回放测试及示例说明，输出写到独立实验批次。

## 2026-12-02 · Agent 4–6 分级验收

- 加入三组桌面 7 摩擦对照、可重算的逐帧证据、可选离线抬升高度评分和边界回归。补充 RoboTwin 固定上游调度验证、R1 相机名义运动学测试与实机数据缺口，更新 deepplan 评测页。
- 在 agent456 分支核对 Agent 1–3 的接口通过与任务通过条件，修正数据契约的历史输出路径、过期实现链接和 456 双手覆盖率表述；增加全流程交付说明与代码入口。
- 新增轻量接口回归，先复现无符号帧序倒退被接受，再改为相邻值比较。2 项输入测试、4 项既有交接测试、2 项桌面离线评分测试通过；R1 相机检查与保存的 JSON 逐字节一致。未重跑 Agent 1–3 模型推理或整段物理。

## 2026-12-02 · 对齐 Agent 4–6 计划与已验证入口

在 deepplan 首页列出现有实现、实测和待交付项；Agent 5 分列调度与正式计分命令，Agent 6 指向仓内实测脚本。重新核验两种官方药瓶调度配置。

## 2026-12-03 · Agent 3 双手映射来源与复验

- 在原计划对齐 Agent 1–6 的输入、证据和下一项验收。RoboTwin 独立评测与自建移动回合分别记录。
- Agent 3 测试入口加入 HOT3D 20 点语义、双手源观测、校准转正及可选父仓加权 SVD。正式执行器与上游模型沿用冻结版本。
- 保存 002078 正向四视图、头部、右腕和逐帧证据。原求轴的便携重跑与初次双手验收 150 行 CSV 哈希相同。
- 增补父仓 SVD 实跑的 150 帧双手四视图、机身、右腕、每帧有向轴误差及 FK；保留右手改善与左手位置退化的结果。订正 Stage 0 冻结器和求轴函数文档对输入映射的描述。

## 2026-12-03 · R1 视频展示与 Agent 4 对照

- 将 file-015 原片夹爪回投、7 号完整桌面、Chairbottle 两次放置及五样本素材集中到现有 examples/README.md。逐段标出源样本、相机、速度与对应物理结果。
- 增补 7 号同轨迹光照 A/B 和 456 椅面移位负对照，附可复现脚本、实际输入哈希与结果。Agent 4 的仿真变体与 Agent 5 的独立评测分工同步到 deepplan。

## 2026-12-03 · 移动操作同输入迭代

- Agent 3 的误差表增加每段搬运内瓶中心到冻结折线的距离和回归检查；Chairbottle 默认版与局部几何版保留整段读回、双释放及前段原片对照。未保住重抓的接回方案作为实验补丁归档。
- 保存白椅换位 50 mm 的完整回放、测试脚本与同一 trace 的便携复现记录。Stage 2 增加按任务支撑网格选择局部几何修正的可选入口，旧调用与显式无条件对照保留；五样本以同一物理配置对照。HOT3D 的双手站位实验和安装相机可见性诊断归入本批报告。

## Agent 3 · 释放端站位航向对照

新增可选终点朝向筛选和对应的 A/B 检查。HOT3D、HOI4D 的实际执行与基线一致，读回各 94 项通过。[批次报告](outputs/experiments/agent3-station-20261203/REPORT.md)

## 释放端头姿验收

Agent 3 记录候选的终点头姿，Agent 6 核对同一回合的投影与分割。两份复跑 trace 匹配历史 HDF5，跨片输入被拒绝。[逐帧结果与后续安排](outputs/experiments/agent3-station-20261203/REPORT.md)

## 连续下放 FK 与实测 XY 站位

新增下放求解记录、分层 FK 检查、两遍试验评分和同源物理对照。HOT3D 留在原站，HOI4D 的 XY 试验保持放稳但未修复释放视野。[复现与分项判定](outputs/experiments/agent3-station-20261203/REPORT.md)

## 2026-12-03 · 释放视线的运动学边界
- Agent 3 以冻结 episode 复算双腕保持与释放入画条件。Agent 6 检查光学视线。原批次 REPORT 和相机移动操作计划记录结果及物理复验条件。
- 六个 Agent 的交付已在同一交接表中列出。修复三张已发布思维导图的路径，历史归档项标明来源。重新核验增强批次六条与完整 HDF5 读回，并用错开相机的负例验证 Agent 3 预检。

## 2026-12-03 · 五回合双臂与视线协调
- Agent 3 对比锁左臂、两臂补偿、限速和提前一秒渐进调整。原批次含五段双视角运动学短片、关节解及逐行误差。计划记录动态复放前的净空与时序验证。

## 2026-12-03 · Chairbottle 双腕协调物理对照
- 新增可选的释放前双臂补偿，记录真正下发的 16 轴和协调进度。未启用时保留原执行路径。回合交付支持验证同源相机标定，并根据实测回放记录导出辅助左臂指令。

- Chairbottle 双腕实测 A/B：修正站位偏置、增加最终下发与 FK 同帧检查；保留历史成功及两组失败对照，更新 Agent 3、5 验收与后续计划。

- 2026-12-04：Chairbottle 公共物理入口复现历史双次放稳。加入解释器版本读回、冻结轨迹字段比对、腕部同帧 GIF 工具，报告保留同环境的取景失败对照和 HDF5。
- 2026-12-04：复用 SAPIEN 头相机建场，为两次释放增加速度受限的双腕保持预检与逐行分割 GIF。记录冻结站位约束与未获物理放行的原因。
- 2026-12-04：增加已知双桌、动态杯及设计手轨迹的后半链对照。冻结初态，区分物理放稳、真实指令重放、相机可见性和规划余量，结果记录在现有跨工位批次报告。


## 2026-12-04 · 合成双桌同命令回放核验

- 新增 Agent 6 同命令 HDF5 回放比较器，验证输入命令、初始状态、物体与双腕漂移、接触、阶段事件、相机状态和逐帧图像；关节误差按原生单位汇报，旋转差使用 SO(3) 相对角度。两组成对回放通过，跨变体负例按预期拒绝。
- 增加相同 float32 旋转回归和三行无接触搬运负例；两项检查通过。比较结果写入 cup-tables/acceptance。
- 2026-12-04：加入 2.60 m 双桌公共回归，保持底盘航点和杯体共用时钟，给单手任务使用种子中的空闲臂停靠构型。修复源路径重规划吞掉底盘半圈和释放阶段站位跳回。新增实际驱动子步记录，实测完成转身、移动和开爪，放稳失败及复现证据写入原报告。
- 2026-12-04：双桌夹杯增加关节空间平滑接近和低位双肘驻停，释放采用基于杯体高度的落座对齐、渐进卸力和撤离净空。双桌回归实测转身约 180°、移动 1.10 m、后桌独立放稳 1.0 s。躯干和机械余量继续在原报告记录。
- 2026-12-04：Agent 5、6 增加公共 R1 真实驱动打包与独立物理重放。经双桌正式回归，HDF5 74 项读回全部通过，13,175 个子步的实测状态和接触逐步匹配。
- 2026-12-04：在根 README、原批次报告和验收计划标注 Agent 3–6 双桌水杯测试例，指出近桌增强与加宽公共执行各自的复现入口和证据。
- 2026-12-04：双桌移动操作新增短距、长距、高桌和低桌四组公共物理回归。修复续跑的已下发腕部缓冲区越界、旧 pair 的释放开口初始化。记录冻结 456 的历史放稳与当前载荷消失失败，短距交付读回 74/74 并重放 12,717 子步。
- 2026-12-04：验收计划明确规定候选站位全失败时先核对米制尺度和手物坐标映射，再检查 IK、碰撞与路径。站位批次报告增加对应入口。

## 2026-12-04 · HOT3D 释放工位与撤腕

- 释放工位预筛加入右臂、夹爪及腕相机视觉网格的遮挡检测。释放后空闲臂在原机械边界内预留跟随余量，连续接到最后有效腕部目标。
- 同一 HOT3D pair 对照 D、D-reserve、E。E 通过整段 250 Hz 机械边界和 1 秒独立承重检查，报告保留机头部分遮挡与源动作保真缺口，附三组物理证据和视频。

## 2026-12-04 · 保留支撑确认后的源撤腕时间轴

- 公共 Stage 2 增加可选的最终释放后源撤腕续跑。固定冻结 pair，在独立承重后以实测到达推进，原支撑净空检查参与腕部 Z 修正。
- 双腕 CSV 与 HDF5 记录源参考行、净空修正、任务目标及实测达到。HOT3D 同 pair 完整 A/B 保留 E 的停稳、开爪、撤腕和放稳，安全源点达到 44／44，披露同源行 599.53 mm 与额外执行时长。

## 2026-12-04 · 实测抓姿沿源物体路径搬运

- 公共 Stage 2 使用源路径弧长在首末局部接缝，保留实测物体系抓姿和原场景碰撞净空。根据跟随滞后局部增加物理子步。冻结落点用于稳定选择起始撤腕源点，碰撞检查使用实测物体。
- 同一 HOT3D pair 整段 A/B 验收。保留提前到站、承重后开爪、独立放稳和 44 个撤腕源点。回合数据新增物体系实测抓姿与局部减速记录，原报告附第一、第三视角和分层 CSV。

## 2026-12-05 · 搬运扫掠高度与 Agent 实测展示

- 公共 Stage 2 支持按相邻扫掠安排源搬运高度，保留 50／40 mm 门槛和到站悬停。释放后用单次物理子步的距离避免实测撤腕净空停在边界。
- 同一 HOT3D pair 实跑 A/B。保住水平跟随、到站、物理放稳和 44 个撤腕点。报告保留高度分层、机头遮挡退化、首轮 29／44 失败证据及 HDF5 读回。
- Agent 1–6 的 README 各加入一项通过和一项失败或拒收的 GIF。核对十二个预览与来源报告，补充各阶段下一轮的输入、验证任务和放行条件。

## 2026-12-05 · 固定工位释放后构型

用冻结 HOT3D pair 复核右臂第五连杆遮挡，按原实测双腕筛选共享躯干构型。承重与开爪沿用原解，确认实际开爪后接入软参考。共同释放区间圆柱可见由 17/27 提升到 27/27，保留 44 个源撤腕点和 1.004 秒独立支撑。记录中心射线残余遮挡、双腕实测误差和跨样本筛选结果。[实测报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#固定工位释放构型与右臂遮挡)

## 2026-12-05 · 承重授权、执行开爪和运输证据

Stage 2 增加逐行开口请求、执行准许、夹爪驱动和夹爪回读。底盘锁定时分别记录被拦截的规划意图及超过原容差的下发、实测运动。木椅落座恢复固定实测抓姿和落座位置，在原步长预算内补偿物姿残差，并以已有速度和角度条件处理短暂触座。物理门槛和冻结输入沿用。 [实验报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅开爪执行与底盘门控回读)

HOT3D 保持 27/27 行机头可见、1.004 秒放稳和 44 个撤腕点。HOI4D 的 16 行规划意图均被锁定挡住，物理提前搬运为零，原躯干包络仍未过。Chairbottle 木椅满载稳定未建立，诊断 HDF5 和两路视频已记录。

## 2026-12-05 · Agent 1–6 调用效果展示

六份调用 README 统一展示通过与失败案例、运行命令、原判定和阶段设计入口。Agent 3 更新为本轮 HOT3D 放稳与 Chairbottle 木椅未开爪，Agent 5 使用同批 HOT3D HDF5 的机头解码。发布说明记录 GIF 归属、来源核对和更新条件。[展示及发布说明](docs/plan/agent_acceptance.md#六个-agent-的展示与后续计划)

## 2026-12-05 · 冻结木椅工位与隔离承重验证

新增冻结工位的分点下放筛选，把原限位下的腕部精确性与躯干余量写入收据。保留木椅时瓶子独立承重，移走碰撞体后按重力下落。整段回放到达冻结工位，尚未完成木椅连续承重和开爪。HOT3D 与 HOI4D 冻结回归保留，Agent 3 的成功、失败和隔离对照 GIF 随报告发布。[逐帧证据](outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅下放前的站位构型与独立承重)


## 2026-12-05 · 木椅握姿漂移与带夹爪下放 A/B

独立回放增加夹爪本体冲量。木椅逐帧审计把瓶底净空、双指载荷和实际瓶系位姿对齐到原控制时钟。锁定原工位重做实测抓姿下放，验证恒力与载荷后卸力。两版均实测触座，B 降低末态速度但倾角未过，物理开爪门继续阻止重抓。更新 Agent 3 成败 GIF 和 HDF5／CSV，HOT3D 与 HOI4D 冻结回归一致。[原报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅握姿变化瓶底净空和带夹爪下放)

## 2026-12-05 · 木椅瓶底、落座与地面复验

- 在固定木椅工位筛首次离台和瓶颈网格候选，保存受控下放的 PhysX 瓶底法向、支撑法向、实际开爪、HDF5 和 250 Hz CSV。首次离台握姿单测放稳 1 秒，网格候选物理单测未过。
- 到站测量当前握姿后重解下放，按原门控复验承重授权与开爪；可显式对照先卸力的效果。两次整段仍未实际开爪、重抓和到白椅放稳，未放宽任何门槛。
- 修复注册 GLB 与默认地板同位绘制。独立探针验证两椅为三角碰撞网格、真实瓶体重力和三轮约 9.22 mm 正分离；未把诊断根高偏移接进执行。
- HOT3D 回归保留 1.004 秒独立放稳及 44 个撤腕点。HOI4D 回归保留 16 行提前搬运阻断。更新 Agent 3 成败 GIF、原报告及下一轮条件。[实测报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅瓶底法向筛选与地面物理核查)

## 2026-12-06 · 试抬握姿保持、到站下放与木椅重抓复验

- 重算 250 Hz 实测指垫 FK，核对 F38 起的握姿偏差和 F46 第一条搬运下发。独立重发前 633 个子步，固定末指令后验证双指持续接触时仍有握姿漂移。
- 新增到站握姿与六点下放联合检查。固定原工位，比较实测、瓶颈碰撞候选及截面居中候选的真实首抓和搬运。
- 用独立重放的有符号竖直冲量区分有效承重与原法向过滤漏计。保留原开爪门、机械与躯干限位及 50／40 mm；新增显式回执选项对照开爪后荷载和多工位实测下放。
- 输出第一、第三视角、HDF5 和逐帧 CSV。连续转场诊断复现木椅开爪、重抓和转场至白椅，严格净空与一秒放稳继续单独验收。HOT3D 44 个撤腕点和 HOI4D 底盘门控复现。[原报告](outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06--试抬到站握姿与连续下放联合验收)

## 2026-12-06 · 木椅独立放稳后重抓与白椅承重闭环

- 用实测撤腕净空、同支撑独立放稳和重新接近接续源接触窗。在执行 CSV 和 HDF5 中补运行时支撑标识。
- 白椅诊断中以实测载荷接续落座 IK，记录载荷波动、实测开爪和躯干初态超限。保留原机械、躯干和 50／40 mm 门槛。
- 复现命令、前后对照、逐帧物理证据和回归哈希归入[原 REPORT](outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-按实测时序重抓与片尾承重闭环)。

## 2026-12-06 · 白椅实测到站后卸力与首帧站位验证

- 增加可从精确驱动回放分支的白椅卸力单测。连续承重后转移夹持力，实测开爪、撤腕，并验证 250 个独立放稳子步。
- 记录现有尺寸与独立尺度证据缺口，联合求解首帧站位和躯干，在原验收范围内完成固定初态物理读回。
- 读取并比较 HDF5 与逐子步 CSV，复验 HOT3D 和 HOI4D 冻结哈希。更新原报告、调用说明和成败记录。

## 2026-12-06 · VGGT 相机接回公共执行与统一尺度约束

- 显式相机跟随开启时消除历史的关头部 IK 参数。重抓延时后按同一源动作时序重采样相机参考，并验证机头真实分割。
- 在公共执行选项中接入经评估的首帧站位、尾段承重卸力和受保护的重抓后相机约束。从 F0 对照记录木椅、白椅和限位。
- Stage 0 增加同 VGGT 世界手到指垫跨度校准。对冻结 Chairbottle 查明独立家具修补和跨链手配准问题，保留原比例用于诊断。
- 更新原报告、第一／第三视角、HDF5／CSV、Agent 3–6 已发布展示核对及回归证据。

## 2026-12-06 · 双桌杯独立手物输入复跑和数据集 GIF

- 用独立合成手关键点和杯／桌场景复跑绕行变体，验证同一执行包、实际放稳、HDF5 读回和指令重发。
- 添加 HOT3D、HOI4D 的全局与机头 GIF。保留放稳与机头物体像素的独立判定；Chairbottle 本轮暂停。
- 在双桌杯原报告补充复现命令、逐帧数据与证据链接。

### 2026-12-06 双桌杯撤腕与远高桌回归

- Agent 3 可在实测开爪后保持落座躯干指令，并连续求解有界的右臂撤腕。50/40 mm 和验收限值沿用。
- 同一入口完成原距与 3.20 m／0.80 m 两例，250 Hz 躯干和放稳通过，两份 HDF5 均 74/74 并通过直接重放。
- 报告补充输入、相机和中间产物交接、双腕示例、第三人称与机头 GIF。机头开爪时杯子不可见，已记录像素和外参证据。

### 2026-12-06 双桌杯到站取景与接触回读

- 单臂工位筛选联合比较 XY、yaw、躯干与机头视锥，保留腕部余量。可按搬运平移里程接入目标工位，保留原地转身。
- 同一双桌杯 pair 的 62 个下放至开爪行均可见杯子，保留独立承重 1 秒及 HDF5 74/74 和 14,100 子步直接重放检查。
- 物理 trace 新增可选命令记录中的左指垫冲量并提供同子步双夹爪接触审计。单臂对照的原有下发和接触数组逐项相同。

### 2026-12-06 逐子步关节余量与 HOT3D 双夹爪接触

- 对独立下放进窗和开爪保持原 trace。撤腕复用已有跟随余量，消除右臂第二关节的单子步微量过冲。新的机头图像、250 Hz 关节证据和 HDF5 直接重放同批更新。
- HOT3D 整段辅助接触候选保留失败回读。恢复同一轨迹的实测初态，冻结底盘、躯干和右夹爪命令，用左夹爪验证 234 个同物体同步接触子步。保留脚本、冲量、回放状态和两个相机视角。

### 2026-12-06 项目归档收尾

- 增补 docs/plan/CLOSEOUT.md，记录发布分支、六路代码与计划、双桌杯和 HOT3D 实测边界，以及网盘增量证据范围。
- 根 README 与计划首页链接收尾页。保留原计划、思维导图、历史成功与失败记录。本轮仅做只读核对和打包。

- 收尾页补充 agent456 的阶段证据、换机恢复顺序和继续验收所需输入。记录模型分卷的适用边界，并保留桌面增量包定位。

- 收尾页补充 P0–P4 的冻结输入、实施顺序和验收产物。完整离线交付按发布提交收集实际代码、文档、GIF 和近期原始证据。

### 2026-12-07 六个 Agent 的交接字段索引

- 在现有交接文档中补全六路输入、实际输出文件，以及 VGGT、GLB 与可执行物理资产的关系。仅文档变更。

### 2026-12-07 最终发布文档对账

- 统一克隆分支与发布检查数量，明确 Agent 1 地图和物理包、Agent 3 冻结责任、Agent 5 指令回合及 Agent 6 消费接口。
- 当前 P0–P4 作为接手顺序，历史指标保留批次身份。现行入口与布局历史链接分开。此提交只修改文档，未重新运行仿真或测试。

### 2026-12-07 统一最终恢复入口与实施计划

- 根 README、收尾页和恢复手册统一到 P0–P4、三个网盘 ZIP 与字段契约。
- 按每项计划链接实际命令或脚本，明确双桌杯与 HOT3D 的证据范围。仅修改文档。
