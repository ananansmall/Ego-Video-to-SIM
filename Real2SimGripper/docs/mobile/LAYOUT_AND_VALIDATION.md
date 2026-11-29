# Real2SimGripper 目录布局与五样本验收

2026-11-29 在 dgx56 读取实际目录和回放产物。公共实现已迁入 Agent 1–3 和 VLM 目录，目录占用为迁移前快照，仓外冻结输入和历史产物的进一步归档另行处理。

## 1. 现有目录占用

![目录占用总览，从项目根目录展开到 examples、EgoExplore 和 ep3 中间帧](layout_sizes.png)

按 `du -x -B1` 的实际分配空间统计，代码仓为 **57.01 GiB**，另有仓外测试产物约 **64.9 MiB**。图中各面板是父子目录的不同展开层级。

- `examples/` **45.10 GiB**，其中 `egoexplore/` **35.32 GiB**。
- `examples/egoexplore/ep3/full_video/` **24.89 GiB**。其中 `ef3r/overlay_multimode_frames/` 和 `ef3r/overlay_frames/` 合计 **22.43 GiB**。交接核查确认每组 4,039 张 PNG 均有对应 4,039 帧 MP4，并找到重生成命令。这两组是优先归档候选，推理结果、原始地图和窗口证据仍被复现链引用。
- `.git/` **3.10 GiB**，最大的已跟踪历史对象多为 GIF。源码和新产物分开后，已有 Git 历史仍需单独评估。
- `scripts/` 与 `pipeline/` 合计约 **9.4 MiB**。公共入口及主要实现在 `pipeline/`，原有复现路径由兼容入口保留。发布分支内 `Real2SimGripper/` 为普通源码目录。[GitHub 源码分支](https://github.com/ananansmall/Ego-Video-to-SIM/tree/real2simgripper-agent-layout/Real2SimGripper)

[交接核查、实际依赖和归档候选](../../../Real2SimGripper_artifacts/handover.Qm6IMoSv/REPORT.md)

## 2. 整理后的目录结构

```text
/cto_studio/linzhengan/3d_ws/
├── Real2SimGripper/                       代码仓
│   ├── pipeline/
│   │   ├── video_to_r1.py                 单条视频及阶段编排
│   │   ├── run_mobile_suite.sh            冻结输入批量启动
│   │   ├── validate_mobile_suite.py       批量输入校验和运行回执
│   │   ├── agent1/                       场景、源相机、重力与尺度
│   │   ├── agent2/
│   │   │   ├── hand/                      ViDiHand2 双手 3D、注册与接触候选
│   │   │   └── hoi/                       AGILE／4D-HOF 短窗手物姿态
│   │   ├── agent3/                       Stage 0–2 执行与验收
│   │   │   ├── stage0/                    双手重定向、冻结、运动学预检
│   │   │   ├── stage1/                    按手侧优化接触窗，生成执行 pair
│   │   │   └── stage2/                    全身 IK、PhysX、审计和渲染
│   │   ├── tabletop/                      桌面成功基线入口
│   │   ├── vlm/                           视觉诊断、候选建议与模型调用
│   │   └── dependencies/                  第三方版本锁、安装与补丁
│   ├── configs/
│   │   ├── mobile_suite.json              五条输入路径、哈希和通用运行参数
│   │   ├── mobile_physics_gates.json       物理门控
│   │   └── mobile_stage1_corridor.json     接触窗与接缝配置
│   ├── test/                              校验、冒烟和小型测试输入
│   ├── examples/                          使用示例与复现命令
│   ├── external/                          服务器上的第三方检出，按版本锁准备
│   └── docs/
│       ├── mobile/                        主管线、目录与五样本验收
│       ├── agents/
│       │   ├── agent1/                    scene 的输入、交付与验收
│       │   ├── agent2/                    hand 的输入、交付与验收
│       │   └── agent3/                    stage012 的快测与正式验收
│       ├── data/                          数据格式、坐标和参数
│       ├── success/                       456 与 7 号的成功范围和证据
│       └── archive/                       历史问题、失败经验及归档链接
└── Real2SimGripper_artifacts/             dgx56 仓外产物
    ├── frozen/                            计划固定五样本输入与历史成功包
    ├── five.<run-id>/                     已实现独立运行目录
    │   ├── <case>/
    │   │   ├── preflight/                 运动学视频和逐帧误差
    │   │   └── execution/
    │   │       ├── physics/               物理 trace、verdict 和三种必交视角
    │   │       └── report/                打点与逐帧对照
    │   ├── vlm/                           启用时记录候选、证据与物理复核
    │   ├── suite.json / results.json
    │   └── REPORT.md                      五条验收汇总
    └── archive/                           计划存放核对后的历史产物
```

这棵树是目标布局。仓外新运行已走通，`frozen/` 和历史归档仍是计划。公共入口及主要实现已归到 `pipeline/agent1/`、`agent2/`、`agent3/` 和 `vlm/`。旧 `pipeline/stage0/`、`stage1/`、`stage2/` 及原有 Python 路径继续由兼容入口调用。底层场景和桌面共用工具暂留在 `scripts/` 与 `envs/`。以后移动前先固定五条输入及其网格引用，再处理 456 和 7 号的成功证据，最后处理 ep3 可重生帧图。ep3 当前场景和真实接触窗缺件保留在交接报告里。

### pipeline 外各目录的实际职责

| 当前目录 | 里面是什么，整理时放哪 |
| --- | --- |
| `scripts/` | 保留仍被引用的共用场景／桌面工具和旧入口。对应 Stage 0、全身 IK、连续渲染与 VLM 的主要实现，见上面的公共目录。 |
| `examples/` | 保留示例、样本资产、旧回放和复现用兼容入口。公共视频入口在 `pipeline/video_to_r1.py`，物理执行实现在 `pipeline/agent3/stage2/`。 |
| `test/` | 回归、验证、对照和临时实验。可复用的正式指标计算与 verdict 属于 Agent 3 Stage 2；`test/runs/` 是历史产物。 |
| `configs/`、`docs/` | 参数、输入清单和文档。仍被主入口读取的默认配置应能从文档追到。 |
| `external/`、`envs/` | 前者是 GitHub 第三方检出。后者是现有 RoboTwin 任务和场景辅助 Python，按使用方查引用。 |
| `dataset/`、`results/`、`demo_output/`、`output/`、`runs/` | 旧数据和派生产物。新运行使用仓外独立目录。旧文件先追当前引用，再决定归档。 |

### 三个 Agent 的交接面

| 负责方 | 输出和下游消费 |
| --- | --- |
| **Agent 1 · `pipeline/agent1/`** | 输出统一米制 Z-up 场景、注册后的源相机、尺度与重力证据、地板、支撑及障碍。每个操作物体有原始来源、真实网格、6DoF、碰撞和动态刚体，Agent 2 和 Agent 3 共读。 |
| **Agent 2 · `pipeline/agent2/`** | `hand/` 用 ViDiHand2 提供双手 3D，EgoFound3R 给出接触候选，按 Agent 1 的相机与世界注册。 `hoi/` 用 AGILE 或 4D-HOF 处理选定窗口，交人手与物体的局部 3D 姿态、手侧、物体 ID、源帧和置信。保留全段原始双手轨迹与补帧掩码。 |
| **Agent 3 · `pipeline/agent3/`** | Stage 0 在双手原始轨迹上生成 R1 参考。Stage 1 消费 Agent 2 的窗口，适配 R1 夹持面、姿态、开口和接缝，核对非交互手和窗外目标，再生成执行 pair。Stage 2 做 IK、物理、渲染和正式 verdict。冻结 GT 或已有验证资产也走同一入口。 |

三路用同一个源片哈希、源帧、时间、坐标和物体 ID。确认单手交互时，另一侧有效手仍进入 Stage 0 和执行。交付写回同一运行目录，A/B 分别记录依赖差异。 [Agent 1–3 交接](../agents/README.md) · [字段合同](../data/format.md)

### AGILE 和 4D-HOF 放在哪

上游源码在 `external/AGILE/`、`external/4D-HOF/`，提交在[源码锁](../../pipeline/dependencies/sources.tsv)。[HOI 启动脚本](../../pipeline/agent2/hoi/run_hoi.sh) 和输入／结果转换器已归 Agent 2 的 `hoi/`。旧 `pipeline/stage1/run_hoi.sh` 仍可启动同一入口。Agent 3 Stage 1 读已注册结果、做机器人抓姿适配和合并。总入口可以调度两个模块，避免各自重跑同一个优化窗。

- **AGILE** 处理准备好的短序列，求这个窗口内的人手与物体相对姿态，记录原始输出和证据。
- **4D-HOF** 可做同窗候选或对照，保留自身预测和帧号。当前[导出器](../../pipeline/agent2/hoi/export_4dhof_bundle.py#L58)仍硬编码右手 MANO 并使用局部窗口帧率，左手和源帧注册要单独验。
- [当前执行 pair 合并器](../../pipeline/agent3/stage1/merge_agile_contact_windows.py#L138)已经有按 `hand_side` 路由的代码，左手需要对应参考和有效掩码。这与 4D-HOF 原生导出是否支持左手是两项检查。

### VLM 旧代码归位

VLM 服务、选候选、站位建议和工具接口已进入 `pipeline/vlm/`。混合脚本仍保留原位置，兼容入口支持现有复现命令。

| 当前文件 | 整理后归属 |
| --- | --- |
| [`vlm_lifecycle.py`](../../scripts/vlm_lifecycle.py)、[`vlm_guide_v2.py`](../../scripts/vlm_guide_v2.py) | 放 `pipeline/vlm/`，分别负责模型服务生命周期与视觉建议。 |
| [`agentic_agent.py`](../../scripts/agentic_agent.py)、[`agentic_place.py`](../../scripts/agentic_place.py) | 模型选工具与参数、视觉站位建议归 `pipeline/vlm/`。复用的数值评估和物理验证由任务阶段提供，保留桌面历史入口。 |
| [`agent_tools.py`](../../scripts/agent_tools.py)、[`agentic_optimize.py`](../../scripts/agentic_optimize.py) | VLM 工具接口收进 `vlm/`。数值搜索、缓存和物理评估留在原任务模块，拆分前核对其 Python 导入和历史复现命令。 |
| [`agentic_replay.py`](../../scripts/agentic_replay.py)、[`agentic_traj.py`](../../scripts/agentic_traj.py) | 现有混合脚本按职责拆分。模型请求和视觉复核归 `vlm/`，回放渲染、数值平滑和限速归对应执行模块。 |
| [`robotwin_r1_duck_autotune.py`](../../scripts/robotwin_r1_duck_autotune.py) | 桌面物理验证与参数重搜归 `tabletop/`，成功包与历史参数保留。 |

冻结 GT 的 Stage 0–2 快测可以独立运行。启用 VLM 的 A/B 只改变候选建议来源，实际可达、碰撞、夹持和落座由物理回读判定。每个模型建议记录输入截图、配置、候选及对应仿真回执。RAS 重建自身的模型依赖仍由 Agent 1 管理。

### 参考仓库、权重和调用代码

统一跟踪在 [外部依赖交接](../../pipeline/dependencies/README.md) 和 [GitHub 提交锁](../../pipeline/dependencies/sources.tsv)。每个组件登记用途、上游仓库、固定提交、本地入口与权重来源。**ViDiHand2 是 Agent 2 的双手 3D 首选来源**，已固定源码与 V2 权重的获取方式，并链接同片推理、回投证据和复现命令。历史可复现的 ViDiHand2 诊断和公共生产链的适配进度分别登记。

## 3. 测几轮

**当前交接实际运行了一轮完整五样本，加一组入口和 Stage 1 的轻量检查。** 完整回合包含 Stage 0.0 和 Stage 2 各五条，约 8 分钟。轻量检查验证入口失败能否回传、输入哈希和窗口合并逻辑，独立记账。上轮已经另有两套公共物理搬运路径 A/B，它们留作历史证据。

下一次公共算法修改按两轮看，输入、pair、源帧和物理配置保持一致。

| 回合 | 验收任务 |
| --- | --- |
| A · 冻结基线 | 用本轮 `five.b80uelkZ`。同源帧比站位、腕部目标、实际下发和 PhysX 回读。一轮五条都出片。 |
| B · 修改后回归 | 同一入口再完整跑五条。只加一项共享算法改动，例如交互窗外联合选站位和朝向。先验最早的分层误差，再验双指、离台、碰撞、搬运、承重后开爪和独立放稳。五条都出片，有退化就保留原帧和对照。 |

每轮每条交 **Stage 0.0 和物理版的左原片右黑红四视图、机身 ZED、右腕**。从下一轮开始另交按注册后的原片相机轨迹渲染的仿真第一视角，和左原片右同源相机仿真的同步对照。对照用同一源帧或同一动作进度。每个视频须完整解码、帧数与逐帧 trace 一致，重点查看第一次失败前后。黑线是冻结 Stage 0 指垫参考，红线分别是运动学求解结果和物理实测结果。

有物理 trace 即使任务失败也要渲染。合成失败时从同一 trace 补合成。若运行在生成 trace 前中止，交已有阶段的视频和退出日志，写清哪一帧与哪一层阻断。应用通过仍需核对真实接触、搬运和落座，进程退出 0 单独记录。Stage 1 另以真实窗口完成写回、窗外等值和物理加载新 pair 为准，本轮套件复用了既有 pair。

## 4. 本轮成片与判定

运行目录 `Real2SimGripper_artifacts/five.b80uelkZ`。五条 Stage 0.0 和 Stage 2 进程均退出 0，五条物理实际加载的 pair 与冻结清单一致。核对了全部 **40 个 MP4** 的逐帧解码，包含五条的运动学与物理四视图、机身 ZED、右腕，以及另外的四视图和腕部别名文件。按原片相机轨迹渲染的仿真第一视角交付为 **0/5**。**完整物理抓放为 0/5。** 五条搬运确认帧数均与同参数的旧参考组一致。

| 样本 | 源帧 | 双指帧 | 确认搬运帧 | 支撑碰撞／自碰帧 | 释放与放稳 |
| --- | --- | ---: | ---: | ---: | --- |
| 456 | F0–299 | 229 | 14 | 10／0 | 未授权开爪 |
| Chairbottle | F0–591 | 562 | 84 | 0／0 | 木椅未授权开爪，重抓与白椅放稳未发生 |
| EgoExplore ep4 | F531–840 | 295 | 268 | 0／0 | 未授权开爪 |
| HOT3D | F0–149 | 14 | 0 | 140／84 | 未达到夹持搬运条件 |
| HOI4D | F31–299 | 119 | 0 | 5／0 | 未确认持续搬运 |

| 样本 | 运动学视频 | 物理左原片右四视图 | 物理机身 ZED | 物理右腕 |
| --- | --- | --- | --- | --- |
| 456 | [四视图](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_replay.mp4) · [机身](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_head.mp4) · [右腕](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_wrist.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/source_and_sim.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/robot_head.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/robot_wrist.mp4) |
| chairbottle | [四视图](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_replay.mp4) · [机身](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_head.mp4) · [右腕](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_wrist.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/source_and_sim.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/robot_head.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/robot_wrist.mp4) |
| ep4 | [四视图](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_replay.mp4) · [机身](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_head.mp4) · [右腕](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_wrist.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/source_and_sim.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/robot_head.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/robot_wrist.mp4) |
| hot3d | [四视图](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_replay.mp4) · [机身](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_head.mp4) · [右腕](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_wrist.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/source_and_sim.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/robot_head.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/robot_wrist.mp4) |
| hoi4d | [四视图](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_replay.mp4) · [机身](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_head.mp4) · [右腕](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_wrist.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/source_and_sim.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/robot_head.mp4) | [MP4](../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/robot_wrist.mp4) |

[本轮运行回执](../../../Real2SimGripper_artifacts/five.b80uelkZ/results.json) · [本轮运行参数](../../../Real2SimGripper_artifacts/five.b80uelkZ/suite.json) · [公共命令与管线入口](README.md#五样本公共回归入口)


## 5. 相机、站位和耳机盒首抓复验

- `five.b80uelkZ` 只有 Chairbottle 传入了同源相机，有效观测 37/592。回读中它的 `T_ras_source_opencv` 有 37 个有效位姿，`T_world_source_opencv` 为 0；另外四条均为 0。四视图里的头部是 R1 的 ZED，独立旧名 `robot_fpv.mp4` 实际是右腕副本。该轮的 Stage 0.0 读入源相机用于诊断。在物理执行与视频合成这一段，源相机文件仅传给合成，执行打开了 `--no-head-ik`。源相机配准、约束接入和按该视角成片均待做。 [相机读取与渲染](../../examples/r1_multicontact/render_multicontact.py#L160) · [执行与合成的参数交接](../../examples/egoexplore/video_to_r1/run_pipeline.py#L595)
- 黑线取冻结 Stage 0 的 `T_world_pad` 平移，即重定向夹爪指垫中心。红线是物理实测指垫。Chairbottle 黑线与旧 pair 的目标逐元素相等，当前包明确记录源相机注册未经验证，场景比例为 1.0，并记有历史镜像标志。F30 实测底盘 XY 与旧站位指令仅差 0.13 mm。修复要从注册、尺度和站位输入查起，再验执行。 [黑线读取和源帧绑定](../../examples/r1_multicontact/render_multicontact.py#L105)
- 456 首次腕相机碰桌 F47，双指接触 F71，F88 仿真物体净空 54.36 mm。持续搬运只确认 F89–102。F103 实测净空 49.07 mm，冻结参考净空 39.35 mm，参考净空检查阻断搬运。末段没有释放。其黑线到最终 pair 指垫位置偏差 P95 为 289.41 mm，需按注册、Stage 0、窗口改轨、下发、实测分别定位来源。 [Agent 原始回执和逐帧证据](../../../Real2SimGripper_artifacts/five.b80uelkZ/REPORT.md)

下一轮先在 456 与 Chairbottle 做同帧相机回投，首要确认源视频身份、内外参、世界轴、米制比例、场景碰撞和黑线来源。Chairbottle 桌前站位用原片可见桌边和已注册的作业侧判定，规划先到位停稳。然后优先解决 456 的接近碰桌与离台后搬运中断，出同源相机第一视角和腕部逐帧证据。最后把注册后的相机和场景交接用同一入口回归五条。每条缺外参会单列为阻断。

## 6. 双手输入与阶段0快测

### 本次 2D 原片回投

| 片段 | 本次实际输入与证据 | 2D 视频 |
| --- | --- | --- |
| EgoExplore ep4，F531–840 | 两槽 EgoFound3R 拟合按真实源帧投回原片。左槽橙、右槽蓝，逐侧标观测和补帧。310 行的旧缓存按源帧交集只有 297 行覆盖当前回放，F828–840 显示缺失。部分可见左手为补帧，模型原始接触分数只做诊断。 | [MP4](../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/ep4_2d_input.mp4) |
| HOT3D 002078，当前五样本用片 | 从官方 tar 读取两手 MANO 标注和 214-1 FISHEYE624。两侧各 150 帧标注，原镜头可见行左 138、右 150。图像与投影一起去鱼眼和转正，采用当前针孔裁切后至少有一个关节落入画面的行数为左 107、右 150。当前线上 pair 仍只有右手。 | [双手 GT MP4](../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hot3d_002078_gt_both_2d.mp4) |
| HOT3D 002088，另一个双手诊断片 | 同一官方相机、源帧和关节定义比较 GT、EgoFound3R 与 ViDiHand2。底栏显示 EgoFound3R 接触候选。 | [三路 MP4](../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hot3d_002088_gt_ef3r_vidihand_2d.mp4) |
| HOI4D 纸盒，F0–299 | 服务器当前序列有 300 张 RGB、原始和先验深度、摄像机重建参数及片段描述。当前物理包使用模型手轨迹与两处深度物体锚点。已找到一份 HaWoR 单轨的同帧源投影，手侧未验证。未在本地序列包中找到独立官方手侧和手物 3D 标签，不能当作 GT。 | [单轨诊断 MP4](../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hoi4d_2d_input.mp4) |

本次投影只看输入。ep4 的回投内部一致性以已保存的右手 UV 对照，绝对尺度仍须独立深度、物体尺寸和支撑面对齐。同片另有官方 `data/chunk-000/file-003.parquet`，按 `frame_index` 和 episode 元数据核对，F531–840 全部有两侧手套局部 21 点、腕 tracker 和触觉。左侧 62 帧、右侧 310 帧至少一块触觉区触发。2D 视频第三行显示对齐后的实测触觉区数量。触觉记录本身不提供对象 ID，连续右侧触觉仍要与小烧瓶运动及松手证据区分。相机 tracker 是近似视角参考，该 episode 的 `calibration.json` 内外参为 not_available，手套点在腕部局部系。因此可用官方双腕与触觉作独立快测，整手的绝对世界映射和相机回投仍需校准。HOI4D 的输入诊断用独立归档的 HaWoR 轨迹，不能直接代替当前冻结 pair 的逐帧埋点。 [诊断脚本](../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/render_input_audit.py)

### 定位单手、接触和跳变

本节审计的旧五样本 Stage 0 和执行 pair 均缺左手字段，因此该回放只跟随右手。当前代码已加入左手的 Stage 0 重组、冻结、预检，以及按手侧的 Stage 1 合并入口。Stage 2 可读 `T_world_pad_left`、`left_pad_valid`、`grip_left` 并添加另一侧为求解任务。数据接通和 HOI 原生后端的左右手端到端验收仍要分开记录。单手交互只选择局部 HOI 要优化的手；另一手的有效三维观测要继续进入 Stage 0、全身求解和渲染。 [重组入口](../../scripts/stage0_trace.py#L116) · [Stage 0 预检](../../scripts/stage0_render.py#L450) · [双臂执行字段](../../examples/r1_multicontact/replay_multicontact.py#L459) · [接触窗手侧检查](../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py#L283)

这轮复用了既有 pair，未重新把 EgoFound3R 接触候选写入。HOT3D、HOI4D 清单已有历史拾取／落座候选帧，当前读取的窗口条目没有明确的手侧。其余三条本轮包未提供窗口条目。视频没有按原片确认、候选、仿真实测分别标记接触和移动；交付规范已在合同中更新。

冻结 Stage 0 的平滑实际行数为 456 **55/300**、Chairbottle **29/592**、ep4 **39/310**、HOT3D **17/150**、HOI4D **0/269**。HOI4D 的归档冻结报告中整段被近物保护遮住。456 仍有约 **103.7°** 的单帧指垫参考旋转（F127→128），ep4 最大位置步长 **52.4 mm**（F531→532），HOT3D 为 **66.5 mm**（F131→132）。这些是黑线输入自身的相邻步长。修复从身份、尺度、工具轴和原始／补帧段开始，随后重跑自由段平滑和同侧连续性。 [冻结及保护逻辑](../../scripts/stage0_freeze.py#L80)

### 白色台面出处

本轮 ep4、HOT3D、HOI4D 的几何包未指定 `scene_visual`。ep4 的 `source_black_bench`、HOT3D 的 `stool/table`、HOI4D 的 `table` 由 `add_supports()` 依据几何清单的中心、尺寸和朝向生成浅色静态长方体，有真实物理碰撞，用作局部诊断支撑。白色地面来自场景初始化的 `add_ground(0)`，并有仿真默认墙。456 和 Chairbottle 使用 `final_scene_world.glb` 和分开的支撑碰撞体。 [支撑构造](../../examples/r1_multicontact/replay_multicontact.py#L228) · [默认墙](../../scripts/cb_large_range_sim.py#L61) · [地面初始化](../../scripts/robotwin_r1_duck_grasp.py#L118)

### 下一次 Agent 3 的验收顺序

1. 从 HOT3D 002078 的官方双手、相机、罐姿与官方网格起跑，用最小经核对的支撑先验 Stage 0。002088 另作 GT／两种拟合的诊断。相机、手侧、尺度和 2D 原片投影先过，再接双腕的三维映射。
2. 用同一适配查 ep4 在绝对源帧上的拟合缺口、手侧和小烧瓶绑定。冻结官方双腕、手套和触觉做独立对照，标明相机内外参及手套到世界仍需核验。用 ViDiHand2 作为 3D 输入，EgoFound3R 独立供接触候选。更新左右手、接触窗和运动状态的交接后再进 R1。HOI4D 优先核对同一序列的官方手／物标注，当前单轨保留为拟合负例。
3. 同一入口逐阶段重跑。先验冻结 GT 输入的执行误差，再换生产链的观测对照。报告首个失败帧和证据源，交同源相机、全局仿真、腕部和原片拟合四视图。 [统一四宫格和快测合同](contract.md#7-双手2d-输入和-agent-3-快测)
