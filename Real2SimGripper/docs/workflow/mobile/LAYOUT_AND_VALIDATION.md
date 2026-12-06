# Real2SimGripper 目录布局与五样本验收

当前部署从[安装指南](../../INSTALL.md)与[交接契约](../agent_handoffs.md)开始。本页的相邻运行目录、早期脚本名和旧报告路径按当时布局保留，部分资产只随历史归档交付。

正式工程是 dgx56 的 /cto_studio/linzhengan/3d_ws/Real2SimGripper。运行和复现在此目录进行。历史目录占用保留用于解释产物来源。

## 仓库与 Agent 1 的实际调用关系

| 目录 | 作用 |
| --- | --- |
| dgx56 的 Real2SimGripper（与总仓并列） | 当前开发和实跑工作目录。pipeline/agent1、agent2、agent3 分别管理场景、双手／HOI、重定向与物理。 |
| dgx56 的 Ego-Video-to-SIM | 集成总仓。本机 main 的 Real2SimGripper 与 ReplicateAnyScene 都是子模块指针；两处各自锁定版本，互不自动同步。 |
| Ego-Video-to-SIM 发布分支的 Real2SimGripper/ | 普通 Git 目录，收录可直接下载的项目实际源码、公共配置、测试代码和文档。权重、数据、实跑视频和中间产物在服务器按需准备。 |
| 原仓的 third_party/ReplicateAnyScene | **Agent 1 实际执行的 RAS checkout**，上游为 Ego-centric-Video-to-Simulation，基准提交 88405f9，含本地适配。不是总仓子模块路径。 |

调用顺序是原片 → pipeline/agent1/export_ras_map.py → third_party/ReplicateAnyScene/mainv3.py → final_scene.glb 和 coordinate_alignment.json。Agent 1 的列名及 GPU 运行入口由 [portable_env.sh](../../../pipeline/portable_env.sh) 与 [video_to_r1.py](../../../pipeline/video_to_r1.py) 定义。单独重建交互物体用 [reconstruct_sam3d_track.py](../../../pipeline/agent1/reconstruct_sam3d_track.py)。旧 bp14 实验入口另有对总仓 libs 的引用。 [第三方源码版本锁](../../../pipeline/dependencies/sources.tsv)

## 邻近目录与现用第三方

| dgx56 路径 | 内容与用途 |
| --- | --- |
| 3d_ws/Real2SimGripper_artifacts/ | 之前的验收、交接、源码发布准备和迁移试跑记录。公共新运行写原仓 outputs/。曾用于 4D-HOF 试跑的本机 ABI 兼容 wheel 已放到原仓 third_party/4D-HOF/vendor/。 |
| 3d_ws/Real2SimGripper-file015-release/ | 同一个 Git 仓库的另一个 worktree，位于 feature/file015-contact-control，提交 9aedcde。用于 file-015 的接触门控、Hermite 和 Ruckig 对照。这批专用 bench 脚本仍在该历史分支，五样本主管线不从这个 worktree 加载代码。 |
| 3d_ws/RoboTwin/ | RoboTwin-Platform 的独立上游 checkout。原仓只需它的 envs Python 子集，已放在 third_party/RoboTwin/envs/，对应上游 ea8b211 的 72 份 Python 文件，逐文件比对一致。 |
| 3d_ws/Real2SimGripper/third_party/ | 现用依赖源码统一位置。Agent 1 用 RAS、VGGT-Omega、SAM3、SAM3D；Agent 2 用 EgoFound3R、ViDiHand2、AGILE、4D-HOF；Agent 3 用 GalaxeaManipSim 的 R1 资产和 RoboTwin 的场景构造工具。 |

本项目的 robotwin_r1_duck_grasp.py 等脚本是 R1 任务与仿真集成代码。Stage 2 经它加载 RoboTwin 的 create_table 与 create_box。历史外部路径保留可读，真正执行的依赖由 [portable_env.sh](../../../pipeline/portable_env.sh) 统一定位。 [第三方安装和获取](../../../pipeline/dependencies/README.md)

## 1. 现有目录占用

![目录占用总览，从项目根目录展开到 examples、EgoExplore 和 ep3 中间帧](layout_sizes.png)

按 `du -x -B1` 的实际分配空间统计，代码仓为 **57.01 GiB**，另有仓外测试产物约 **64.9 MiB**。图中各面板是父子目录的不同展开层级。

- `examples/` **45.10 GiB**，其中 `egoexplore/` **35.32 GiB**。
- `examples/egoexplore/ep3/full_video/` **24.89 GiB**。其中 `ef3r/overlay_multimode_frames/` 和 `ef3r/overlay_frames/` 合计 **22.43 GiB**。交接核查确认每组 4,039 张 PNG 均有对应 4,039 帧 MP4，并找到重生成命令。这两组现已归档到 archive/intermediates/egoexplore/ep3/ef3r/，推理结果、原始地图和窗口证据仍被复现链引用。
- `.git/` **3.10 GiB**，最大的已跟踪历史对象多为 GIF。源码和新产物分开后，已有 Git 历史仍需单独评估。
- `scripts/` 与 `pipeline/` 合计约 **9.4 MiB**。公共入口及主要实现在 `pipeline/`，原有复现路径由兼容入口保留。发布分支内 `Real2SimGripper/` 为普通源码目录。[GitHub 源码分支](https://github.com/ananansmall/Ego-Video-to-SIM/tree/real2simgripper-agent-layout/Real2SimGripper)

[交接核查、实际依赖和归档候选](../../../../Real2SimGripper_artifacts/handover.Qm6IMoSv/REPORT.md)

## 2. 原仓运行目录

```text
Real2SimGripper/
├── pipeline/
│   ├── video_to_r1.py            原片和各阶段的公共入口
│   ├── run_mobile_suite.sh       五条冻结输入的批跑入口
│   ├── agent1/                  场景、重力、尺度和源相机
│   ├── agent2/
│   │   ├── hand/                ViDiHand2 双手、EgoFound3R 接触、注册
│   │   └── hoi/                 AGILE／4D-HOF 接触窗口
│   ├── agent3/
│   │   ├── stage0/              重定向冻结结果和无接触运动学
│   │   ├── stage1/              以接触窗口生成执行 pair
│   │   └── stage2/              全身 IK、PhysX、渲染、逐帧审计
│   ├── tabletop/                桌面成功基线
│   ├── vlm/                     可选视觉建议
│   └── dependencies/            版本和运行环境
├── configs/                     公共配置及哈希清单
├── third_party/                 真正使用的上游源码、R1 资产与运行适配
├── weights/                     模型权重
├── inputs/                      冻结五样本和场景／手物短测输入
├── outputs/                     新运行的证据和可重测的缓存
├── test/                        测试代码、stage2_ab 旧试验分支和历史复现
├── archive/legacy-root/         从根目录归拢的历史数据、输出与备份
├── examples/                    复现示例和以前的冻结证据
└── docs/                        交接、数据格式、成功案例和历史记录
```

五样本正式清单只读 inputs/frozen/。历史数据和旧输出实际存放于 archive/legacy-root/。旧 output 和 demo_output 位于 archive/legacy-root/。dataset 保留历史复现用相对链接。历史 results 本体在 archive/legacy-root/results/。debug、runs、字面名 $OUT、$W 和旧日志备份也已归档。现用入口只读 inputs/，统一写 outputs/。 [成功案例](../../success/README.md)的冻结输入、真值、成片和命令继续可读。

### 已归档的中间产物

| 目录 | 保留内容 |
| --- | --- |
| archive/intermediates/egoexplore/ep3/ef3r/ | 两种叠加渲染各 4,039 张原始 PNG，合计约 22.4 GiB。对应 MP4 仍在 examples/egoexplore/ep3/full_video/ef3r/。 |
| archive/test-runs/ | 约 2.2 GiB 的历史测试输出，含 HOT3D 两段接触的修正、配准及原生 AGILE 文件。取回可按原目录结构反向移动。 |
| archive/legacy-root/output/ 与 archive/legacy-root/demo_output/ | 原单数 output 与旧演示产物。新的结果统一写入 outputs/。 |

RAS 从 third_party/VGGT-Omega 加载 Python 包 vggt_omega。先前的小写目录是同一 checkout 的符号链接。RAS 导入路径和依赖安装补丁均已统一为大写目录名。

### 生产调用和兼容路径

[Agent 3 Stage 2](../../../pipeline/agent3/stage2/) 统一持有物理执行、审计、拍摄、原片拼接和轨迹报告。公共入口在未传 --runner 和 R1_RUNNER 时默认调用该目录的 [replay_multicontact.py](../../../pipeline/agent3/stage2/replay_multicontact.py)。显式指定 runner 的既有测试依然可以指定对照实现。成片、报告共用该目录的 replay_timing.py 和物理 trace 时间轴。

旧转发脚本已归档到 archive/legacy-code/pipeline-compat/。正式命令直接调用 pipeline/agent1、agent2、agent3。旧 scripts/ 的 render_source_and_sim.py、unified_trajectory_report.py 和 replay_timing.py 也只转发。历史测试输出位于 archive/test-runs/。新增实验应从正式入口读 inputs/ 并写 outputs/。

该归位用 HOT3D 既有实测 trace 验证。公共入口调用 Stage 2 的报告实现，生成 150 帧误差；新位置的拼接工具输出 150 帧完整 MP4。本轮验证归位和时间轴，物理按之前的真实回放结果判定。 [运行命令证据](../../../outputs/hot3d-layout-cpu.Ybadt6/report.log) · [150 帧成片](../../../outputs/hot3d-layout-cpu.Ybadt6/source_and_sim.mp4)

### 原仓启动顺序

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
source pipeline/portable_env.sh
export CUDA_VISIBLE_DEVICES=3  # 示例。用空闲卡编号替换
bash pipeline/run_mobile_suite.sh check
bash pipeline/run_mobile_suite.sh both 1
```

到其他 Linux 机器时安装 [R1、Pink 和组件环境](../../../pipeline/dependencies/README.md)，再用解释器变量选择目标机运行环境。原片路径、场景、冻结 pair 和权重都从原仓路径定位。新片的 Stage 1 仍要求同源已确认的物体和接触窗；冻结验收会复用已有 Stage 1 输入。

每次正式验收保留输入清单与哈希、配置、最终 MP4、逐帧误差及物理 trace／verdict。场景保留 final_scene.glb 和重力标定，手部保留双手与接触数值输出。解码帧、掩膜序列、点云预览、重复媒体与模型中间日志只在对应短测工作目录使用。需要复现的中间结果挑选为冻结输入，诊断所需的失败证据在报告中标明。历史成功证据路径继续保留。

### 分段短测

每个模块使用同一份可核对的短输入。下面各命令在原仓根目录执行，先按依赖说明设置解释器。

```bash
source pipeline/portable_env.sh
mkdir -p outputs
RUN=$(mktemp -d "$PWD/outputs/module-check.XXXXXXXX")

# Agent 1，456 同源类别和 8 帧地图，重建 GLB
export RAS_MAX_FRAMES=8
export RAS_CATEGORIES="$PWD/inputs/agent1/456_scene_categories.json"
"$R1_PY" pipeline/video_to_r1.py --video inputs/frozen/456/456483158.mp4 --out "$RUN/scene" --stages ras_map ras_mainv3

# Agent 2，同源双手观测与短窗分别复现
"$R1_PY" pipeline/video_to_r1.py --video inputs/agent2/hot3d-002088/002088_rgb_rectified.mp4 --out "$RUN/hand" --stages ef3r vidihand2
A="$PWD/inputs/agent2/hoi/agile-hot3d-pick"
bash pipeline/agent2/hoi/run_hoi.sh agile --config "$A/config.json" --data-dir "$A" --result-dir "$RUN/agile" --start-frame 0
H="$PWD/inputs/agent2/hoi/4dhof-chairbottle"
bash pipeline/agent2/hoi/run_hoi.sh 4dhof --ho3d-root "$H/ho3d" --init-root "$H/init" --sequences chairbottle_ace --output-dir "$RUN/4dhof"
```

4D-HOF 使用上游 Python/CUDA 安装方式。dgx56 的 GLIBC 与现成 wheel 不兼容时，可在目标 HOF 环境用随仓外部组件目录下的 vendor/torch_scatter-2.1.2.tar.gz 编译，并用 XFORMERS_DISABLED=1 走原生注意力。主回归入口依赖各样本冻结的 Stage 0 和执行 pair。公共原片入口支持用 --handoff-stage0、--retarget-package、--contact-windows 合并真实短窗后，将新 pair 交给执行器。

456 同片注册使用上面刚输出的 scene 目录。Stage 1 实窗复验使用已有的注册证据和冻结 HOT3D 原片。

```bash
# 复现当前 456 实片注册拒绝
"$R1_PY" pipeline/video_to_r1.py --video inputs/frozen/456/456483158.mp4 \
  --out "$RUN/scene" --stages ef3r vidihand2 register

# 重建 HOT3D 实窗 pair，由当前主管线读取两段带哈希的既有观测
D="$PWD/inputs/agent3/hot3d-002078/windows"
"$R1_PY" pipeline/video_to_r1.py \
  --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 --out "$RUN/stage1-hot3d" \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package "inputs/agent3/hot3d-002078/original" \
  --contact-windows "$D/agile_windows.json" --stages merge_pair
```

### pipeline 外各目录的实际职责

| 当前目录 | 里面是什么，整理时放哪 |
| --- | --- |
| `scripts/` | 保留诊断、维护、样本实验和旧地址转发；共用场景与桌面实现已在 pipeline/shared 和 pipeline/tabletop。对应 Stage 0、全身 IK、连续渲染与 VLM 的主要实现，见上面的公共目录。 |
| `examples/` | 保留示例、样本资产、旧回放和复现用兼容入口。公共视频入口在 `pipeline/video_to_r1.py`，物理执行实现在 `pipeline/agent3/stage2/`。 |
| `test/` | 回归、验证、对照和临时实验。可复用的正式指标计算与 verdict 属于 Agent 3 Stage 2；`archive/test-runs/` 是历史产物。 |
| `configs/`、`docs/` | 参数、输入清单和文档。仍被主入口读取的默认配置应能从文档追到。 |
| third_party/ | 跨 Agent 的第三方源码和运行资产。external/ 是兼容链接。RoboTwin envs 由仿真代码直接从 third_party/RoboTwin/envs/ 导入。 |
| `dataset/`、`results/`、`demo_output/`、`output/`、`runs/` | 实际文件已归到 archive/legacy-root/，旧命令可用兼容链接。公共批跑的新产物写到 outputs/ 下独立目录。 |

### 三个 Agent 的交接面

| 负责方 | 输出和下游消费 |
| --- | --- |
| **Agent 1 · `pipeline/agent1/`** | 输出统一米制 Z-up 场景、注册后的源相机、尺度与重力证据、地板、支撑及障碍。每个操作物体有原始来源、真实网格、6DoF、碰撞和动态刚体，Agent 2 和 Agent 3 共读。 |
| **Agent 2 · `pipeline/agent2/`** | `hand/` 用 ViDiHand2 提供双手 3D，EgoFound3R 给出接触候选，按 Agent 1 的相机与世界注册。 `hoi/` 用 AGILE 或 4D-HOF 处理选定窗口，交人手与物体的局部 3D 姿态、手侧、物体 ID、源帧和置信。保留全段原始双手轨迹与补帧掩码。 |
| **Agent 3 · `pipeline/agent3/`** | Stage 0 在双手原始轨迹上生成 R1 参考。Stage 1 消费 Agent 2 的窗口，适配 R1 夹持面、姿态、开口和接缝，核对非交互手和窗外目标，再生成执行 pair。Stage 2 做 IK、物理、渲染和正式 verdict。冻结 GT 或已有验证资产也走同一入口。 |

三路用同一个源片哈希、源帧、时间、坐标和物体 ID。确认单手交互时，另一侧有效手仍进入 Stage 0 和执行。交付写回同一运行目录，A/B 分别记录依赖差异。 [Agent 1–3 交接](../agent_handoffs.md) · [字段合同](../../data/format.md)

### AGILE 和 4D-HOF 放在哪

上游源码在 `third_party/AGILE/`、`third_party/4D-HOF/`，提交在[源码锁](../../../pipeline/dependencies/sources.tsv)。[HOI 启动脚本](../../../pipeline/agent2/hoi/run_hoi.sh) 和输入／结果转换器已归 Agent 2 的 `hoi/`。旧 `pipeline/agent2/hoi/run_hoi.sh` 仍可启动同一入口。Agent 3 Stage 1 读已注册结果、做机器人抓姿适配和合并。总入口可以调度两个模块，避免各自重跑同一个优化窗。

- **AGILE** 处理准备好的短序列，求这个窗口内的人手与物体相对姿态，记录原始输出和证据。
- **4D-HOF** 可做同窗候选或对照，保留自身预测和帧号。当前[导出器](../../../pipeline/agent2/hoi/export_4dhof_bundle.py#L58)仍硬编码右手 MANO 并使用局部窗口帧率，左手和源帧注册要单独验。
- [当前执行 pair 合并器](../../../pipeline/agent3/stage1/merge_agile_contact_windows.py#L138)已经有按 `hand_side` 路由的代码，左手需要对应参考和有效掩码。这与 4D-HOF 原生导出是否支持左手是两项检查。

### VLM 旧代码归位

VLM 服务、选候选、站位建议和工具接口已进入 `pipeline/vlm/`。混合脚本仍保留原位置，兼容入口支持现有复现命令。

| 当前文件 | 整理后归属 |
| --- | --- |
| [`vlm_lifecycle.py`](../../../scripts/vlm_lifecycle.py)、[`vlm_guide_v2.py`](../../../scripts/vlm_guide_v2.py) | 放 `pipeline/vlm/`，分别负责模型服务生命周期与视觉建议。 |
| [`agentic_agent.py`](../../../scripts/agentic_agent.py)、[`agentic_place.py`](../../../scripts/agentic_place.py) | 模型选工具与参数、视觉站位建议归 `pipeline/vlm/`。复用的数值评估和物理验证由任务阶段提供，保留桌面历史入口。 |
| [`agent_tools.py`](../../../scripts/agent_tools.py)、[`agentic_optimize.py`](../../../scripts/agentic_optimize.py) | VLM 工具接口收进 `vlm/`。数值搜索、缓存和物理评估留在原任务模块，拆分前核对其 Python 导入和历史复现命令。 |
| [`agentic_replay.py`](../../../scripts/agentic_replay.py)、[`agentic_traj.py`](../../../scripts/agentic_traj.py) | 现有混合脚本按职责拆分。模型请求和视觉复核归 `vlm/`，回放渲染、数值平滑和限速归对应执行模块。 |
| [`robotwin_r1_duck_autotune.py`](../../../scripts/robotwin_r1_duck_autotune.py) | 桌面物理验证与参数重搜归 `tabletop/`，成功包与历史参数保留。 |

冻结 GT 的 Stage 0–2 快测可以独立运行。启用 VLM 的 A/B 只改变候选建议来源，实际可达、碰撞、夹持和落座由物理回读判定。每个模型建议记录输入截图、配置、候选及对应仿真回执。RAS 重建自身的模型依赖仍由 Agent 1 管理。

### 参考仓库、权重和调用代码

统一跟踪在 [外部依赖交接](../../../pipeline/dependencies/README.md) 和 [GitHub 提交锁](../../../pipeline/dependencies/sources.tsv)。每个组件登记用途、上游仓库、固定提交、本地入口与权重来源。**ViDiHand2 是 Agent 2 的双手 3D 首选来源**，已固定源码与 V2 权重的获取方式，并链接同片推理、回投证据和复现命令。历史可复现的 ViDiHand2 诊断和公共生产链的适配进度分别登记。

## 原仓 2026-11-30 验收

五条冻结资产的哈希校验和三项 CPU 冒烟已通过。HOT3D Stage 1 用历史已注册的真实抓取与落座窗重生成 pair，结果哈希前缀 eac9cb2b。118/150 帧在窗口和已登记过渡之外，各命令逐帧一致。抓取和落座交界区域最大的相邻指垫步长为 19.565 mm 和 27.438 mm。PhysX 用这个新 pair 实跑 150 帧，由文件、Stage 1 清单、trace 和 verdict 核对哈希完全一致。该次物理未确认离台，也未独立放稳。 [新 pair 物理判定](../../../outputs/stage1-hot3d.Josjl7BU/physics/verdict.json) · [Stage 1 清单](../../../outputs/stage1-hot3d.Josjl7BU/pair/agile_pair_manifest.json) · [逐帧差分](../../../outputs/stage1-hot3d.Josjl7BU/pair/handoff_frames.csv)

### 场景、手部与 HOI 短测

Agent 1 从 456 原片重新生成了 8 帧 VGGT-Omega 地图，源帧为 0／42／85／128／170／213／256／299，外参均有限。RAS 以同源类别证据重建，重力对齐为 stage1_strict。读回 GLB 有地板、桌、两把椅子和耳机盒，共 4 个纹理，文件 SHA-256 前缀 ec1ff90dd68e。自动发现类别不在此项验收范围内。 [GLB](../../../outputs/five.oCmEMws5/agent1-456/ras/final_scene.glb) · [重力对齐](../../../outputs/five.oCmEMws5/agent1-456/ras/coordinate_alignment.json)

Agent 2 用同一条 456 原片跑完 EgoFound3R 和 ViDiHand2。ViDiHand2 右手有效 300/300，左手 0/300；右侧接触候选 106。真实跨链注册按现有门限拒绝，留出帧 P95 为 172.60 mm／12.09°，门限为 50 mm／8°。合成已知变换用同一实现通过 150 帧，P95 约 0 mm／0°。定位到真实输入的两路相机注册环节，456 新结果未进入 Stage 0/1。 [手部统计](../../../outputs/five.oCmEMws5/agent1-456/vidihand2/inference_summary.json) · [456 拒绝证据](../../../outputs/five.oCmEMws5/agent1-456/registration/registration.json) · [合成正例](../../../outputs/five.oCmEMws5/registration-control/registration.json)

HOT3D 002088 的 48 帧对照用原仓原片入口重算。两手各 48 帧有效，EgoFound3R 接触候选左 32 帧、右 31 帧。AGILE 原生后端处理 HOT3D 的 6 帧接触输入，退出 0，输出相机系优化关节和物体位姿。该输出尚需世界注册和物理验证，日志中的接触梯度异常也保留在验收记录。 [HOT3D 双手统计](../../../outputs/five.oCmEMws5/agent2-hot3d-48f/vidihand2/inference_summary.json) · [AGILE 导出元数据](../../../outputs/five.oCmEMws5/agile-hot3d-pick/aligned/export_metadata.json)

4D-HOF 在 Chairbottle 的 20 帧输入上通过两轮原生优化，产出两份结果，耗时约 11.72 秒和 4.77 秒。预编译 torch-scatter wheel 在 dgx56 缺 GLIBC_2.32，换用本机编译的 torch-scatter 2.1.2 后通过。临时 Python 依赖隔离在 /tmp，未修改现有解释器。 [最终结果](../../../outputs/five.oCmEMws5/4dhof-chairbottle/chunk_128/re_1/chairbottle_ace.pkl)

### 五条物理回放与成片

原仓用单张 A100 和一个 worker 跑完五条的 Stage 0 运动学、Stage 2 仿真、逐帧审计和视频。表中双指、搬运、碰撞、实际开爪均为运行回读。真实抓放以实际开爪和独立放稳为准，本轮 0/5 通过。冻结套件复用了清单内的 pair，单独重生成的新 HOT3D pair 见上面的 Stage 1 记录。

| 样本 | 帧数 | 双指接触帧 | 确认搬运行 | 碰支撑帧 | 实际开爪驱动帧／放稳次数 | 视频 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 456 耳机盒 | 300 | 229 | 109 | 15 | 0 / 0 | [原片对照](../../../outputs/five.oCmEMws5/456/execution/physics/source_and_sim.mp4) · [四视图](../../../outputs/five.oCmEMws5/456/execution/physics/four_views.mp4) · [头部](../../../outputs/five.oCmEMws5/456/execution/physics/robot_head.mp4) · [右腕](../../../outputs/five.oCmEMws5/456/execution/physics/robot_wrist.mp4) |
| Chairbottle | 592 | 562 | 88 | 0 | 0 / 0 | [原片对照](../../../outputs/five.oCmEMws5/chairbottle/execution/physics/source_and_sim.mp4) · [四视图](../../../outputs/five.oCmEMws5/chairbottle/execution/physics/four_views.mp4) · [头部](../../../outputs/five.oCmEMws5/chairbottle/execution/physics/robot_head.mp4) · [右腕](../../../outputs/five.oCmEMws5/chairbottle/execution/physics/robot_wrist.mp4) |
| EgoExplore ep4 | 310 | 295 | 268 | 0 | 0 / 0 | [原片对照](../../../outputs/five.oCmEMws5/ep4/execution/physics/source_and_sim.mp4) · [四视图](../../../outputs/five.oCmEMws5/ep4/execution/physics/four_views.mp4) · [头部](../../../outputs/five.oCmEMws5/ep4/execution/physics/robot_head.mp4) · [右腕](../../../outputs/five.oCmEMws5/ep4/execution/physics/robot_wrist.mp4) |
| HOT3D | 150 | 14 | 0 | 81 | 0 / 0 | [原片对照](../../../outputs/five.oCmEMws5/hot3d/execution/physics/source_and_sim.mp4) · [四视图](../../../outputs/five.oCmEMws5/hot3d/execution/physics/four_views.mp4) · [头部](../../../outputs/five.oCmEMws5/hot3d/execution/physics/robot_head.mp4) · [右腕](../../../outputs/five.oCmEMws5/hot3d/execution/physics/robot_wrist.mp4) |
| HOI4D | 269 | 119 | 0 | 3 | 0 / 0 | [原片对照](../../../outputs/five.oCmEMws5/hoi4d/execution/physics/source_and_sim.mp4) · [四视图](../../../outputs/five.oCmEMws5/hoi4d/execution/physics/four_views.mp4) · [头部](../../../outputs/five.oCmEMws5/hoi4d/execution/physics/robot_head.mp4) · [右腕](../../../outputs/five.oCmEMws5/hoi4d/execution/physics/robot_wrist.mp4) |

只有 Chairbottle 清单传入了注册的同源相机，另输出[源相机仿真第一视角](../../../outputs/five.oCmEMws5/chairbottle/execution/physics/source_camera_sim.mp4)。表中的头部和腕部来自仿真机载摄像头。三个 CPU 检查覆盖入口失败回传和接触窗口交接。 [五条运行回执](../../../outputs/five.oCmEMws5/results.json) · [CPU 检查日志](../../../outputs/five.oCmEMws5/cpu-smokes.log) · [42 个视频的逐帧解码记录](../../../outputs/five.oCmEMws5/video-decode-final.txt)

本轮主批次整理后约 164 MiB，另有 HOT3D 新 pair 交接约 710 KiB。成片、最终场景、阶段交接数据、判定和少量失败诊断保留。删除的是本次运行的可重建导出与五份和右腕逐字节相同的旧别名视频。456 和 7 号历史成功证据仍可从原索引打开。

## 3. 历史验收口径

**当前交接实际运行了一轮完整五样本，加一组入口和 Stage 1 的轻量检查。** 完整回合包含 Stage 0.0 和 Stage 2 各五条，约 8 分钟。轻量检查验证入口失败能否回传、输入哈希和窗口合并逻辑，独立记账。上轮已经另有两套公共物理搬运路径 A/B，它们留作历史证据。

下一次公共算法修改按两轮看，输入、pair、源帧和物理配置保持一致。

| 回合 | 验收任务 |
| --- | --- |
| A · 冻结基线 | 用本轮 `five.b80uelkZ`。同源帧比站位、腕部目标、实际下发和 PhysX 回读。一轮五条都出片。 |
| B · 修改后回归 | 同一入口再完整跑五条。只加一项共享算法改动，例如交互窗外联合选站位和朝向。先验最早的分层误差，再验双指、离台、碰撞、搬运、承重后开爪和独立放稳。五条都出片，有退化就保留原帧和对照。 |

每轮每条交 **Stage 0.0 和物理版的左原片右黑红四视图、机身 ZED、右腕**。从下一轮开始另交按注册后的原片相机轨迹渲染的仿真第一视角，和左原片右同源相机仿真的同步对照。对照用同一源帧或同一动作进度。每个视频须完整解码、帧数与逐帧 trace 一致，重点查看第一次失败前后。黑线是冻结 Stage 0 指垫参考，红线分别是运动学求解结果和物理实测结果。

有物理 trace 即使任务失败也要渲染。合成失败时从同一 trace 补合成。若运行在生成 trace 前中止，交已有阶段的视频和退出日志，写清哪一帧与哪一层阻断。应用通过仍需核对真实接触、搬运和落座，进程退出 0 单独记录。Stage 1 另以真实窗口完成写回、窗外等值和物理加载新 pair 为准，本轮套件复用了既有 pair。

## 4. 历史成片与判定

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
| 456 | [四视图](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_replay.mp4) · [机身](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_head.mp4) · [右腕](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/preflight/stage0_0_wrist.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/source_and_sim.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/robot_head.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/456/execution/physics/robot_wrist.mp4) |
| chairbottle | [四视图](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_replay.mp4) · [机身](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_head.mp4) · [右腕](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/preflight/stage0_0_wrist.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/source_and_sim.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/robot_head.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/chairbottle/execution/physics/robot_wrist.mp4) |
| ep4 | [四视图](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_replay.mp4) · [机身](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_head.mp4) · [右腕](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/preflight/stage0_0_wrist.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/source_and_sim.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/robot_head.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/ep4/execution/physics/robot_wrist.mp4) |
| hot3d | [四视图](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_replay.mp4) · [机身](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_head.mp4) · [右腕](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/preflight/stage0_0_wrist.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/source_and_sim.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/robot_head.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hot3d/execution/physics/robot_wrist.mp4) |
| hoi4d | [四视图](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_replay.mp4) · [机身](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_head.mp4) · [右腕](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/preflight/stage0_0_wrist.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/source_and_sim.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/robot_head.mp4) | [MP4](../../../../Real2SimGripper_artifacts/five.b80uelkZ/hoi4d/execution/physics/robot_wrist.mp4) |

[本轮运行回执](../../../../Real2SimGripper_artifacts/five.b80uelkZ/results.json) · [本轮运行参数](../../../../Real2SimGripper_artifacts/five.b80uelkZ/suite.json) · [公共命令与管线入口](README.md#五样本公共回归入口)


## 5. 相机、站位和耳机盒首抓复验

- `five.b80uelkZ` 只有 Chairbottle 传入了同源相机，有效观测 37/592。回读中它的 `T_ras_source_opencv` 有 37 个有效位姿，`T_world_source_opencv` 为 0；另外四条均为 0。四视图里的头部是 R1 的 ZED，独立旧名 `robot_fpv.mp4` 实际是右腕副本。该轮的 Stage 0.0 读入源相机用于诊断。在物理执行与视频合成这一段，源相机文件仅传给合成，执行打开了 `--no-head-ik`。源相机配准、约束接入和按该视角成片均待做。 [相机读取与渲染](../../../examples/r1_multicontact/render_multicontact.py#L160) · [执行与合成的参数交接](../../../examples/egoexplore/video_to_r1/run_pipeline.py#L595)
- 黑线取冻结 Stage 0 的 `T_world_pad` 平移，即重定向夹爪指垫中心。红线是物理实测指垫。Chairbottle 黑线与旧 pair 的目标逐元素相等，当前包明确记录源相机注册未经验证，场景比例为 1.0，并记有历史镜像标志。F30 实测底盘 XY 与旧站位指令仅差 0.13 mm。修复要从注册、尺度和站位输入查起，再验执行。 [黑线读取和源帧绑定](../../../examples/r1_multicontact/render_multicontact.py#L105)
- 456 首次腕相机碰桌 F47，双指接触 F71，F88 仿真物体净空 54.36 mm。持续搬运只确认 F89–102。F103 实测净空 49.07 mm，冻结参考净空 39.35 mm，参考净空检查阻断搬运。末段没有释放。其黑线到最终 pair 指垫位置偏差 P95 为 289.41 mm，需按注册、Stage 0、窗口改轨、下发、实测分别定位来源。 [Agent 原始回执和逐帧证据](../../../../Real2SimGripper_artifacts/five.b80uelkZ/REPORT.md)

下一轮先在 456 与 Chairbottle 做同帧相机回投，首要确认源视频身份、内外参、世界轴、米制比例、场景碰撞和黑线来源。Chairbottle 桌前站位用原片可见桌边和已注册的作业侧判定，规划先到位停稳。然后优先解决 456 的接近碰桌与离台后搬运中断，出同源相机第一视角和腕部逐帧证据。最后把注册后的相机和场景交接用同一入口回归五条。每条缺外参会单列为阻断。

## 6. 双手输入与阶段0快测

### 本次 2D 原片回投

| 片段 | 本次实际输入与证据 | 2D 视频 |
| --- | --- | --- |
| EgoExplore ep4，F531–840 | 两槽 EgoFound3R 拟合按真实源帧投回原片。左槽橙、右槽蓝，逐侧标观测和补帧。310 行的旧缓存按源帧交集只有 297 行覆盖当前回放，F828–840 显示缺失。部分可见左手为补帧，模型原始接触分数只做诊断。 | [MP4](../../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/ep4_2d_input.mp4) |
| HOT3D 002078，当前五样本用片 | 从官方 tar 读取两手 MANO 标注和 214-1 FISHEYE624。两侧各 150 帧标注，原镜头可见行左 138、右 150。图像与投影一起去鱼眼和转正，采用当前针孔裁切后至少有一个关节落入画面的行数为左 107、右 150。当前线上 pair 仍只有右手。 | [双手 GT MP4](../../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hot3d_002078_gt_both_2d.mp4) |
| HOT3D 002088，另一个双手诊断片 | 同一官方相机、源帧和关节定义比较 GT、EgoFound3R 与 ViDiHand2。底栏显示 EgoFound3R 接触候选。 | [三路 MP4](../../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hot3d_002088_gt_ef3r_vidihand_2d.mp4) |
| HOI4D 纸盒，F0–299 | 服务器当前序列有 300 张 RGB、原始和先验深度、摄像机重建参数及片段描述。当前物理包使用模型手轨迹与两处深度物体锚点。已找到一份 HaWoR 单轨的同帧源投影，手侧未验证。未在本地序列包中找到独立官方手侧和手物 3D 标签，不能当作 GT。 | [单轨诊断 MP4](../../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/hoi4d_2d_input.mp4) |

本次投影只看输入。ep4 的回投内部一致性以已保存的右手 UV 对照，绝对尺度仍须独立深度、物体尺寸和支撑面对齐。同片另有官方 `data/chunk-000/file-003.parquet`，按 `frame_index` 和 episode 元数据核对，F531–840 全部有两侧手套局部 21 点、腕 tracker 和触觉。左侧 62 帧、右侧 310 帧至少一块触觉区触发。2D 视频第三行显示对齐后的实测触觉区数量。触觉记录本身不提供对象 ID，连续右侧触觉仍要与小烧瓶运动及松手证据区分。相机 tracker 是近似视角参考，该 episode 的 `calibration.json` 内外参为 not_available，手套点在腕部局部系。因此可用官方双腕与触觉作独立快测，整手的绝对世界映射和相机回投仍需校准。HOI4D 的输入诊断用独立归档的 HaWoR 轨迹，不能直接代替当前冻结 pair 的逐帧埋点。 [诊断脚本](../../../../Real2SimGripper_artifacts/hand-input-2d.Yg5XV3Ka/render_input_audit.py)

### 定位单手、接触和跳变

本节审计的旧五样本 Stage 0 和执行 pair 均缺左手字段，因此该回放只跟随右手。当前代码已加入左手的 Stage 0 重组、冻结、预检，以及按手侧的 Stage 1 合并入口。Stage 2 可读 `T_world_pad_left`、`left_pad_valid`、`grip_left` 并添加另一侧为求解任务。数据接通和 HOI 原生后端的左右手端到端验收仍要分开记录。单手交互只选择局部 HOI 要优化的手；另一手的有效三维观测要继续进入 Stage 0、全身求解和渲染。 [重组入口](../../../scripts/stage0_trace.py#L116) · [Stage 0 预检](../../../scripts/stage0_render.py#L450) · [双臂执行字段](../../../examples/r1_multicontact/replay_multicontact.py#L459) · [接触窗手侧检查](../../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py#L283)

该历史轮次复用了既有 pair，未重新把 EgoFound3R 接触候选写入。HOT3D、HOI4D 清单已有历史拾取／落座候选帧，当前读取的窗口条目没有明确的手侧。其余三条本轮包未提供窗口条目。视频没有按原片确认、候选、仿真实测分别标记接触和移动；交付规范已在合同中更新。

冻结 Stage 0 的平滑实际行数为 456 **55/300**、Chairbottle **29/592**、ep4 **39/310**、HOT3D **17/150**、HOI4D **0/269**。HOI4D 的归档冻结报告中整段被近物保护遮住。456 仍有约 **103.7°** 的单帧指垫参考旋转（F127→128），ep4 最大位置步长 **52.4 mm**（F531→532），HOT3D 为 **66.5 mm**（F131→132）。这些是黑线输入自身的相邻步长。修复从身份、尺度、工具轴和原始／补帧段开始，随后重跑自由段平滑和同侧连续性。 [冻结及保护逻辑](../../../scripts/stage0_freeze.py#L80)

### 白色台面出处

本轮 ep4、HOT3D、HOI4D 的几何包未指定 `scene_visual`。ep4 的 `source_black_bench`、HOT3D 的 `stool/table`、HOI4D 的 `table` 由 `add_supports()` 依据几何清单的中心、尺寸和朝向生成浅色静态长方体，有真实物理碰撞，用作局部诊断支撑。白色地面来自场景初始化的 `add_ground(0)`，并有仿真默认墙。456 和 Chairbottle 使用 `final_scene_world.glb` 和分开的支撑碰撞体。 [支撑构造](../../../examples/r1_multicontact/replay_multicontact.py#L228) · [默认墙](../../../scripts/cb_large_range_sim.py#L61) · [地面初始化](../../../scripts/robotwin_r1_duck_grasp.py#L118)

### 下一次 Agent 3 的验收顺序

1. 从 HOT3D 002078 的官方双手、相机、罐姿与官方网格起跑，用最小经核对的支撑先验 Stage 0。002088 另作 GT／两种拟合的诊断。相机、手侧、尺度和 2D 原片投影先过，再接双腕的三维映射。
2. 用同一适配查 ep4 在绝对源帧上的拟合缺口、手侧和小烧瓶绑定。冻结官方双腕、手套和触觉做独立对照，标明相机内外参及手套到世界仍需核验。用 ViDiHand2 作为 3D 输入，EgoFound3R 独立供接触候选。更新左右手、接触窗和运动状态的交接后再进 R1。HOI4D 优先核对同一序列的官方手／物标注，当前单轨保留为拟合负例。
3. 同一入口逐阶段重跑。先验冻结 GT 输入的执行误差，再换生产链的观测对照。报告首个失败帧和证据源，交同源相机、全局仿真、腕部和原片拟合四视图。 [统一四宫格和快测合同](contract.md#7-双手2d-输入和-agent-3-快测)

## 7. 双手与 Stage 0 验收（2026-11-30 轮）

本轮 = 阶段三收口：把已验证的共享公共改动（HOT3D round8 A/B：A=approach band clamp `transport.approach_band_margin_m` 默认 0.008；B=torso PD 刚度 `ik.torso_pd_stiffness` 默认 12000；+ step1b `close_idx` guard，见 `$OUT/patches/ep4/`，三份 sha `09685b25/9924204e/86b14664`）在五样本上做**纯对照回归**，并为 HOT3D/ep4 收口四宫格与独立机位视频。仓库基线 `pipeline/agent3/stage2/replay_multicontact.py` 保持 `09685b25…` 只读，A/B 只经子进程副本注入（`test/stage2_ab/stage2/`，未跟踪）。

### 7.1 复现命令（dgx56，GPU 0）

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper_artifacts/agent3-after-layout.yixDAwsY/stage3
# control = 公共基线原样（只读）；regress = 基线 + A/B + guard
bash driver/launch.sh control  <repo>/pipeline/agent3/stage2/replay_multicontact.py   configs/mobile/mobile_suite.json both
bash driver/launch.sh regress  <repo>/test/stage2_ab/stage2/replay_multicontact.py configs/mobile/mobile_suite.json both
# 只写校验：configs/mobile/mobile_suite.json --check-inputs 通过；runner sha 保持 09685b25…
```

- 每条内部走 `video_to_r1.py --runner <runner> --runner-args '--contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik --config configs/mobile/mobile_physics_gates.json'`（与 A 版同接口），Stage 0.0 preflight 走 `stage0_render.py --ik-preflight`。
- 输出：`$OUT/stage3/{control,regress}/<case>/`（verdict/trace/four_views/robot_head/robot_wrist/source_and_sim + preflight）；四宫格 `$OUT/stage3/quadgrid/`；汇总 `$OUT/REPORT.md`。

### 7.2 效果（控制变量：control vs regress 仅 runner 补丁不同）

| 样本 | A/B 纯 effect（control→regress） |
| --- | --- |
| 456 | approach 碰撞 15→0；**release_events 0→1、release_drive@F265、measured_open@F265、settle_rest_verified 0→1**（首条达成承重后实际开爪+独立放稳验证） |
| chairbottle | hold 561→562、clearance 124→130mm（+）；release_authorized 1→0、target_to_measured 308→1478mm（副作用，§10 如实记录） |
| ep4 | **release_drive 0→1（@F838）、measured_open@F838、target_to_measured 26.5→14.3mm**（进 30mm 门） |
| hot3d | **approach 34.6→16.0mm（A 生效）、grasp force spike 97→370N（B 生效）**、target_to_measured whole 1497→1138mm |
| hoi4d | target_to_measured 44.8→**28.2mm**；A 消除 50mm 假离台瞬态 |

A/B 跨样本真实生效、无门值/产物回归（lift 50 / hold 40 未动，A 版与 `$BASE` 未改）；两样本（456/ep4）把"承重后开爪"从仅授权推进到实际执行。

### 7.3 限制（URDF 硬边界）

- 完整物理抓放 **0/5**：hot3d/hoi4d `lift_confirmed=false`（pad 无法 50mm 离台，object 掉台）；456/chairbottle/ep4 搬运/释放段仍不完全（仅 456 达成 `released_rest_verified=1`，chairbottle/ep4 settle=0）。
- 456/chairbottle/ep4/hot3d Stage 0.0 姿态 P95 超 12°（hoi4d 全过）；机头朝向（task_heading 30°–148°）无登记阈值，不作结论。
- HOT3D/ep4 源相机注册 BLOCKED（ep4 heldout 517.9mm/47.9°）→ 四宫格右上标 BLOCKED + R1 头载 ZED 第一视角代替（`zed_link`），独立第一视角/腕部/全局视频已产出。

### 7.4 证据与视频

- 四宫格：`$OUT/stage3/quadgrid/hot3d_quadgrid.mp4`、`ep4_quadgrid.mp4`（1280×960，同源帧同步，事件徽标 contact/lift/transport/release，BLOCKED 标注，BL 全局黑/红指垫）。
- 独立机位：`{hot3d,ep4}_firstperson_r1_zed.mp4`、`{hot3d,ep4}_wrist.mp4`、`{hot3d,ep4}_threesimviews.mp4`、对应 trace。
- 数据：`$OUT/stage3/analysis.json`（A/control/regress 逐 case 键值）、`$OUT/stage3/{control,regress}/<case>/execution/physics/verdict.json`、`multicontact_trace.npz`、`preflight/stage0_0_frame_errors.csv`（control 与 regress byte-identical）。
- 详细判定、逐帧表与副作用归因：`$OUT/REPORT.md`（2026-11-30 轮，§1-§11）。

## 2026-11-30 原仓实占与失败归档

在仓库根目录可用以下命令核对。du 默认不跟随目录软链接。具有多个硬链接的文件在一次 du 调用中只计算一次。

~~~bash
du -sh weights third_party examples archive inputs outputs
du -sh archive/failed-runs archive/legacy-root/results
~~~

| 项 | 实测占用 | 归属 |
| --- | ---: | --- |
| weights/ | 61 GiB | Qwen3.8-27B 约 52 GiB；VGGT 单文件约 4.3 GiB |
| archive/ | 32 GiB | 含约 23 GiB 中间帧、2.2 GiB 历史测试、1.2 GiB 失败运行 |
| third_party/ | 25 GiB | RAS 约 16 GiB，SAM3D 的 ss_generator.ckpt 和 slat_generator.ckpt 单文件约 6.3 和 4.6 GiB |
| examples/ | 22 GiB | 历史样本、观测、可重放资产和已链接的证据 |
| inputs/、outputs/ | 407 MiB、140 MiB | 五样本和模块冻结输入；当前回放、视频和阶段交付 |

归档保留原树和历史链接。以显式失败判定，或实测无离台、无搬运、无释放等可确认的物理失败作为依据。同一实验含通过的子试验时，单独归档失败数据。旧报告原路径仍能读到相同证据。历史样本缺少结论时保留原分类。旧 results 对应 archive/legacy-root/results/，约 2.5 GiB；历史桌面读取与复现仍依赖这批数据。

代码、测试与运行产物的归属以[根目录运行指南](../../../README.md)、[工具说明](../../../scripts/README.md)和[测试说明](../../../test/README.md)为准。

## 代表结果的保留和归档

[三类代表结果](../../../examples/README.md)分别归 examples/tabletop、examples/agent 和 examples/mobile。五个移动样本沿用 Stage 0/1/2；456 历史冻结正例单列，保留版本差异。输入和完整运行沿用 inputs、outputs。范围外的历史样本、一次性调试与拼错目录归 archive/sample-history/。此次迁走 15 棵目录，实际占用约 9.5 GiB；保留 40 份可独立取走的代表媒体和数据，约 53 MiB。历史源码或复现需要的数据保留在原工程或经相对链接读取。

## 无历史目录验收

在 dgx56 原仓根目录创建一次性 checkout。pipeline 和 configs 取正式代码，inputs 取正式输入，已安装模型、资产及 ffmpeg 只读复用。先不要放入 archive、examples、scripts 或已有 outputs。

~~~bash
SRC=$PWD
WORK=$(mktemp -d /tmp/r1-clean.XXXXXXXX)
cp -a pipeline configs "$WORK/"
for name in inputs third_party weights bin; do ln -s "$SRC/$name" "$WORK/$name"; done
cd "$WORK"
mkdir outputs
source pipeline/portable_env.sh
export R1_PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
bash pipeline/run_mobile_suite.sh check
"$R1_PY" pipeline/video_to_r1.py --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package inputs/agent3/hot3d-002078/original \
  --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json \
  --out outputs/merge --stages merge_pair
sha256sum outputs/merge/pair/paired_targets.npz
~~~

期望的冻结 pair SHA-256 是 eac9cb2bbaf1411ed296ceb12952f0b7576d537c4d2ef451e45db7be1385593d。inputs/agent3/hot3d-002078/source_receipt.json 记录模板和两窗原始资产哈希。原始几何文件保存在 provenance/；执行几何的唯一区别是网格引用改为随包相对地址。

在干净目录继续运行根 README 的桌面、Agent、五样本物理命令，以及 Agent 2 README 的 48 帧命令。Agent 2 双路推理需要可用 CUDA，模型 Agent 需要可用 VLM 服务。记录所用设备、输入、运行命令和真实 verdict；--no-vlm 只验证搜索工具和物理评估。

本次拆除历史目录后的实测、其他节点的结果、完整 pair 和复现证据在[目录隔离验收报告](../../../outputs/portable-verification.HifBNQdI/REPORT.md)。
