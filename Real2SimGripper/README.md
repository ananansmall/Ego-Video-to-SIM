# Real2SimGripper

[接手计划与真实代码入口](docs/plan/CLOSEOUT.md#接手后的实施顺序与验收条件) · [六个 Agent 的文件级交接](docs/workflow/agent_handoffs.md#六个-agent-的文件级输入输出) · [GitHub 与网盘恢复](docs/plan/CLOSEOUT.md#从哪里恢复)
[直接看效果 · R1 原片回投、移动抓放与光照对照 GIF](examples/README.md) · [六个 Agent 成功、失败与下一步](docs/plan/agent_acceptance.md#六个-agent-的展示与后续计划)


把第一人称视频中的手、物体和相机轨迹映射到 R1，在物理仿真中检查机器人能否夹起、搬运、承重后开爪并放稳。首次部署从仓内的桌面 7 开始；它已有场景和 IK，可以先验证本机的物理执行与渲染环境，再运行移动管线。

**接手项目先读[当前执行计划](docs/plan/README.md)**，里面按优先级说明已验证的环节、HOT3D 和 456 的具体阻塞，以及五样本下一轮的交付标准。

**只想尽快跑一次测试？** [最少环境快速测试（附命令、实现位置和预期结果）](docs/INSTALL.md)从系统 Python 开始。桌面 7 真实物理与 HOT3D 单窗合并可共用一个 R1 环境。

**本分支 `agent456`** 承接后续的仿真增强、外部评测及 Sim2Real 预研。先看[Agent 1–6 指标与最终交付](docs/plan/delivery.md)，再看[7 号原始回放和扰动是如何判分的](docs/plan/deepplan/evaluation.md)。其中 A4–6 的扩展指标为项目拟定口径，RoboTwin 保留官方任务评分。

六个 Agent 的代码、输入和交付可从[管线总览](docs/00_管线总览.md)逐项查看，文件名与下游接收方见[交接契约](docs/workflow/agent_handoffs.md#六个-agent-的文件级输入输出)。一个 episode 的实际字段、7 号 HDF5 样例和读回命令见 [Agent 5 数据与评测](docs/plan/deepplan/agent5_robotwin_eval.md)。

已有可直接下载的[历史冻结移动操作样例](outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)：Chairbottle 在一个 episode 内完成桌面首抓、木椅释放和重抓、白椅释放，附四个同步视频、物理时间和逐帧读回命令。

**想单独测 Agent 3–6？** 优先从[双桌水杯最终验收与复现](outputs/experiments/cup-waypoint-motion-20261204/REPORT.md)开始。它直接提供仿真场景、动态杯、手部目标和底盘航点，可跳过 Agent 1、2。近桌版有 Agent 4 落点变体，加宽版用来回归公共执行、HDF5 交付和独立重放。报告列出各 Agent 的入口、命令和验收证据。 [短距、长距、高低桌和 456 耳机盒对照](outputs/experiments/mobile-station-matrix-20261204/REPORT.md)。

## 从发布分支开始

使用 Linux、Bash 和 Python 3.10，在有 NumPy、SciPy、trimesh、Pillow、OpenCV 和 h5py 的环境中运行下面的检查。已有兼容环境可直接执行最后一行；新机器可先建一个轻量环境。首次克隆会下载随仓示例和视频。

~~~bash
git clone --depth 1 --branch agent456 --single-branch https://github.com/ananansmall/Real2SimGripper.git
cd Real2SimGripper
python3.10 -m venv .venv-release
source .venv-release/bin/activate
python -m pip install -r pipeline/dependencies/requirements-release-checks.txt
R1_PY="$(command -v python)" bash test/pipeline/run_release_smoke.sh
~~~

全部通过时，终端会显示覆盖六个 Agent 的 10 行 PASS，并打印本次 `outputs/regression/release-check.*/` 目录。首个失败的命令会以非零状态退出。覆盖范围是 A1/2 数据交接夹具、A3 新旧包交接及已发布五条物理记录、A4 白椅变体构建、A5 真实 HDF5 与视频读回、A6 名义相机轴。整套检查可在 CPU 上执行，无需模型权重。重跑真实动力学时使用下文的 R1 环境。[发布检查及证据](outputs/regression/release-20261203/REPORT.md) · [五条物理结果与视频](outputs/experiments/mobile-iteration-20261203/REPORT.md)

| 拿到什么开始 | 谁负责 | 交给谁 |
|---|---|---|
| 原片、深度及同帧相机 | [A1 米制场景与支撑](docs/agent1/agent1_README.md) | A2、A3 |
| 同片双手观测与相机配准 | [A2 双手与确认接触窗](docs/agent2/agent2_README.md) | A3 |
| 同源场景、双手、物体和窗口，或已登记的冻结对照 | [A3 Stage 0/1/2 与移动物理](docs/agent3/agent3_README.md) | A4、A5 |
| 有明确成功范围的基线回合 | [A4 仿真增强与换位](docs/agent4/agent4_README.md) | A5 |
| A3 基线或 A4 变体的 trace、场景和视频 | [A5 Episode 与独立评测](docs/agent5/agent5_README.md) | 数据消费者、A6 |
| Episode、设备标定与同步日志 | [A6 相机、时序与 Sim2Real](docs/agent6/agent6_README.md) | 标定结果交 A3，实测扰动范围交 A4 |

表中链接进入各 Agent 的调用说明，包含运行命令、成功与失败 GIF，以及每个示例的原始证据。阶段职责和交接由对应的设计文档说明。各页末尾的任务可以直接派给相应 Agent。[六个 Agent 预览总览](outputs/showcase/agents/contact-sheet.png) · [后续优先级、启动条件与验收顺序](docs/plan/README.md)

## 第一次使用，按这个顺序走

| 顺序 | 操作 | 看见什么才继续 |
|---|---|---|
| 1 · 取得代码 | 单独使用可克隆本仓。从 Ego-Video-to-SIM 调用时先核对其收录的子项目版本；本页的发布检查以独立仓 `agent456` 为准。下面所有命令从含 `pipeline/` 和 `inputs/` 的项目根目录执行。 | `test -f pipeline/video_to_r1.py` 成功。 |
| 2 · 配置机器 | 按[快速测试 B](docs/INSTALL.md)复用或安装一个 R1 环境并导出解释器。Pink 在运行需要它的移动物理时再配。 | Vulkan 能枚举 NVIDIA 设备，R1 Python 导入检查通过。 |
| 3 · 跑第一条物理 | 运行下节桌面 7。随仓提供冻结场景、IK 和输入哈希。 | 本次生成的 trace、逐帧表和 verdict 可读。用 verdict 单独判断抓放质量。 |
| 4 · 验移动执行 | 恢复 ep4 原片后，按下文运行五样本 `check`。先选 `physics 1` 复核冻结包；要验新交互用 `both 1`。单卡每次只跑一个样本。 | 输入核验显示 5 条；在新批次的 results.json 逐条查看执行状态。 |
| 5 · 接自己的原片 | 按下表走三个 Agent，保存同一原片、源帧、手侧、物体 ID 和尺度。新片还需同源样本配置、原始重定向包及经确认的接触窗。 | 本片配准通过，新 pair 与实际加载哈希对应后，才用物理结果评估本片。 |

## 按工作内容找文档

| 你要做什么 | 从哪里开始 | 应该交付什么 |
|---|---|---|
| 准备场景和实物 | [Agent 1 场景与相机](docs/agent1/scene_setup.md) | 同片场景、相机和坐标变换，交给手部配准与物理执行 |
| 从手到局部交互 | [Agent 2 双手与 HOI](docs/agent2/hand_hoi_setup.md) | ViDiHand2 双手观测、EgoFound3R 接触候选、注册结果、经确认窗口及原生优化结果 |
| 让 R1 跟随并抓放 | [Agent 3 新 pair 与物理回放](docs/agent3/r1_replay_setup.md) | 同源目标、预检、执行包，以及双指接触、离台、承重开爪和撤腕的实测记录 |
| 判断本轮成果或接手下一轮 | [当前执行计划](docs/plan/README.md) · [上一版阶段计划](docs/plan/阶段验收与后续计划.md) · [本次输出怎么读](outputs/README.md) | 区分历史结果、冻结回放、新轨迹；逐样本记录通过、失败或首个阻塞 |
| 看全貌或恢复历史资料 | [思维导图 PDF](docs/plan/maps/pipeline-mindmaps.pdf) · [恢复说明](docs/plan/RESTORE_README.md) · [发布范围](SOURCE_RELEASE.md) | 对应版本的源码、输入和归档；大文件按恢复清单准备 |

## 从干净的 Linux 克隆运行

如果已下载父仓并进入其中的 Real2SimGripper 目录，直接从环境安装开始。单独下载项目使用：

~~~bash
git clone --depth 1 --branch agent456 --single-branch https://github.com/ananansmall/Real2SimGripper.git
cd Real2SimGripper
~~~

完成上表第 2 步后，在同一 Bash 会话运行：

~~~bash
sha256sum -c examples/tabletop/7/FROZEN_INPUTS.sha256 &&
bash examples/tabletop/7/run_frozen_replay.sh &&
"$R1_PY" -m json.tool examples/tabletop/7/portable-rerun/verdict.json
~~~

随仓的[历史原片与仿真视频](examples/tabletop/7/source_and_sim.mp4)可先打开看动作。本次运行的数据写入 `examples/tabletop/7/portable-rerun/`。重点看 `frames`、`physics_substeps`、`first_lift_with_bilateral_source_frame`、`measured_open_source_frame`、`final_15_frame_drift_mm` 和 `training_data_pass`。留存的独立复跑执行了 113 帧、941 个物理子步，完成了夹起、离台和开爪；末段漂移 3.801 mm，因此该次训练判定为 false。[复跑判定](docs/plan/validation/tabletop7-fresh-verdict.json) · [历史短窗判定](examples/tabletop/7/verdict.json)

## 运行五个冻结样本

输入 check 可直接用系统 Python；执行移动物理前按[单卡手册](docs/agent3/SINGLE_GPU.md)设置 R1_PY、PINK_PYTHON 和 R1_RUN_ROOT。GitHub 包含四条原片和五条的冻结计算输入；第五条 ep4 需按[输入清单](inputs/README.md)恢复并核验。先检查文件，再选择一种运行方式。

~~~bash
bash pipeline/run_mobile_suite.sh check
~~~

- **复核已保存的执行包**：运行 `bash pipeline/run_mobile_suite.sh physics 1`。允许直接评估接触、离台和落座。
- **验证修改后生成的新轨迹**：运行 `bash pipeline/run_mobile_suite.sh both 1`。先做运动学预检，批准后合并 Stage 1，再验证新 pair 和执行初值；若受阻，从本次 results.json 的 promotion_blockers 查原因。
- **只排查运动学**：运行 `bash pipeline/run_mobile_suite.sh preflight 1`。此时红线来自 FK；进入物理回放后才有实际机器人回读。

终端打印本批次目录。视频、逐帧表与物理判定的阅读顺序见[输出说明](outputs/README.md)。[冻结配置](configs/mobile/mobile_suite.json) · [执行代码](pipeline/validate_mobile_suite.py)

## 用同一条真实接触窗复现 HOT3D Stage 1

以下命令在上述仓库根目录执行。它从已配准的原始包和接触证据重新生成执行 pair，结果在本次目录的 pair/。

~~~bash
source pipeline/portable_env.sh
export R1_PY="$(conda run -n r1-physics which python)"
export PINK_PYTHON="$(conda run -n pink which python)"
mkdir -p outputs/experiments
BATCH=$(mktemp -d "$PWD/outputs/experiments/stage1.XXXXXXXX")
RUN="$BATCH/hot3d-002078"
"$R1_PY" pipeline/video_to_r1.py \
  --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package inputs/agent3/hot3d-002078/original \
  --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json \
  --execution-events inputs/agent3/hot3d-002078/windows/execution_events.json \
  --out "$RUN" --stages merge_pair
~~~

隔离接触窗时，在上述命令加入 `--contact-windows-only` 并指定新的输出目录。默认命令另外包含接近和撤出过渡。两种模式的 SHA 和验收见 [Agent 3 使用说明](docs/agent3/agent3_README.md)。

上述事件文件登记了同一视频中经核对的一次右手抓放。合并时从该 Stage 0 重新求全身 IK，把初值、物体系夹持面和源帧写入 pair 目录，原 paired_targets.npz 保留相同内容。仅验 AGILE 窗口合并时可省略 --execution-events。实际物理执行与文件检查见 [Agent 3 使用说明](docs/agent3/agent3_README.md)。

新原片从同一 video_to_r1.py 入口分阶段处理。需要同源样本配置、原始重定向包和接触窗资产。Agent 1 的 RAS、Agent 2 的 ViDiHand2、EgoFound3R、AGILE 和 4D-HOF 环境及具体命令见[各 Agent 入口](docs/00_管线总览.md)、[运行依赖](pipeline/dependencies/README.md)及[原片分段复现](docs/plan/456-final.md)。

## 桌面与 Agent 指导实验

在项目根目录运行桌面任务。每次调用在 outputs/ 下创建独立的 episode 目录；需要指定目录时设置 R1_OUTPUT_DIR。inputs/tabletop/7/ 保存 GLB、MANO、原片、相机和已经烘好的渲染/碰撞资产。

~~~bash
source pipeline/portable_env.sh
PY="$(command -v python)"
"$PY" pipeline/tabletop/pipeline.py configs/tabletop/duck_to_plate.json
"$PY" pipeline/vlm/agentic_agent.py --task configs/tabletop/duck_to_plate.json --budget 2
~~~

模型指导需要可用的 VLM 服务和设备。显式传 --no-vlm 可以独立检查同一搜索工具和物理评估；可用 --initial-cache inputs/vlm/with_gt_cache.json 传入历史候选，缓存仍按代码和配置指纹匹配。桌面、Agent 和移动的共享场景/机器人模块在 [pipeline/shared/](pipeline/shared/)。


## Agent 1 场景重建

~~~bash
source pipeline/portable_env.sh
export RAS_PY="$(command -v python)"
export RAS_MAX_FRAMES=8 RAS_CATEGORIES="$PWD/inputs/agent1/456_scene_categories.json"
RUN=$(mktemp -d "$PWD/outputs/scene.XXXXXXXX")
"$RAS_PY" pipeline/video_to_r1.py --video inputs/frozen/456/456483158.mp4 --out "$RUN" --stages ras_map ras_mainv3
~~~

## Agent 2 双手与接触

~~~bash
source pipeline/portable_env.sh
export EF3R_PY="$(conda run -n egofound3r which python)"
export VIDIHAND2_PY="$(conda run -n vidihand2 which python)"
RUN=$(mktemp -d "$PWD/outputs/hand.XXXXXXXX")
"$EF3R_PY" pipeline/video_to_r1.py --video inputs/agent2/hot3d-002088/hot3d-48f.mp4 --out "$RUN" --stages ef3r vidihand2
~~~

## 目录图

~~~text
Real2SimGripper/
├── pipeline/                   正式代码与运行入口
│   ├── agent1/                 场景与物体重建
│   ├── agent2/                 双手、接触与 HOI
│   ├── agent3/
│   │   ├── stage0/             重定向与运动学
│   │   ├── stage1/             接触窗合并
│   │   └── stage2/             物理回放和渲染
│   ├── tabletop/               桌面抓放与鸭子网格处理
│   ├── vlm/                    Agent 指导实验
│   └── shared/                 共用 R1 建场、机器人和物理工具
├── scripts/
│   ├── analysis/                通用诊断和产物处理
│   ├── maintenance/             工程维护
│   ├── legacy_examples/         旧实验实现
│   └── compat/                  仍有旧路径需求的转发
├── test/                        公共入口、桌面回归和历史实验
│   ├── pipeline/                公共入口检查
│   ├── tabletop/                桌面回归
│   ├── stage2_ab/               历史执行策略对照
│   ├── legacy_mocap/            旧 mocap 批处理
│   └── history/ee17/            第 17 组漏斗抓放复现
├── inputs/                      原片、标定与冻结输入
├── configs/                     选样清单和执行参数
├── outputs/                     批次、视频和本次运行证据
├── examples/                    精选展示及旧样本复现入口
├── third_party/                 上游代码与机器人资产
├── weights/、bin/               模型权重和视频工具
├── docs/
│   └── workflow/                管线交接和目录说明文档
└── archive/                     旧报告和复现资产
~~~

每个 Agent 的专项检查在各自的 test/checks/，交付要求和最新结果也随该 Agent。公共工具出现专属逻辑时，由对应 pipeline 模块拥有实现，通用工具只调用它。

## 修改与交付

| 要修改的部分 | 输入输出与测试报告 |
| --- | --- |
| 场景建图、物体网格 | [Agent 1 使用说明](docs/agent1/agent1_README.md) · [测试与交付](pipeline/agent1/test/REPORT.md) |
| 双手观测、注册、接触窗 | [Agent 2 使用说明](docs/agent2/agent2_README.md) · [测试与交付](pipeline/agent2/test/REPORT.md) |
| Stage 0 重定向、Stage 1 合并、Stage 2 物理执行 | [Agent 3 使用说明](docs/agent3/agent3_README.md) · [测试与交付](pipeline/agent3/test/REPORT.md) |

双桌移动抓放的手部输入、物理结果和 HDF5 复现命令见[手部 3D 输入测试](outputs/experiments/hand-input-cup-20261204/REPORT.md)。 [途中航点与双手观测扰动](outputs/experiments/cup-waypoint-motion-20261204/REPORT.md)记录两处新航点、分层 IK 误差和物理结果。

想验证真实源手能否操作新生成的物体，可复现 [HOT3D 单手与圆柱代理](outputs/experiments/observed-hand-object-20261204/REPORT.md)。

## legacy 和 archive 怎么用

legacy 表示历史实现或旧调用方式。scripts/legacy_examples/ 中保留旧 EF3R、批处理和导出工具；test/legacy_mocap/ 用于复现旧 mocap 检查。复查这些实验时，使用原报告中的命令。archive/ 保存历史输入、失败记录和旧报告。正式运行从上面的公共入口开始。

[目录归属](docs/workflow/repository_layout.md) · [完整管线与三路交接](docs/workflow/agent_handoffs.md) · [历史成功范围](docs/success/README.md) · [变更日志](CHANGE_LOG.md)

移动仿真的相机验收、默认冻结路线与主动相机 IK 的对照命令见 [Agent 3 使用说明](docs/agent3/agent3_README.md#相机与全身-ik-怎么一起验)。运行输出中的 `camera_follow.mp4` 可在相同源帧对照原片、仿真场景和机器人头部视野。

完整父仓集成和额外的 RoboTwin 实验脚本见 [Ego-Video-to-SIM 发布分支](https://github.com/ananansmall/Ego-Video-to-SIM/tree/release/real2sim-pipeline-20261202)。
