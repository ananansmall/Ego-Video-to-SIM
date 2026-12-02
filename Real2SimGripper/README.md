# Real2SimGripper

[Agent 1 场景配置与调用](docs/agent1/scene_setup.md) · [Agent 2 双手、接触与 HOI 后端](docs/agent2/hand_hoi_setup.md) · [Agent 3 新 pair 与物理回放](docs/agent3/r1_replay_setup.md)

[从 GitHub 或网盘恢复完整项目](docs/plan/RESTORE_README.md)

源码目录即 Real2SimGripper/。获取和恢复说明见[发布内容与归档](SOURCE_RELEASE.md)。

**单张 RTX A6000 用户**可从[单卡安装、冻结回放与显存记录](docs/agent3/SINGLE_GPU.md)开始。在 Ego-Video-to-SIM 中先进入 `Real2SimGripper/`，其余命令相同。

## 从干净的 Linux 克隆运行

[整个项目的阶段验收和后续计划](docs/plan/阶段验收与后续计划.md) · [十页思维导图 PDF](docs/plan/maps/pipeline-mindmaps.pdf) · [主管线图](docs/plan/maps/pipeline-handoff-map.png) · [桌面 7 原始成功关键帧](examples/tabletop/7/keyframes.png)。

下面的桌面例子使用仓内冻结 IK 与重建资产，重新执行 SAPIEN 物理步进。先准备 Python 3.10 的项目依赖和能运行 SAPIEN 的 Linux 机器。先按 [新服务器安装指南](docs/INSTALL.md) 安装环境。新运行的结果以其输出 verdict 为准。

```bash
git clone https://github.com/ananansmall/Real2SimGripper.git
cd Real2SimGripper
export PYTHON="$(command -v python)"
bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim
bash examples/tabletop/7/run_frozen_replay.sh
```

[原历史判定](examples/tabletop/7/verdict.json) · [逐帧数据](examples/tabletop/7/physics_frames.csv) · [仿真和原片](examples/tabletop/7/source_and_sim.mp4)。GitHub 自带 456、Chairbottle、HOT3D、HOI4D 的运行输入，以及 ep4 的轨迹和资产。五样本一起运行时，按输入清单恢复已授权的 ep4 原片即可。每项输入、外部文件哈希与数据许可见 [inputs/README.md](inputs/README.md)。只复核已有包的动力学可执行 `bash pipeline/run_mobile_suite.sh physics 1`。新目标从 `both` 进入，遇到未批准的接触窗、站位或关节轨迹会记录阻塞。更多环境说明见 [dependencies](pipeline/dependencies/README.md)。


给负责测试和交接的 Agent：[实验怎么设计、哪些产物能进入下一阶段](docs/workflow/agent_review.md)。

从服务器项目根目录运行。看代表视频用 [examples](examples/README.md)，查每次运行用 [outputs](outputs/README.md)。

## 运行五个冻结样本

在服务器 Bash 中执行。第一条检查清单和输入哈希，第二条串行运行运动学预检并依据批准证据决定能否进入下游。需要已安装的 R1 与 Pink 环境。

~~~bash
# 在 Real2SimGripper 项目根目录执行
bash pipeline/run_mobile_suite.sh check
bash pipeline/run_mobile_suite.sh both 1
~~~

终端会打印本次输出目录，默认在 outputs/regression/five.*。每个样本的 preflight/ 保存运动学结果，execution/physics/ 保存物理 trace、verdict 和视频，execution/report/ 保存逐帧误差。可单独使用 preflight 或 physics 替代 both。退出码表示程序执行状态，物体是否抓起、搬运和放稳需看 verdict 和 trace。[五样本冻结输入配置](configs/mobile/mobile_suite.json) · [批跑实现](pipeline/validate_mobile_suite.py)

五条冻结回归使用已有 pair。标注、推断和代理支撑的逐样本区别，以及独立测试 Agent 3 的顺序，见[移动管线与验收](docs/workflow/mobile/README.md)。

## 用同一条真实接触窗复现 HOT3D Stage 1

以下命令在上述仓库根目录执行。它从已配准的原始包和接触证据重新生成执行 pair，结果在本次目录的 pair/。

~~~bash
source pipeline/portable_env.sh
R1_PY="$(command -v python)"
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

新原片从同一 video_to_r1.py 入口分阶段处理。需要同源样本配置、原始重定向包和接触窗资产。Agent 1 的 RAS、Agent 2 的 ViDiHand2、EgoFound3R、AGILE 和 4D-HOF 环境及具体命令见[目录与复现说明](docs/workflow/mobile/LAYOUT_AND_VALIDATION.md)。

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

## legacy 和 archive 怎么用

legacy 表示历史实现或旧调用方式。scripts/legacy_examples/ 中保留旧 EF3R、批处理和导出工具；test/legacy_mocap/ 用于复现旧 mocap 检查。复查这些实验时，使用原报告中的命令。archive/ 保存历史输入、失败记录和旧报告。正式运行从上面的公共入口开始。

[目录归属](docs/workflow/repository_layout.md) · [完整管线与三路交接](docs/workflow/agent_handoffs.md) · [历史成功范围](docs/success/README.md) · [变更日志](docs/archive/CHANGE_LOG.md)

移动仿真的相机验收、默认冻结路线与主动相机 IK 的对照命令见 [Agent 3 使用说明](docs/agent3/agent3_README.md#相机与全身-ik-怎么一起验)。运行输出中的 `camera_follow.mp4` 可在相同源帧对照原片、仿真场景和机器人头部视野。

完整父仓集成和额外的 RoboTwin 实验脚本见 [Ego-Video-to-SIM 发布分支](https://github.com/ananansmall/Ego-Video-to-SIM/tree/release/real2sim-pipeline-20261202)。
