# Real2SimGripper

从服务器项目根目录运行。看代表视频用 [examples](examples/README.md)，查每次运行用 [outputs](outputs/README.md)。

## 在 dgx56 运行五个冻结样本

在服务器 Bash 中执行。第一条检查清单和输入哈希，第二条串行运行运动学预检以及物理、审计、渲染和报告。需要已安装的 R1 与 Pink 环境。

~~~bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
bash pipeline/run_mobile_suite.sh check
bash pipeline/run_mobile_suite.sh both 1
~~~

终端会打印本次输出目录，默认在 outputs/regression/five.*。每个样本的 preflight/ 保存运动学结果，execution/physics/ 保存物理 trace、verdict 和视频，execution/report/ 保存逐帧误差。可单独使用 preflight 或 physics 替代 both。退出码表示程序执行状态，物体是否抓起、搬运和放稳需看 verdict 和 trace。[五样本冻结输入配置](configs/mobile/mobile_suite.json) · [批跑实现](pipeline/validate_mobile_suite.py)

## 用同一条真实接触窗复现 HOT3D Stage 1

以下命令在上述仓库根目录执行。它从已配准的原始包和接触证据重新生成执行 pair，结果在本次目录的 pair/。

~~~bash
source pipeline/portable_env.sh
R1_PY="$HOME/miniconda3/envs/embodiedgen/bin/python"
mkdir -p outputs/experiments
BATCH=$(mktemp -d "$PWD/outputs/experiments/stage1.XXXXXXXX")
RUN="$BATCH/hot3d-002078"
"$R1_PY" pipeline/video_to_r1.py \
  --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package inputs/agent3/hot3d-002078/original \
  --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json \
  --out "$RUN" --stages merge_pair
~~~

新原片从同一 video_to_r1.py 入口分阶段处理。需要同源样本配置、原始重定向包和接触窗资产。Agent 1 的 RAS、Agent 2 的 ViDiHand2、EgoFound3R、AGILE 和 4D-HOF 环境及具体命令见[目录与复现说明](docs/workflow/mobile/LAYOUT_AND_VALIDATION.md)。

## 桌面与 Agent 指导实验

在 dgx56 原仓根目录使用同一桌面任务。每次调用在 outputs/ 下创建独立的 episode 目录；需要指定目录时设置 R1_OUTPUT_DIR。inputs/tabletop/7/ 保存 GLB、MANO、原片、相机和已经烘好的渲染/碰撞资产。

~~~bash
source pipeline/portable_env.sh
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
"$PY" pipeline/tabletop/pipeline.py configs/tabletop/duck_to_plate.json
"$PY" pipeline/vlm/agentic_agent.py --task configs/tabletop/duck_to_plate.json --budget 2
~~~

模型指导需要可用的 VLM 服务和设备。显式传 --no-vlm 可以独立检查同一搜索工具和物理评估；可用 --initial-cache inputs/vlm/with_gt_cache.json 传入历史候选，缓存仍按代码和配置指纹匹配。桌面、Agent 和移动的共享场景/机器人模块在 [pipeline/shared/](pipeline/shared/)。


## Agent 1 场景重建

~~~bash
source pipeline/portable_env.sh
export RAS_PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
export RAS_MAX_FRAMES=8 RAS_CATEGORIES="$PWD/inputs/agent1/456_scene_categories.json"
RUN=$(mktemp -d "$PWD/outputs/scene.XXXXXXXX")
"$RAS_PY" pipeline/video_to_r1.py --video inputs/frozen/456/456483158.mp4 --out "$RUN" --stages ras_map ras_mainv3
~~~

## Agent 2 双手与接触

~~~bash
source pipeline/portable_env.sh
export EF3R_PY=/home/linzhengan/miniconda3/envs/vggt-omega/bin/python
export VIDIHAND2_PY=/cto_studio/linzhengan/home/miniconda3/envs/vidihand/bin/python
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
