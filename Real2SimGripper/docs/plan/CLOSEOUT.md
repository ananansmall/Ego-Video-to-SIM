# Real2SimGripper 收尾与恢复

归档日期 2026-12-06。行为代码与最近验收冻结在 `0f6fb92f3fff78911383523cf277e5ff22e68a0a`。本次只核对仓库、文档、归档和已有证据。仿真、测试、训练及发布后新环境复跑沿用各自的历史记录。

## 从哪里恢复

| 来源 | 用途 |
| --- | --- |
| 独立仓 `agent456` | 当前 Agent 1–6 的主恢复入口。保留独立可读的六个 Agent 代码目录、配置、R1 回放、RAS 项目修改、RoboTwin 适配、测试、计划和代表产物。[分支与安装入口](https://github.com/ananansmall/Real2SimGripper/tree/agent456) · [安装说明](../INSTALL.md) · [A6000 单卡手册](../agent3/SINGLE_GPU.md) |
| 独立仓 `main` | 较早的稳定发布，在本次核对中远端为 `6e7eb95862159c842a8df7dc9cc264ac3905eed6`。 |
| 父仓 Ego-Video-to-SIM | 父仓的 `main` 与原发布分支在核对时均为 `9b21986358f980b7b5461de0e437bde6648458cd`，对应以前的父仓集成版本。需要本次行为版本时使用独立仓的 `agent456`。[父仓集成](https://github.com/ananansmall/Ego-Video-to-SIM/tree/release/real2sim-pipeline-20261202) |
| 百度网盘完整交付 | `Real2SimGripper-百度网盘完整交付-20261206` 的三个独立 ZIP 对应行为版本 `97dc2b7`。01 含全部发布源码、计划、冻结输入、74 个 GIF 和补充原始回读，02、03 含其余实验产物。三包解压到同一目录，最新说明以 `agent456` 为准。历史备份、公开及受许可模型按各自来源恢复。[恢复手册](RESTORE_README.md) · [权重清单](../../pipeline/dependencies/requirements-weights.txt) |

## 计划、代码和验收的对应关系

| 环节 | 已保留 | 恢复后从哪里继续 |
| --- | --- | --- |
| Agent 1 场景 | RAS 和场景交接代码，保留操作对象、世界系、重力、几何与支撑定义的验收。 | 原片的新重建先校准场景、相机和手的统一尺度，还需核实动态物体与支撑碰撞。[用法](../agent1/agent1_README.md) |
| Agent 2 双手与 HOI | ViDiHand2 双手输入、EgoFound3R 接触证据，以及 AGILE/4D-HOF 接触窗接口。保留官方点位与重建输入的来源区分。 | 原片先回投手侧和物体 ID，确认接触窗与窗外一致性，再交 Agent 3。HOT3D 小窗使用官标的实验单独登记。[用法](../agent2/agent2_README.md) |
| Agent 3 移动执行 | Stage 0 前运动学验收、Stage 0 空载跟随、Stage 1 生成可执行交互 pair、Stage 2 连续 SAPIEN 动力学。保留冻结输入、实测状态和失败门控。 | 普通原片需要接通前两路输入。双桌杯可独立覆盖后半段，HOT3D 快照可测双夹爪触物。五条真实原片按同一入口重新验收。[用法](../agent3/agent3_README.md) · [三路交接](../workflow/agent_handoffs.md) |
| Agent 4 仿真变体 | 已有从冻结示范派生摆放、距离、高度、摩擦和输入扰动的代码与对照记录。双桌杯远高组合有完整物理和回放记录。 | 用已过物理的示范做父回合，记录变化条件、种子和同口径结果。扩大样本规模与增强训练收益属于下一阶段。[用法](../agent4/agent4_README.md) · [计划](deepplan/agent4_sim_augmentation.md) |
| Agent 5 回合交付和评测 | HDF5 读回、视频与时序对齐、完整回合的交付规范，以及 RoboTwin 适配代码和评测方案。 | 验证过的回合可用于后续训练导出。RoboTwin 官方策略成绩需要独立运行证据。[用法](../agent5/agent5_README.md) · [计划](deepplan/agent5_robotwin_eval.md) |
| Agent 6 重放与 Sim2Real | 已有依照原时钟重新下发已记录指令的仿真验证。实机接口、标定和验收计划保留。 | 仿真零差值仅对应同场景、同初态、同指令的重放。实机需要相机、关节、底盘与物体的同步标定记录。[用法](../agent6/agent6_README.md) · [计划](deepplan/agent6_sim2real.md) |

计划入口继续沿用 [主计划](README.md)、[验收任务与分工](agent_acceptance.md)、[指标、HDF5 和交付字段](delivery.md)、[后续实验](deepplan/README.md)及[已有思维导图](maps/pipeline-mindmaps.pdf)。各 Agent 的 README 保留运行方法。成功、失败和复现命令保留在各自的 REPORT、test 和历史目录。GV0 坐标诊断、人体先验、训练导出和实机路线均保留为各自的计划或实验。 [阶段计划](阶段验收与后续计划.md) · [人体先验对照计划](egocentric_body_ab.md) · [目录与职责](../workflow/repository_layout.md)

## 最近的更改和效果

| 行为提交 | 改动与已有证据 |
| --- | --- |
| `e2e1803` | 接入有同源证据的源相机 XY 与朝向，用机器人构型决定头部高度。Chairbottle 复核发现重建与手链仍有尺度和注册问题。木椅释放重抓已在部分回合通过，最新叠加候选未证实白椅最终开爪放稳。该样本停在已记录状态。[Chairbottle 证据](../../outputs/experiments/observed-hand-object-20261204/REPORT.md) |
| `1b7622b`、`7a16fec` | 同一独立手轨迹和杯场景跑通 SAPIEN 到 HDF5；撤腕改成上一控制周期连续解。原桌距和 3.20 m／0.80 m 远高组合都通过承重后开爪和独立放稳 1 秒。 |
| `603ad64`、`0f6fb92` | 放置前联合选底盘朝向、腕部可达和机头构型，按平移进度接入工位调整。双桌杯由 0/41 到 62/62 下放至开爪控制行可见杯子，开爪只有 24 像素，杯心仍在画面之外。最终 250 Hz 下旋转关节最小机械余量 +0.00649°，杯子独立放稳 1 秒，HDF5 74/74，直接重放 14,100 个子步。[双桌杯报告](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md) |
| `0f6fb92` HOT3D | 整段辅助左手候选的左夹爪实际触物为 0。保留同一轨迹的实测初态及右臂、底盘命令，左臂局部重解后，446 子步中 234 个双夹爪同时触同一圆柱，最长连续 0.280 秒。左侧一个指垫参与，未形成四指共同夹持，原始自碰标志仍待按连杆对分类。[HOT3D 报告](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-hot3d-双夹爪接触) |

保留 [7 号桌面成功案例](../success/pickplace7/README.md) 与 [456 历史证据](../success/456/README.md) 作为回归参照。7 号的原测试短窗通过，追加一秒的漂移另有失败记录；双桌杯的最新通过属于独立输入的后半段示范。五条真实原片的最新公共入口完整验收、RoboTwin 官方策略成绩、增强训练收益及真实机器人部署仍需各自的验证。

## agent456 从方案到实测

| 阶段 | 留下的代码、证据和计划 |
| --- | --- |
| `e794a65`、`5f10226` · 定义后半管线 | 给 A4 仿真增强、A5 回合交付和 RoboTwin 评测、A6 重放与 Sim2Real 建立任务书。用桌面 7 做受控扰动，加上控制时钟、初态、实际下发、物体状态和失败阶段的回合规范。[评测与桌面 7 对照](deepplan/evaluation.md) · [回合字段](delivery.md) |
| `436dd41`、`4f27382` · 场景变体与移动回合 | 保存一条 Chairbottle 移动回合和白椅换位样例。A4.1 记录父示范与放置变体的关系，保存通过和失败。结论覆盖已测试的场景变更。[Chairbottle 回合](../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md) · [A4.1](../agent4/a4_1/README.md) |
| `618f159`、`76e4f94` · 从交付文件恢复执行 | 实作从 HDF5 恢复初态并逐物理子步重发；HOT3D 示例区分双腕跟随、右夹爪真实抓放、媒体同步和指令重放。保留每条记录的输入身份及回读。[HOT3D 物理和交付](../../outputs/experiments/observed-hand-object-20261204/REPORT.md) |
| `1b7622b` 至 `0f6fb92` · 隔离后半链与验收两处关键问题 | 以独立手轨迹与杯子场景验证移动、转身、放置、撤腕与回放。再以相同输入验证机头取景。HOT3D 保留整段失败及同物体同时接触的局部正例。相机取景、完成抓放和双手共同承重各有独立判据。[双桌杯](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md) · [双手接触](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-hot3d-双夹爪接触) |

## 换机恢复顺序与日后待验

1. 从独立仓 `agent456` 取得最新 Git 版本。先读根 README、[安装](../INSTALL.md)和[单卡顺序](../agent3/SINGLE_GPU.md)，确认可重用的冻结输入与环境。父仓用于还原之前的集成。已有项目恢复包和历史归档保留源码以外的旧输入、旧证据和工作环境材料。
2. 如果从网盘离线恢复，先核对三个 ZIP 的 `SHA256SUMS.txt`，再解压到同一空目录。以前的 `Real2SimGripper-增量收尾-20261206.zip` 是早期物理证据补包，这些证据已纳入完整三包。网盘副本的传输状态以客户端为准。
3. **32/85 个旧模型卷无需继续补传。** 恢复计划、源码、冻结示例和本轮报告无需把离线整包补齐。需要从原片重新推理时，安装对应上游代码与环境，并按权重清单获取公开模型。需许可的模型、数据及不可公开的原始输入仍依赖合法来源或已经完成的旧归档。若目标改为完全离线地位对位恢复旧服务器环境，当前 32 卷不能完成该目的。
4. **恢复后先验 A3。** 用已有双桌杯稳定版和官方 HOT3D 双手轨迹保住先验基准。下一道门是提高双桌杯开爪时的画面覆盖，并将 HOT3D 从实测物体局部触碰推进到整段双夹爪交互，按连杆对核查自碰。Chairbottle 先等场景同源尺度与校准可信，再继续白椅末段。五条真实视频的回归继续使用统一入口，区分冻结包基线与原片链新 pair。
5. **A4→A5→A6 分别签收。** A4 先按同父示范、可追溯种子扩展距离、高度、目标位置和光照，物理逐例判定。A5 先交可重放 HDF5、视频和验收表，官方 RoboTwin 成绩单独统计。A6 先验仿真重放，再用实机标定与同步记录评估差距。扩展为训练集前，先确定任务成功和数据质量门槛，再做同预算独立评测。[分工与可复制任务书](agent_acceptance.md) · [长期方案](deepplan/README.md)

此页整理已有实测和下一步。此次归档没有重新执行代码，新的设备、环境及原片输入仍需按各自说明恢复。

## 接手后的实施顺序与验收条件

| 顺序 | 先固定的输入与动作 | 做完留下的证据 | 现行代码与参照 |
| --- | --- | --- | --- |
| P0 · 恢复已发布例子 | 冻结代码、场景和 pair。新环境先按单卡手册配置，先读输入和 HDF5，再挑桌面 7 或双桌杯复现一次。 | 记录版本和资产哈希、输入能否加载、HDF5 读回及物理是否完成。按原门槛记录，保留恢复失败的日志。 | [发布检查](../../test/pipeline/run_release_smoke.sh) · [桌面 7](../../examples/tabletop/7/run_frozen_replay.sh) |
| P1 · 补双桌杯开爪构图 | 只在到站前筛选站位和原装机头构型。用实际遮挡和图像边缘余量评分，固定杯、原手轨迹和释放门控。先看无遮挡候选，再做整段物理 A/B。 | 记录下放、授权和实际开爪行的杯像素、中心、遮挡、实测关节及撤腕。保留承重后开爪、独立放稳一秒和指令重放。 | [冻结包复现](../../outputs/experiments/cup-waypoint-motion-20261204/arrival-gaze-20261206/reproduce.sh) · [机头逐帧判定](../../outputs/experiments/cup-waypoint-motion-20261204/arrival-gaze-20261206/check_lowering_visibility.py) |
| P2 · 把 HOT3D 局部触碰推广到整段 | 用现有官方双手轨迹和圆柱对照。左侧接触目标绑到物体实测位姿，窗外沿用原跟随。先将原始自碰按两个碰撞连杆定位，再做整段。 | 同一物体与两侧指垫的逐子步冲量、左右腕轨迹与偏差，区分同物体触碰、四指共同夹持、共同搬运和正常卸力。 | [局部正例的构造](../../outputs/experiments/observed-hand-object-20261204/dual-contact-20261206/snapshot/prepare_snapshot_contact.py) · [接触审计](../../outputs/experiments/observed-hand-object-20261204/dual-contact-20261206/snapshot/audit_snapshot_contact.py) |
| P3 · 恢复真实新片入口 | 场景先验重力、尺度、支撑和同帧相机，手部先回投左右手与物体，Stage 0 先验两臂位置与姿态，再将确认的窗交给 Stage 1。Chairbottle 等可信场景后继续白椅。 | 每条只记第一个失败阶段、相机与两腕的来源、是否加载了本次新 pair，以及物理是否实际离台、搬运和放稳。旧冻结包与原片新输出各自登记。 | [原片入口](../../pipeline/video_to_r1.py) · [五样本回归入口](../../pipeline/run_mobile_suite.sh) · [文件契约](../workflow/agent_handoffs.md#六个-agent-的文件级输入输出) |
| P4 · 扩展与独立评测 | A4 从已经通过的示范逐项改距离、高度、物姿或光照；A5 用固定协议验 HDF5、同步与重放；RoboTwin 和实机采用其各自的接口、任务和标定。 | 记录父回合与 seed、变更条件、实际成功分子和分母、失败类型与数据格式。RoboTwin 官方结果、增强对策略的收益和真机结果各自保留证据。 | [放置变体](../../pipeline/agent4/a4_1/run_placement.py) · [HDF5 读回](../../pipeline/agent5/test/robotwin/check_mobile_episode.py) · [指令重放](../../pipeline/agent6/test/checks/replay_issued_drive.py) · [研究计划](deepplan/README.md) |

完整 ZIP 可以保留与 GitHub 相同的发布文件，包括全部六个 Agent、已有 plans、GIF、HDF5、CSV 及冻结输入，再配上本轮服务器原始证据。GitHub 继续用于版本和历史。开源依赖与按许可取得的模型沿用各自的安装说明。
