# 移动操作主管线

原片／官方输入 → 场景与手观测 → 米制坐标注册 → **Stage 0 原重定向与冻结** → **Stage 1 逐窗 HOI 修正及执行 pair** → **Stage 2 连续全身执行、动力学与三维视频**。

场景与手观测可并行验收。GT 可按字段替换观测，用于检查下游。第一轮使用经验证的局部真实物理资产，完整移动场景还要覆盖抓取点、整条底盘通路和目标工位。桌面历史基线主要验证局部工作区中的抓放、承重门与小范围位移。两条路线共用真实接触和动力学验收。[参考实现](../../success/README.md)

## 一次移动抓放的状态顺序

1. 底盘先走到可达的抓取站位，以实测确认停稳。近场接近、闭爪和抬稳期间，底盘世界系 XY 和偏航目标冻结。
2. 双指稳定夹持，加上物体实际脱离原支撑并达到生效的净空门，才进入持物移动。原支撑 ID 随这一次抓取保留。
3. 搬运全程夹爪持续闭合，保持物体相对夹爪的抓姿。底盘沿限速、避碰路径行走，躯干和机械臂连续协同。路径调整和平滑守住接触锚点、携物净空和滑移门。
4. 下一工位实测到位停稳后，固定底盘目标并下放。指定支撑真实承重后开爪，撤手后核实独立放稳。有重抓时，同一条时间轴上从实际状态接续下一轮，记录每轮的原支撑、目标支撑和事件。
5. 每个局部交互窗同时记录底盘冻结目标、实测位置与偏航、漂移和停稳条件。搬运段记录底盘路线、跟随、物体相对夹爪滑移和碰撞。

## 代码阅读顺序

下面的链接是现在仍在使用的入口。[按 agent1／agent2／agent3 归位和 HOI 交接的目标布局](LAYOUT_AND_VALIDATION.md#2-整理后的目录结构)。

| 环节 | 代码入口 |
| --- | --- |
| 原片编排、RAS 和任务交接 | [工作流 CLI](../../../pipeline/video_to_r1.py) · [实现](../../../examples/egoexplore/video_to_r1/run_pipeline.py) · [SAM3D 物体](../../../pipeline/agent1/reconstruct_sam3d_track.py) |
| 手物和源相机注册 | [同帧观测注册](../../../pipeline/agent2/hand/register_video_observations.py) · [手到指垫映射](../../../examples/r1_multicontact/hand_landmark_retarget.py) |
| Stage 0 | [轨迹](../../../scripts/stage0_trace.py) · [冻结](../../../scripts/stage0_freeze.py) · [三维回放](../../../scripts/stage0_render.py) |
| Stage 1 | [交互窗合并](../../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py) · [接近走廊及接缝](../../../examples/egoexplore/video_to_r1/corridor_seam.py) |
| Stage 2 | [连续全身 IK](../../../scripts/large_range_track.py) · [物理驱动](../../../examples/r1_multicontact/replay_multicontact.py) · [接触策略](../../../examples/r1_multicontact/contact_replay_policy.py) · [多轮门控](../../../examples/r1_multicontact/cycle_gate.py) · [逐帧审计](../../../examples/r1_multicontact/audit_contact_replay.py) · [三维渲染](../../../examples/r1_multicontact/render_multicontact.py) |
| 可复用验证 | [入口与报告](../../../test/pipeline/run_summary_smoke.py) · [窗口合并](../../../test/stage1/contact_merge_smoke.py) · [Stage 2 接触冒烟](../../../test/stage1/stage2_contact_smoke.py) |

[阶段验收细则](contract.md) · [Agent 3 操作命令](../../agent3/agent3_README.md) · [数据格式与参数](../../data/README.md)

## 五样本公共回归入口

[目录占用图、整理后的目录树与本轮视频验收](LAYOUT_AND_VALIDATION.md)

[统一套件](../../../pipeline/validate_mobile_suite.py)读取[冻结输入清单](../../../configs/mobile/mobile_suite.json)和[物理配置](../../../configs/mobile/mobile_physics_gates.json)。清单固定源片、Stage 0、pair、几何 JSON 和已有相机轨迹的 SHA-256。几何 JSON 引用的网格仍按包内路径读取。Stage 1 编排默认读取[公共走廊配置](../../../configs/mobile/mobile_stage1_corridor.json)，内容沿用原验证版本。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
bash pipeline/run_mobile_suite.sh check
CUDA_VISIBLE_DEVICES=0 bash pipeline/run_mobile_suite.sh both 2
```

先保留上次物理参考路径、半速和 50/40 mm 参数作为回归对照。GPU 根据服务器空闲情况选用。也可单独传 `preflight` 或 `physics`，末尾数字为并行数。脚本启动时打印 `Run output`，默认在仓库旁的 `Real2SimGripper_artifacts/` 下为每次运行建独立目录。用 `R1_RUN_ROOT` 指定其他产物根目录，换环境时用 `R1_PY`、`PINK_PYTHON` 与 `R1_ASSET_DIR` 指定运行时。旧复跑曾使用 `/tmp/r1-replay-numeric.yAC9d0KL` 的依赖覆盖。本入口不绑定临时目录，跨环境复现时记录 Python 与依赖版本。输出目录必须为空，运行后每条有自己的日志和收据。进程退出 0 表示执行命令结束，抓放是否通过查各条的 `execution/physics/verdict.json` 和实际 trace。

公共回归从现有 pair 开始，覆盖 Stage 0.0 运动学预检和 Stage 2 物理回读。Stage 1 的窗口合并另外用 `test/stage1/contact_merge_smoke.py` 和有完整窗口证据的输入验收，记录窗外逐项一致、窗口来源和交给物理的 pair 哈希。冻结包仍引用历史文件，清理前先核对其依赖路径。历史运行和原有成功证据继续通过既有文档读取。

## 五样本最近一次核对快照

Agent 1 交场景和物体，Agent 2 交原重定向与局部交互候选，Agent 3 负责 Stage 0、1、2 的实际生产串接和验收。本轮范围固定为 456、ep4、HOT3D 002078、HOI4D 和 Chairbottle。五个样本全部运行 Stage 0 → 1 → 2，由 Agent 1 和 Agent 2 并行补齐各自的场景及轨迹。运行都写入 `archive/test-runs/<模块>/<独立目录>/`，本阶段的站位和验收用几何、轨迹、接触以及物理回读。

| 输入 | 当前已具备 | 可开跑的测试与剩余缺口 |
| --- | --- | --- |
| **456 耳机盒，F0–299** | 原片、冻结 Stage 0、盒网格、桌椅碰撞和历史 Stage 1 包。 | 已夹起，未完成搬运与释放。补有证据的搬运净空和两端站位。 |
| **ep4 小烧瓶，F531–840** | 原片、冻结 Stage 0、真实小烧瓶与局部支撑、历史 Stage 1 包。 | 补同帧支撑配准与接近姿态，当前双指接触为零。 |
| **HOT3D 002078 罐子，F0–149** | 官方相机、手、物体与罐网格齐全，有冻结 Stage 0 和两个支撑代理。 | 历史 Stage 1 回执为空。补真实窗口和 Stage 0 绑定，查支撑身份与离台。 |
| **HOI4D 纸盒，F31–299** | 原片、深度和相机重建文件、冻结 Stage 0 和历史物理包。 | 现有包用代理盒和两处深度锚，补真实目标网格与逐帧手物证据，再生成非空窗口。 |
| **Chairbottle，F0–591** | 原片、冻结 Stage 0、瓶网格、三处支撑和局部落体验证。 | 补源相机配准和桌面、木椅、白椅的接触窗，按同一条执行链验重抓及放置。 |

Agent 3 负责验证全部阶段的交接。Round 15 的五条回放用了历史冻结 pair，离台／搬运净空门读回 0，完整抓放 0/5。后续 456 软姿态单样本诊断开启了 50/40 mm 净空门，锁定期计划仍请求移动，下发未移动，底盘实测仍有漂移，释放放稳为 0。 [单样本配置与结果](../../data/parameters.md#456-软姿态诊断快照)HOT3D 第一次双指接触在 F33，F33–77 共 45 帧。逐帧读回中这 45 帧的 `support_ids` 全为空。现有门控只在当前帧和上一帧的支撑 ID 相同且非空时累计原支撑卸载，因此这批接触无法触发离台确认。罐在 F60 的物体原点比起始高约 126 mm，F84 起碰地。先修原支撑身份在抓取到搬运间的交接，再验仍可能存在的失夹。代码见 [离台确认](../../../examples/r1_multicontact/replay_multicontact.py#L1008)。456 已能抬起，但释放为零。逐帧指标需对应实际运行时加载的同一份几何和目标。 [Round 15 数据](../../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L71) · [HOT3D 选片与旧失败证据](../../../examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/FINDINGS.md) · [HOI4D 字段来源](../../../examples/r1_multicontact/runs/five-case-review/round4/hoi4d/stage0-source/stage0_field_provenance.json)。

## 仓库入口与运行目录

| 目录 | 职责和当前入口 |
| --- | --- |
| [pipeline/](../../../pipeline) | 视频工作流 [video_to_r1.py](../../../pipeline/video_to_r1.py)。按下面的阶段找生产入口。该目录的相对链接用于直接运行脚本，例如 `python pipeline/video_to_r1.py --help`。模块导入沿用原代码路径。 |
| [pipeline/agent1/](../../../pipeline/agent1) | RAS mainv3 场景由总入口调度，物体用 [SAM3D 跟踪](../../../pipeline/agent1/reconstruct_sam3d_track.py)。交米制世界、地板、目标刚体、实际支撑与碰撞。 |
| [pipeline/agent2/hand/](../../../pipeline/agent2/hand) | [同帧观测注册](../../../pipeline/agent2/hand/register_video_observations.py)。EgoFound3R 提供接触候选，ViDiHand2 作为双手 3D 候选。共同适配及物理收益待验证。 |
| [pipeline/agent3/stage0/](../../../pipeline/agent3/stage0) | 读入源轨迹和观测掩码，生成、冻结并三维回放原始重定向。 |
| [pipeline/agent3/stage1/](../../../pipeline/agent3/stage1) | 逐窗接入经证据确认的 AGILE 修正，输出可追溯的新 pair。保持窗外轨迹，验 50 mm 接缝。 |
| [pipeline/agent3/stage2/](../../../pipeline/agent3/stage2) | 连续全身 IK、实际驱动、SAPIEN 物理和渲染。物理 gate 与姿态统计分开。 |
| [pipeline/tabletop/](../../../pipeline/tabletop) | 独立的桌面路线及旧 agent 指导入口。保留固定或小范围基座运动、既有物理解算和验收。 |
| [test/](../../../test) | 可复用冒烟与审计脚本。公共五样本回归用上节的仓外输出目录，旧运行继续按原路径读取。 |
| [examples/](../../../examples) | 样本配置、源资产和已引用的历史产物。历史原路径保留，正在执行的任务也继续用其原目录。 |
| [docs/archive/](../../archive) | 旧指令与旧文档。五样本的历史逐轮原始证据见 [实测报告](../../../examples/r1_multicontact/runs/five-case-review/REPORT.md)。 |

主线为 **原片 → 场景和手部输入 → 同一米制重力世界和源帧 → Stage 0 原重定向 → Stage 1 局部 HOI 与夹爪适配 → Stage 2 物理**。可用的 GT 按字段替换，用于单独检查执行链。生产视频按真实观测输入。具体输入字段、坐标和文件见 [数据交接格式 v1](../../data/format.md)。各阶段通过条件见 [管线接口](contract.md)。

**桌面回归**用局部场景验证抓取、短程搬运和释放。**移动操作**先用经验证的局部物理场景把整条执行链跑通，之后接入覆盖起点、沿途和终点的完整 3D 重建，再验证底盘绕行、带物搬运和跨工位放置。两个场景里程碑各自验收。 [场景验收与夹爪适配约定](contract.md#2-a--场景重建)
