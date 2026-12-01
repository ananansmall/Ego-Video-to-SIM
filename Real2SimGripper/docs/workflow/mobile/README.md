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
| 原片编排、RAS 和任务交接 | [工作流 CLI](../../../pipeline/video_to_r1.py) · [SAM3D 物体](../../../pipeline/agent1/reconstruct_sam3d_track.py) |
| 手物和源相机注册 | [同帧观测注册](../../../pipeline/agent2/hand/register_video_observations.py) · [手到指垫映射](../../../pipeline/agent3/stage0/hand_landmark_retarget.py) |
| Stage 0 | [轨迹](../../../pipeline/agent3/stage0/stage0_trace.py) · [冻结](../../../pipeline/agent3/stage0/stage0_freeze.py) · [三维回放](../../../pipeline/agent3/stage0/stage0_render.py) |
| Stage 1 | [交互窗合并](../../../pipeline/agent3/stage1/merge_agile_contact_windows.py) · [接近走廊及接缝](../../../pipeline/agent3/stage1/corridor_seam.py) |
| Stage 2 | [连续全身 IK](../../../pipeline/agent3/stage2/large_range_track.py) · [物理驱动](../../../pipeline/agent3/stage2/replay_multicontact.py) · [接触策略](../../../pipeline/agent3/stage2/contact_replay_policy.py) · [多轮门控](../../../pipeline/agent3/stage2/cycle_gate.py) · [逐帧审计](../../../pipeline/agent3/stage2/audit_contact_replay.py) · [三维渲染](../../../pipeline/agent3/stage2/render_multicontact.py) |
| 可复用验证 | [冻结网格完整性](../../../pipeline/agent3/test/checks/check_suite_geometry.py) · [窗口合并](../../../pipeline/agent3/test/checks/contact_merge_smoke.py) · [Stage 2 接触冒烟](../../../pipeline/agent3/test/checks/stage2_contact_smoke.py) |

[阶段验收细则](contract.md) · [Agent 3 操作命令](../../agent3/agent3_README.md) · [数据格式与参数](../../data/README.md)

## 五样本公共回归入口

[目录占用图、整理后的目录树与本轮视频验收](LAYOUT_AND_VALIDATION.md)

[统一套件](../../../pipeline/validate_mobile_suite.py)读取[冻结输入清单](../../../configs/mobile/mobile_suite.json)和[物理配置](../../../configs/mobile/mobile_physics_gates.json)。清单固定源片、Stage 0、pair、几何 JSON 和已有相机轨迹的 SHA-256。五样本清单同时锁定几何引用的物体网格、支撑碰撞、场景和显式材质文件。文件哈希用于验证输入身份，配准与物理正确性需要独立验收。Stage 1 编排默认读取[公共走廊配置](../../../configs/mobile/mobile_stage1_corridor.json)，内容沿用原验证版本。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
bash pipeline/run_mobile_suite.sh check
CUDA_VISIBLE_DEVICES=0 bash pipeline/run_mobile_suite.sh both 1
```

先保留上次物理参考路径、半速和 50/40 mm 参数作为回归对照。GPU 根据服务器空闲情况选用。也可单独传 `preflight` 或 `physics`，末尾数字为并行数。脚本启动时打印 `Run output`，默认在仓内 `outputs/regression/` 下为每次运行建独立目录。用 `R1_RUN_ROOT` 指定其他产物根目录，换环境时用 `R1_PY`、`PINK_PYTHON` 与 `R1_ASSET_DIR` 指定运行时。旧复跑曾使用 `/tmp/r1-replay-numeric.yAC9d0KL` 的依赖覆盖。本入口不绑定临时目录，跨环境复现时记录 Python 与依赖版本。输出目录必须为空，运行后每条有自己的日志和收据。进程退出 0 表示执行命令结束，抓放是否通过查各条的 `execution/physics/verdict.json` 和实际 trace。

公共回归从现有 pair 开始，覆盖 Stage 0.0 运动学预检和 Stage 2 物理回读。Stage 1 的窗口合并另外用 `pipeline/agent3/test/checks/contact_merge_smoke.py` 和有完整窗口证据的输入验收，记录窗外逐项一致、窗口来源和交给物理的 pair 哈希。冻结包仍引用历史文件，清理前先核对其依赖路径。历史运行和原有成功证据继续通过既有文档读取。

## 五样本输入与测试用途（2026-12-01）

这里的“观测／补齐”取自冻结 Stage 0 的 `object_observed`、`object_filled`。它描述输入包如何标记物姿；是否来自官方标注、采用哪种世界变换、支撑是否有测量证据，需要另看原始文件。当前五个冻结 Stage 0 文件均只含主手目标。生产接口支持双手；这些回归没有验证双手协同。

| 输入 | 物姿观测／补齐（帧） | 实际进入仿真的资产 | 本轮可以验证什么 |
|---|---:|---|---|
| HOT3D 002078，罐子 | 150／0 | `obj_000012.glb`，源物体 UID 183136364331389；原手经重定向，支撑为两块局部平面 | 首选有标注执行对照。先核源姿与夹爪坐标注册，再重建 Stage 1 并核 Stage 2 的加载哈希。 |
| HOI4D 纸盒 | 2／267 | 深度估计尺寸，代理纸盒和桌面；中间轨迹依赖手 | 可测代理场景内的试抬、搬运、承重与开爪；整段源物姿精度待原标注对齐。 |
| ep4 小烧瓶 | 4／306 | 有纹理的小烧瓶、单独碰撞体及局部台面 | 可测给定落姿的物理稳定性；端点间的物姿和缺手段需独立验证。 |
| 456 耳机盒 | 20／280 | 盒网格、桌椅碰撞与场景 GLB | 保留已放稳的执行回归。源物姿稀疏，长搬运的保真度需同帧证据。 |
| Chairbottle | 40／552 | 瓶网格、三个支撑碰撞与场景 GLB；注册记录标为接触锚定 | 可测跨工位移动和重抓。只有 37 个同源相机外参观测；绝对场景配准仍须独立核实。 |

[逐字段盘点](../../../outputs/experiments/station-search-20261201.ZffjAC/input-evidence.json) · [工位与源相机对照](../../../outputs/experiments/station-search-20261201.ZffjAC/REPORT.md)

### 先隔离执行，再验证前端

1. **有标注的执行对照。** 在 HOT3D 原始相机模型下回投同一 UID 的网格，核对手侧、源帧、可见掩膜、尺度和物体坐标原点。保留使用的世界变换、逐帧回投偏差及没有独立测量的支撑项。用同一套 Stage 0/1/2 再验一个独立样本。服务器已有 ARCTIC `s01/box_grab_01` 的物体参数、MANO、头相机、图像和分部件网格。入选前核单位、转轴、同步、是否有完整可见释放及实际支撑；活动部件在交互中运动时需要正确的关节模型。
2. **Stage 0/1/2 各自给出结果。** Stage 0 在冻结对象／手轨迹上做无接触回放，量人手到指垫、指垫目标到 IK 的误差，并看原视角。Stage 1 只更新经确认的接触窗，核对窗外逐帧相等、手侧、物体 ID 和 pair 哈希。Stage 2 核实际加载哈希、实测指垫、双指接触、真实离台、滑移、指定支撑承重后开爪及独立放稳满 1 秒。使用简化支撑时在结论中注明。没有完整释放的片段只能验证到最后一个有证据的动作。
3. **在同一片段做单因素替换。** 固定相机、手轨迹、执行器和随机种子，分别替换交互物体网格／碰撞形状、物姿以及支撑几何，每次仅替换一项。检查原片投影、尺寸、重力、落体和去掉支撑的负例，记录从哪一次替换开始影响实际抓放。之后再固定已验证的场景，对照 ViDiHand2 的手和 EgoFound3R 的接触窗。五条冻结回归用于防止已有结果退化。

### 历史 Round 15 快照

下面保留当时的失败数字和命令。当前输入及用途见上表。

Agent 3 负责验证全部阶段的交接。Round 15 的五条回放用了历史冻结 pair，离台／搬运净空门读回 0，完整抓放 0/5。后续 456 软姿态单样本诊断开启了 50/40 mm 净空门，锁定期计划仍请求移动，下发未移动，底盘实测仍有漂移，释放放稳为 0。 [单样本配置与结果](../../data/parameters.md#456-软姿态诊断快照)HOT3D 第一次双指接触在 F33，F33–77 共 45 帧。逐帧读回中这 45 帧的 `support_ids` 全为空。现有门控只在当前帧和上一帧的支撑 ID 相同且非空时累计原支撑卸载，因此这批接触无法触发离台确认。罐在 F60 的物体原点比起始高约 126 mm，F84 起碰地。先修原支撑身份在抓取到搬运间的交接，再验仍可能存在的失夹。代码见 [现行离台确认实现](../../../pipeline/agent3/stage2/replay_multicontact.py)。456 已能抬起，但释放为零。逐帧指标需对应实际运行时加载的同一份几何和目标。 [Round 15 数据](../../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L71) · [HOT3D 选片与旧失败证据](../../../examples/r1_multicontact/runs/five-case-review/round2/regression-hot3d/FINDINGS.md) · [HOI4D 字段来源](../../../examples/r1_multicontact/runs/five-case-review/round4/hoi4d/stage0-source/stage0_field_provenance.json)。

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
| [test/](../../../test) | 可复用冒烟与审计脚本。公共五样本回归用上节的批次输出目录，旧运行继续按原路径读取。 |
| [examples/](../../../examples) | 样本配置、源资产和已引用的历史产物。历史原路径保留，正在执行的任务也继续用其原目录。 |
| [docs/archive/](../../archive) | 旧指令与旧文档。五样本的历史逐轮原始证据见 [实测报告](../../../examples/r1_multicontact/runs/five-case-review/REPORT.md)。 |

主线为 **原片 → 场景和手部输入 → 同一米制重力世界和源帧 → Stage 0 原重定向 → Stage 1 局部 HOI 与夹爪适配 → Stage 2 物理**。可用的 GT 按字段替换，用于单独检查执行链。生产视频按真实观测输入。具体输入字段、坐标和文件见 [数据交接格式 v1](../../data/format.md)。各阶段通过条件见 [管线接口](contract.md)。

**桌面回归**用局部场景验证抓取、短程搬运和释放。**移动操作**先用经验证的局部物理场景把整条执行链跑通，之后接入覆盖起点、沿途和终点的完整 3D 重建，再验证底盘绕行、带物搬运和跨工位放置。两个场景里程碑各自验收。 [场景验收与夹爪适配约定](contract.md#2-a--场景重建)
