# 主管线设计 · 从原片到 R1 实际运动

[Agent 如何设计实验、验证坐标和签收产物](agent_review.md)
[六个 Agent 的文件级输入输出](#六个-agent-的文件级输入输出)。

| 任务 | 公共代码位置 | 交给下一环节 |
| --- | --- | --- |
| [Agent 1 · 场景](../agent1/agent1_README.md) | `pipeline/agent1/` | 米制 Z-up 世界变换、源相机、尺度和重力证据、地板、交互物体真实网格／6DoF／碰撞／动态刚体、支撑与障碍。先验证局部物理，再扩展完整移动场景和通路。 |
| [Agent 2 · 双手和接触证据](../agent2/agent2_README.md) | `pipeline/agent2/` | ViDiHand2 双手 3D 与观测／补帧／缺失掩码，EgoFound3R 接触候选。用 AGILE 或 4D-HOF 做短窗手物估计，交源帧、手侧、物体 ID、原生产物和置信证据。用原片回投和 GT 验腕轴、开口、手侧与尺度。 |
| [Agent 3 · Stage 0–2](../agent3/agent3_README.md) | `pipeline/agent3/` | Stage 0 前做纯运动学，Stage 0 冻结参考并验证空载动力学跟随，Stage 1 消费 Agent 2 窗口，按手侧适配夹爪并生成执行 pair，Stage 2 做物理执行和成片。交同源第一视角、黑红四视图、腕部视频、逐帧物理证据、哈希和复现命令。 |
| [Agent 4 · 仿真增强](../agent4/agent4_README.md) | `pipeline/agent4/` | 接收已验证示范，记录变更的初态、目标或外观，复算需要改变的动作并重新验证。变体保留母本与条件。 |
| [Agent 5 · 回合交付](../agent5/agent5_README.md) | `pipeline/agent5/` | 按完整操作回合对齐 HDF5、同一 trace 和视频。回读实测状态、指令、事件、时轴和来源。 |
| [Agent 6 · 独立评测](../agent6/agent6_README.md) | `pipeline/agent6/` | 从归档回合复核 FK、相机观测和任务结果，报告实测误差、缺证与评测覆盖。 |

**尺度交接。** Agent 1 锚定米制场景和原片相机，Agent 2 交同一世界的双手和接触尺寸证据，Agent 3 负责 R1 工具尺度适配与机身相机软约束。以同一世界尺度换算手、物体和外部相机，保留 R1 的 URDF、指垫和真实相机安装尺度。[尺度对齐和相机 A/B](../plan/camera_mobile_sim.md#尺度与相机联合对齐)

交接以[数据契约](../data/format.md)的源帧、物体 ID、世界变换和哈希为准。有冻结 GT 或已核验资产时，Agent 3 可按字段快速测试同一执行链。新回归产物放原仓 outputs/ 的独立运行目录，历史产物沿原路径引用。VLM 建议模块位于 `pipeline/vlm/`，模型建议用共享物理执行器复核。 [目录树和旧代码归位](mobile/LAYOUT_AND_VALIDATION.md#2-原仓运行目录) · [GitHub、源码与权重交接](../../pipeline/dependencies/README.md)

[五样本输入证据、阶段验收与前端替换计划](mobile/README.md) · [长期历史经验](../archive/README.md)

## Stage 0 之前交什么、IK 在哪里解

[交接总图](../plan/maps/pipeline-handoff-map.png) · [十张分支思维导图](../plan/maps/pipeline-mindmaps.pdf)

**设计交接。** Agent 1 交米制场景、相机、逐帧物姿和支撑。Agent 2 应交同一源帧和世界坐标下的连续双手参考、质量标记，以及确认接触窗内的人手与物体相对姿态。人的 HOI 优化可在上游完成；Stage 1 把该结果适配成 R1 指垫和开口。无接触的另一只手仍保留跟随参考。

**已实现与调度有区别。** [双手注册](../../pipeline/agent2/hand/register_video_observations.py) 第 112–151 行校验两手各 21 点、单位、帧和质量标记；ViDiHand2 分支将 filled 初始化为零。[Stage 0 的首次机器人指垫平滑](../../pipeline/agent3/stage0/stage0_freeze.py) 第 64–86 行填补有两个有效端点的短缺口，保护接触区并平滑自由段。[公共入口](../../pipeline/video_to_r1.py) 第 54、581–609、688–717 行调度 trace、预览、合并和执行，未将独立的 stage0_freeze 和 AGILE 优化列为每条新片的必跑步骤。Stage 0 建轨读取配置中给的 trace 或 pair。冻结输入可以已含预处理，验证时要指出哪一份输入、哪个程序生成、有无逐帧差分。

**阶段验收。** Stage 0 前验原手→目标→FK 的无交互运动学与连续性；Stage 0 的空载驱动跟随需要另外提供动力学实测。[五样本预检](../../pipeline/validate_mobile_suite.py) 调用全身运动学入口；[Stage 0 IK](../../pipeline/agent3/stage0/stage0_render.py) 的限步模式使用上一帧种子。Stage 1 [合并原生窗口并验证窗外一致](../../pipeline/agent3/stage1/merge_agile_contact_windows.py)，生成执行 pair。Stage 2 用任务目标控制实际机器人并做物理回读。[执行 IK](../../pipeline/agent3/stage2/replay_multicontact.py) 第 2642–2663 行在条件满足的首抓帧调用 Pink，其他相应帧使用限位感知的求解。本次 HOT3D 局部支撑版的 verdict 记录 F25–40 共 16 帧 Pink。该次 summary 只登记 physics、audit、compose、report。

**验收顺序。** 先在原生像素上投回同帧手和物，诊断图统一转正；随后比较 R1 目标和运动学 FK；最后比较执行器搬运目标、下发 FK 与物理实测。对 HOT3D F42，这三段位置差分别为 121.7、0.64、9.38 mm。比较对象从冻结 pair 开始，这个数字不能用于断言原手重建质量。

**HOT3D 实际输入。** 这批严格窗物理使用 inputs/frozen/hot3d/stage0_trace.npz 和 station-search-20261201.ZffjAC/hot3d-strict/pair。150 帧右指垫中 17 帧 smooth_applied；没有左指垫字段。抓取 F26–36 和落座 F110–120 均为右手与罐子的窗口，各改变 9 行，128 帧位于两窗之外。冻结资产保留 AGILE 的 MANO、相机和物姿哈希；本次物理入口未重新生成这些资产。HOT3D Aria 214 展示副本从原生图像顺时针转 90°，点 (u,v) 同步映为 (H−1−v,u)，再按展示尺寸缩放；现场标定、外参和物理保持原坐标。

## 原片怎样变成屏幕上的动作

```text
原片 + 源帧编号
 ├─ Agent 1 · 场景 → RAS 相机/深度、重力和米制尺度 → 物体网格、逐帧物姿、支撑碰撞
 └─ Agent 2 · 手   → ViDiHand2 双手 3D、EgoFound3R 接触候选 → 手侧、物体 ID、经复核的接触窗
                          ↓ 同一世界坐标、物体、手侧、源帧
 Agent 3 · Stage 0 前  核对源手、工具和世界；全身 IK 纯运动学回放（黑色目标、红色 FK）
            Stage 0  冻结已验证的目标、站位和关节；空载动力学回读另验
         · Stage 1  接触窗采用 AGILE 手物结果 → R1 夹持面和开口 → 执行 pair；核对窗内外差分
         · Stage 2  到站 → 闭爪试抬 → 实测离台 → 持物搬运 → 到站下放 → 承重 → 实开、撤腕
                          ↓ 250 Hz 物理回读
                  实测指垫（红线）、物姿、支撑载荷、关节；各相机视频与逐帧报告
```

新视频运行入口在 [video_to_r1.py](../../pipeline/video_to_r1.py)。Agent 1 的[相机深度导出](../../pipeline/agent1/export_ras_map.py)、[操作物体独立建模](../../pipeline/agent1/reconstruct_sam3d_track.py)与 Agent 2 的[双手 3D](../../pipeline/agent2/hand/run_vidihand2.py)、[时空注册](../../pipeline/agent2/hand/register_video_observations.py)、[AGILE 短窗](../../pipeline/agent2/hoi/run_agile_window.py)各自保留来源。4D-HOF 可另行导出同窗对照。HOT3D 本轮从**已冻结的 GT 物姿、官方罐体网格和已有接触窗执行包**进入 Agent 3，凳子和桌面是支撑代理。本轮直接验的是搬运与释放。首抓筛选、物理配置与 pair 哈希保持一致。

| 看哪一级 | 现行实现 | 看什么可以定位问题 |
|---|---|---|
| Stage 0 前的运动学与参考冻结 | [指垫冻结](../../pipeline/agent3/stage0/stage0_freeze.py)、[无接触 IK](../../pipeline/agent3/stage0/stage0_render.py) | 源相机回投物体、双手轴与尺度，黑线对应冻结指垫中心 |
| Stage 1 抓姿 | [窗口合并](../../pipeline/agent3/stage1/merge_agile_contact_windows.py)、[执行交接](../../pipeline/agent3/stage1/execution_handoff.py) | 对齐手侧、物体 ID、同帧抓取证据；核对最终加载的 pair 与窗外轨迹 |
| Stage 2 物理执行 | [搬运目标](../../pipeline/agent3/stage2/contact_replay_policy.py)、[执行器](../../pipeline/agent3/stage2/replay_multicontact.py)、[审计](../../pipeline/agent3/stage2/audit_contact_replay.py) | 对齐动作进度，把 pair→任务目标→命令 FK→实测分开；用支撑冲量、实测张开和独立支撑验放置 |
| 展示 | [PhysX 轨迹渲染](../../pipeline/agent3/stage2/render_multicontact.py) | 原片相机、仿真固定机位、机身头相机与腕相机各有不同坐标。比较搬运模式要锁住同一个外部机位 |

这次比较发生在 **Stage 2 抓稳离台之后**。逐点模式检查冻结物体路径的扫掠净空；原 source 模式将源轨迹接到实测首抓和起点高度；source 开启局部支撑修正后，沿途所需高度由当前位置的支撑碰撞决定，到站按剩余对齐和下放距离分配时长。三者共用一套上游交接。 同源三种搬运对照与数据（历史归档 `annotated-ab-20261201.ApsxqF/REPORT.md`）

## 一段视频如何经过三个模块

1. **Agent 1 建立共同的物理世界。** 公共入口调用 ras_map 和 ras_mainv3，从同源相机、深度生成场景。场景和物体共享尺度、重力和源帧；只有几何对得上，后续腕点和支撑误差才有物理意义。[场景实现](../../pipeline/agent1/)
2. **Agent 2 绑定手与物体。** 两只手分别保留观测有效性。由 EgoFound3R 提供接触候选，用物体身份和同帧证据确定接触窗；AGILE／4D-HOF 的窗口结果交给 Agent 3。无观测与真实脱离分别记录。[双手](../../pipeline/agent2/hand/) · [HOI](../../pipeline/agent2/hoi/)
3. **Agent 3 分阶段排查偏差。** Stage 0 前做同帧原手→目标→FK 的纯运动学检查；Stage 0 对已冻结参考检查空载驱动跟随；Stage 1 把确认的局部接触优化写进执行包，核对窗外轨迹；Stage 2 在同一场景里连续执行，读取真实关节、物体位姿和接触。用实际离台、搬运和承重开爪验抓放。[Stage 0](../../pipeline/agent3/stage0/) · [Stage 1](../../pipeline/agent3/stage1/) · [Stage 2](../../pipeline/agent3/stage2/)

**当前两种运行方式。** 新视频通过公共入口调度各阶段，需准备样本配置、原始重定向包和接触窗原生产物。五样本回归已冻结上游输入，直接预检并执行已有 pair。两种方式分别回答“能否从观测生成目标”和“机器人能否执行该目标”。[公共入口](../../pipeline/video_to_r1.py) · [冻结回归实际调用](../../pipeline/validate_mobile_suite.py)

正式入口分别使用 pipeline/shared、pipeline/tabletop、pipeline/vlm 与 pipeline/agent1–3。移动配置在 configs/mobile；桌面和 Agent 共用 configs/tabletop 的任务。HOT3D 002078 原始包与两段接触窗已冻结于 inputs/agent3/hot3d-002078，包含网格原文件哈希及原始几何记录；002088 的 48 帧片段在 inputs/agent2/hot3d-002088。150 帧全片的观测只匹配全片。

### 修改、验证、交付

在负责该数据的 Agent 代码下修改实现，从同目录 test/checks/ 运行检查。交付者按 test/delivery/ 的说明提供本次 outputs/ 目录，接收者按源帧、坐标系、手侧或物体 ID 和文件哈希核对实际读取内容。test/REPORT.md 记录最新一次验证的输入、范围、结果与下一处阻塞。桌面与 VLM 回归独立记录。[场景测试](../../pipeline/agent1/test/REPORT.md) · [双手测试](../../pipeline/agent2/test/REPORT.md) · [移动执行测试](../../pipeline/agent3/test/REPORT.md)

### 放稳后的同物体重抓

冻结执行包可登记经原片审阅的重抓窗及同帧物体、支撑 ID。R1 在实测开爪完成、撤腕清空后，才消费该窗开始下一次闭爪。渐变开口使用窗内已存在的闭爪事件。下一段搬运继续读取实测双指、支撑卸载和物体净空。原片时间、重抓重置、再接触、再离台及目标支撑授权在同一运行的 verdict 和逐帧文件追踪。阶段语义及失败例见 移动操作回归记录（历史归档 `release-test-20261130-60ca2487/REPORT.md`）。

物理续跑只在原段完结后开始。若原片留给已确认的落座意图的时间不足，且夹爪仍实际夹持，Stage 2 在同一个场景中从实测末态继续。物体足迹进入目标碰撞支撑区后再下放，连续实测承重并到位后才开爪，随后撤腕并验独立放稳。视频左侧保持最后一帧，右侧使用续跑物理状态。逐帧报告分列源帧、回放行和 terminal_hold。

公共移动配置中的 `verification.screen_registered_grasps` 启用短试抬。Stage 2 依据执行包内登记并可校验的交接和执行种子筛选抓姿与开口。试抬要有双指夹持、实测离台、足够的保持净空和受限滑移才进入搬运。无该交接的执行包沿用连续回放。样本走哪条路径由执行包和公共配置决定。五样本回归（历史归档 `release-test-20261130-60ca2487/REPORT.md`）

比较 Stage 2 的搬运路径时，同一个已登记抓姿先做同一短试抬；确认进入搬运以前的实测物姿、底盘、关节与指垫一致。验原片跟随时，先比较源轨迹和任务空间目标，再比较目标和下发关节 FK，最后比较 FK 和实测指垫。对局部减速的搬运段同时报告同动作进度的物体位姿误差。物理抓放与轨迹保真度分别给结论。[逐帧字段与运行方法](../agent3/agent3_README.md#搬运路径与腕部误差怎样对照)

## 搬运参数、原片朝向和实测范围（2026-12-01）

[主管线思维导图](../plan/maps/r1-workflow-map.png) · 同批执行报告（历史归档 `annotated-ab-20261201.ApsxqF/REPORT.md`）

主管线的交互顺序是到站停稳、双指夹稳并实际离台、持物搬运、目的支撑连续承重、开爪撤腕、独立放稳。一个工位的放置完成后可以接下一次重抓。三个策略对照属于 HOT3D 的 Stage 2 实验，同一条原片只需执行所选的一个策略。

| 怎样调用 | 代码和本轮实参 |
|---|---|
| 直接调用执行器并省略搬运参数 | [replay_multicontact.py](../../pipeline/agent3/stage2/replay_multicontact.py) 第 365–370 行，`--carry-path` 默认为 `endpoint`，几何修正默认为关。 |
| Agent 3 使用说明的移动抓放复现 | [agent3_README.md](../agent3/agent3_README.md) 第 30 行显式使用 `source`。这条配置作为这次对照的原搬运基线。 |
| 独立比较 | 三格依次为 `reference`、`source`、`source --scene-geometry-correction`；均显式设置 `--no-head-ik`。本组不含裸默认 `endpoint`。 |

**原片显示。** HOT3D 002078 的冻结 214 相机片为 1408×1408、30 Hz，FFprobe 未列出显示旋转。批次 render_modes.py（历史归档 `annotated-ab-20261201.ApsxqF/mode-review/render_modes.py`） 第 55–72 行读帧、等比缩放并居中，保留原生鱼眼方向。源帧和物理帧在成片中按源帧编号配对。三格仿真用同一外部机位；独立头部相机记录 R1 视野，这轮未启用源相机朝向的头部 IK。

**几何注册。** [HOT3D 回投检查](../../pipeline/agent1/test/checks/check_hot3d_object_projection.py) 第 46–69 行通过官方世界物姿、相机外参和 FISHEYE624 标定投到原生像素。本轮四宫格只验证展示链；二维画面转正、三维手物回投误差和机器人头部跟随要独立报告。若制作直立观看版本，应将 RGB、点、框和掩膜同步变换，保留原生坐标用于标定验收。

**从原片启动的边界。** [公共入口](../../pipeline/video_to_r1.py) 第 581–609 行检查样本配置、原始重定向包和原生接触窗。本次 HOT3D 用冻结真值和已注册输入检查 Stage 2。

## 六个 Agent 的文件级输入输出

下表使用当前公共入口的文件名与字段。场景、手、物体、双手有效位、相机和控制时钟通过同一源帧、世界坐标、物体 ID 和哈希衔接。数据集真值或已冻结的仿真夹具满足同一契约时，可以直接进入下游。

| 模块 | 读什么 | 写什么、谁来用 |
| --- | --- | --- |
| Agent 1 · 场景 | 原 RGB 视频、抽帧参数、RAS 类别配置与建图权重。 | **VGGT 观测包** `ras_map/ras_raw.npz` 含源帧、内外参、深度、点云及置信度。**场景包**含 `ras/final_scene.glb` 与 `ras/coordinate_alignment.json`。物理执行另需 `geometry.json`、独立动态物体网格与碰撞体、支撑和地板碰撞、物体初态及各自 ID。Agent 2 使用相机和坐标变换，Agent 3 使用配准几何和物理资产。 |
| Agent 2 · 手物交互 | 同一原片、Agent 1 相机与坐标、对象轨迹，或有明确来源的官方观测。 | ViDiHand2 的 `hand_observations.npz`、配准后的 `registered_hands.npz` 和 `registered_cameras.npz`、EgoFound3R 接触证据。确认接触窗交 `agile_windows.json` 及带算法来源的局部修正 NPZ。两侧分别记录观测、补帧和缺失。 |
| Agent 3 · 仿真执行 | 场景与碰撞资产、双手和物体参考、确认接触窗、相机及 R1 配置。 | 运动学预检后，Stage 0 交 `stage0_trace.npz` 和空载跟随证据，Stage 1 交 `paired_targets.npz` 和窗内外一致性清单，Stage 2 交 `multicontact_trace.npz`、`verdict.json`、接触 CSV、相机位姿与视频。Agent 4 用已验回合作母本，Agent 5 用该次实际执行文件做回合交付。 |
| Agent 4 · 变体 | 一条已验的母本、场景资产、冻结轨迹与变更条件。 | 变体参数和父子哈希清单（例如 `variant_manifest_portable.json`）、更新后的资产及 pair。经同一执行入口复跑后保存自己的 trace、视频和判定。每个变体独立交 Agent 5。 |
| Agent 5 · 数据交付 | 本次实际加载的 pair、同次 trace、控制指令、相机、视频、资产和初态。 | `episode.hdf5` 交观测和状态，`issued_drive_episode.hdf5` 或合并 HDF5 的 `/issued_drives` 交逐子步下发；另存读回、时钟和证据索引。满足训练门槛的回合可以进入后续导出与 RoboTwin 适配。 |
| Agent 6 · 独立核验 | 冻结场景与初态、Agent 5 的指令 HDF5 和对照原记录。 | `issued_drive_replay.npz`、`replay_receipt.json`、误差比较和首次失败环节。实机测试另需实际标定与同步日志。 |

[VGGT 原观测导出](../../pipeline/agent1/export_ras_map.py) · [公共入口与实际文件名](../../pipeline/video_to_r1.py) · [字段与坐标契约](../data/format.md) · [后续验收与恢复](../plan/CLOSEOUT.md)

冻结回合可分别验证下游模块。新原片的 Agent 1 场景与 Agent 2 同源标定要按当次证据签收，之后才给该片的整条管线判定。
