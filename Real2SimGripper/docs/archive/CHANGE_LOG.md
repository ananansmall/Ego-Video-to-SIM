## 公共抓取与释放回归

五条冻结样本启用定站试抬。Stage 2 修正落座前腕姿锚定、授权后的开口意图及撤腕，分开记录承重授权与实测开爪。完整证据在发布版回归的原 REPORT.md。

## 发布整理后的源码

Ego-Video-to-SIM main 的 vendor/Real2SimGripper 和源码 ZIP 发布于 60ca248。权重、输入和运行产物保存在服务器。

## 脚本旧路径收尾

移除 scripts 根层 40 个软链接，调用按诊断、旧实现和兼容转发归位。

## 根目录图与专属入口

根 README 增加目录树。Stage 0 分析直接加载正式实现，移除 Stage 0、桌面压缩以及根 test/scene 和 test/stage1 的旧别名。

## 旧入口、诊断与历史测试归位

脚本实体按用途移入 compat、analysis 或 legacy_examples。ee17 归入 test/history，冻结目标直接读取归档。删除根 external 软链接，第三方实际目录为 third_party。

## 根入口运行说明

场景、双手和移动回归的常用命令集中至根 README。各 Agent 使用说明链接至同一入口。

## 移动回归目录与专项实验

新增 docs/workflow/repository_layout.md。移动批跑在未设置 R1_RUN_ROOT 时默认进入 outputs/regression/；已有输出与显式指定的运行根可继续访问。

## [2026-11-30] 三条正式流程与历史目录解耦

- 桌面实现、VLM 搜索和共用 R1 模块分别归入 pipeline/tabletop、pipeline/vlm 和 pipeline/shared。仍有历史调用方的脚本保留转发。
- 五样本、桌面和 VLM 的配置与输入按用途归位。HOT3D 002078 的模板、两窗和原生文件可直接重建冻结 pair；002088 的 48 帧短片用于双手观测。历史候选通过显式参数传入。
- 三个 Agent 的 test/ 下分别提供可执行 checks、交付说明和 REPORT.md；原地面和接触回归命令保留兼容链接。VLM 子进程继承所选 GPU 并仅释放自己创建的进程组。
- 空历史目录实测记录与命令见[本轮验证](../../outputs/portable-verification.HifBNQdI/REPORT.md)。

## [2026-11-30] 统一第三方源码与资产目录

- 将现用依赖归至 third_party/。公共环境、RAS、HOI、双手和 R1 资产使用统一的依赖根，旧 external/ 为兼容链接。
- 将当前使用的 RoboTwin envs 子集移入 third_party/RoboTwin，保留上游 LICENSE 及旧 envs 链接。真实 Python 导入已读回第三方目录中的 create_table 和 create_box。R1 URDF、网格路径、五条冻结输入哈希和三个 CPU 冒烟检查通过。
- 4D-HOF 的本机编译兼容 wheel 归到对应 vendor/ 下。原目录说明记录邻近 artifacts、file-015 专用 Git 工作树和 RoboTwin 完整上游的用途。

## [2026-11-30] 统一 Agent 3 执行、成片和报告入口

- 将 replay_timing.py、render_source_and_sim.py 和 unified_trajectory_report.py 的实际实现移至 pipeline/agent3/stage2。公共入口的默认物理 runner、成片和报告均定位该目录；显式 runner 和旧 scripts 路径继续可用。
- 旧 scene、hand、stage0、stage1、stage2 转发集中到 pipeline/compat，历史调用用相对链接进入。原 README 首屏显示实际的三路工程结构。
- 五条冻结输入哈希、旧入口帮助、三个 CPU 冒烟和 runner 选取优先级通过。用既有 HOT3D 实测 trace 验证公共入口写出 150 帧误差报告，新目录的成片工具输出完整可解码 150 帧。本轮未重跑 GPU 物理。

## [2026-11-30] 归档根目录旧产物与同步源码发布

- 将根目录的旧数据、输出、调试文件和日志备份集中到 archive/legacy-root，保留仍使用中的四个相对兼容路径。
- 在原目录说明中明确独立工程、总仓发布分支和 Agent 1 实际运行的 RAS checkout。同步许可证下的本地适配补丁、项目源码和验证脚本。
- 现用冻结样本、产物和 456／7 号历史证据仍从原 MD 定位。

## [2026-11-30] 原仓主管线归位与验证

**类型**: 原地整理、依赖接入和回归
**影响范围**: Agent 1–3 公共入口、冻结输入和第三方资源

- 以原 Real2SimGripper 为主管线目录。公共原片、批跑、同源注册和短窗适配走 pipeline 下各 Agent。旧实验 runner 归到 test/stage2_ab，原链接继续兼容。
- 固定五条输入和配套校准、轨迹和碰撞几何到 inputs/frozen。把实际依赖的源码和模型归到 external 与 weights。此前的隔离验证路径保留证据，运行资源指向原仓。
- 新批跑产物写 outputs，保持每次独立运行目录。报告保存末端产物与复现证据，历史成功案例的原路径已核对。
- 原仓五条输入哈希和三项 CPU 冒烟通过。HOT3D 的两个真实接触窗已重生成执行 pair，118 个窗和登记过渡以外的源帧命令逐帧一致。PhysX 跑完新 pair 的 150 帧并核对了四处哈希。分段实跑结果见 docs/mobile/LAYOUT_AND_VALIDATION.md。

- 原仓单卡五条均完成 Stage 0/2 和出片，物理放稳 0/5。456 原片重建、ViDiHand2 与 EgoFound3R 推理、AGILE 与 4D-HOF 原生短测完成。456 跨链注册因 172.6 mm／12.09° 超限被拒绝。

## [2026-11-30] Real2SimGripper 整目录迁移副本

**类型**: 迁移打包和验证
**影响范围**: 仓外迁移副本、运行说明

### 修改内容
- 迁移目录 Real2SimGripper_artifacts/portable.ZfhjhWF9/Real2SimGripper 含主代码、第三方源码、权重、冻结输入和短窗复现数据。
- 副本配置改为相对运行路径，历史实验输出与新主目录分开。docs/mobile/LAYOUT_AND_VALIDATION.md 索引新的迁移说明。
- 副本新增 portable_env.sh，可从目录所在位置解析 R1、重建和手物依赖。详见副本 MIGRATION.md。

### 验证结果
- 五样本路径及输入 SHA-256 校验通过，单卡顺序回放及视频解码通过。原片与 HOI 运行证据、范围见迁移说明。

## [2026-11-30] Agent 2 双手与接触接入公共原片入口

**类型**: 新增与修改
**影响范围**: Agent 2 推理、同帧注册和缓存

### 修改内容
- pipeline/agent2/hand/run_vidihand2.py 迁移 HOT3D 复现逻辑，输入同片内参，用 ViDiHand2 导出左右手 3D，用 EgoFound3R 保留独立接触候选。
- pipeline/video_to_r1.py 串行调度两模型，核对输入身份和输出哈希，支持同目录恢复与跨目录缓存。旧 EgoFound3R 3D 路径由 --hand-source egofound3r 使用。
- pipeline/agent2/hand/register_video_observations.py 保留同片外参与米制 RAS 注册，校验并保存双手与接触来源。
- pipeline/dependencies/README.md 和 docs/agents/agent2/agent2_README.md 更新安装、权重、两种运行方式和证据。

### 验证结果
- HOT3D 002088 逐帧核对左右手和接触候选，验证同目录命中、输出哈希不变及跨目录恢复。
- 已知 RAS 变换的夹具恢复正确，米制双手与同帧接触字段验证通过。公共失败状态与接触窗合并冒烟通过。

## [2026-11-30] 单卡部署短测与目录状态复核

**类型**: 文档和验证
**影响范围**: Agent 3 迁移说明、目录交接

### 修改内容
- docs/agents/agent3/SINGLE_GPU.md 记录 A6000 部署、缓存清单、单卡命令与 dgx56 实测证据。
- docs/agents/agent3/agent3_README.md 链接单卡部署说明。
- docs/mobile/LAYOUT_AND_VALIDATION.md 更新公共实现、兼容入口和 GitHub 发布位置。

### 验证结果
- 核对 GitHub 已发布的 Agent 1、Agent 2、Agent 3、VLM 核心文件与 dgx56 字节一致，Real2SimGripper 为普通源码目录。
- dgx56 单张 A100 完成 456 的缓存校验、300 帧运动学与物理回放。端到端结果、可用视频和放稳判定见单卡短测说明。

## [2026-11-30] 单卡串行冻结输入回归

**类型**: 修改
**影响范围**: 批量回归入口和 Agent 3 运行说明

### 修改内容
- pipeline/run_mobile_suite.sh 默认单 worker，支持 R1_SUITE_MANIFEST 指向另一份冻结清单。
- docs/agents/agent3/agent3_README.md 记录单卡批量命令和上游缓存的适用范围。

### 验证结果
- dgx56 上 Bash 语法检查与五样本文件、SHA-256 检查通过。参数探针验证默认单 worker、独立产物目录及含空格的自定义清单路径。未启动物理仿真。

## [2026-11-29] ep4 双手 Stage 1 与手侧路由

**类型**: 修改（公共入口加性扩展） + 新增（仓外 ep4 双手包与产物）
**影响范围**: examples/egoexplore/video_to_r1/merge_agile_contact_windows.py、examples/r1_multicontact/replay_multicontact.py；仓外 W=bimanual-stage0.Iupbqnhq/ep4

### 修改内容
- merge_agile_contact_windows.py：窗口可声明 hand_side（默认 right，行为逐位不变）；left 窗口路由到 T_world_pad_left/grip_left 并要求落在 left_pad_valid 观测行，锚门按手侧各自的观测掩码校验，窗外两侧目标逐项断言与冻结基线一致（handoff 检查扩到左字段，NaN 相等比较），summary 记录 hand_side。A/B：原版与改后在同一 right-only windows 下 pair 文件摘要与数组逐位一致。
- replay_multicontact.py：dual-arm（pair 带左手字段）时 transplant 种子按已解块（count=10，右臂+躯干）索引 scratch_arm_idx，修 (10,)→(16,) 广播崩溃；单手路径索引等价、行为不变。

### 验证结果
- 帧核对：file-003 parquet episode_index=3、F531-840 连续 310 行；旧 EF3R 拟合轴在窗内 297 行、最后 F827（F828-840 缺失）；官方 tracker 双腕 310/310；左触觉触发段 F531-561/F810-833（视频确认持大烧瓶=另一物体）。
- ViDiHand2（ace-ego-hand 环境，GPU6）：310/310 帧双手有效；经已核实 dense 相机链 ×1/0.5895 注册，速度相关性 vs 旧 EF3R 拟合 0.97/0.84、Kabsch 残差 P50 24/34mm，vs 官方腕速度相关 0.51/0.52；叠加视频 ep4/vidihand2/ep4_bimanual_fit_overlay.mp4（左上原片+当前拟合，来源标注）。
- 窗口：grasp_lift_right F571-640（锚 582/595/620）与 place_release_right F780-827（锚 799/811），统一几何求解器生成校正（物体按网格中心 +33.25mm 抬偏生成后恢复冻结物姿），Stage 1 抓取对齐屏 52/52 全对齐；左无确认窗（视频 F825/F830 左手持大烧瓶）。
- 新 pair sha256=27cbcad76e3ff72ac53f3cc079d27b1544a7f5a7f12089a2d31ee2f18f507f37，被 Stage 2 实际加载（verdict loaded_pair_sha256 同值），310 行 2585 物理子步完整回放 exit 0，left_goal_frames=297（执行器真实驱动左手）；窗外两侧目标逐位等于冻结基线。
- 路由自检（合成 left 窗，非交付物）：右目标全段逐位不动，左窗内改、窗外逐位不动，manifest 记 hand_side=left。


## [2026-11-29] Round 3: 同源相机视角成片并入公共入口（source_camera_sim + 左原片右同源同步）

共享改动（三文件 + 清单）：`examples/r1_multicontact/render_multicontact.py`（71701ecb…→ 新 sha，含 `--registered-cameras` 源相机渲染）、`pipeline/video_to_r1.py`（2f8c20ba…→ 新 sha，`--registered-cameras` 组合段透传 + 产物登记）、`pipeline/validate_mobile_suite.py`（套件级 `registered_cameras` 每案例键 + sha 校验）、`configs/mobile_suite.json`（chairbottle 增 `registered_cameras` 输入）。物理与五样本输入（stage0/video/pair/geometry）未动；门值 50/40mm 未动；A 版与既有产物未改（新增 `test/runs/stage2/chairbottle-real-fpv.hUaFm5Ds/registered_cameras_37frames.npz` 为新文件：证据 npz + 配准证据 JSON 的内参 fx424.07/fy421.37/cx192/cy344/384x688，sha 5fc438f3…）。

1. 渲染器：`--registered-cameras`（本世界系 OpenCV c2w）存在且带内参时，对每个有效行把同一份仿真状态（q_actual/actual_object）从注册相机渲染：`source_camera_sim.mp4`（全 592 行时间线，无注册行保持上一注册视角并打"Held from F{n}: no registered camera at F{m}"斜杠说明）+ `source_camera_sync.mp4`（仅注册行，左=原片帧右=同机位仿真，标注 F 帧号与黑红图例）+ `source_camera_sim_frames.csv`（逐行 sim 帧↔源帧↔registered↔held_from，用于一致性核对）。黑红指垫投影与图例（Black: Stage 0 pad (registered) / Red: measured pad）直接画在源机位画面上。相机放置做 OpenCV→SAPIEN 轴映射并过 `check_projection` 探针。
2. `--stage0` 黑红指垫绑定放宽：包内无 `agile_pair_manifest.json` 时按共享源帧轴绑定（456 即此情形，456 四视图/同步片首次带黑红指垫与图例）；有 manifest 时仍强制 sha 绑定。
3. 组合段身份：`registered_cameras` 进入 compose 身份与产物清单，五样本运行自动产出（无注册输入的样本自然跳过→该项 BLOCKED）。

两样本 compose 重渲染（公共入口 stage 级，输出 `camera-contact.loSsWzVr/replay/round1`）：
- **chairbottle**：`source_camera_sim.mp4` 592 帧/15fps（37 个注册机位 + 保持帧斜杠）、`source_camera_sync.mp4` 37 帧（左原片右同机位仿真）、`source_camera_sim_frames.csv`（592 行与 trace source_frames 逐位对齐，37 注册行与 npz source_frames 相等，held-from 单调）。一致性抽检：sync F0 左面板与原片 F0 平均像素差 2.9（编码噪声级）；同步左面板取帧由渲染器按源帧索引顺序读取并断言数量。取景：F0/12/20 桌前到位可见（机器人立于注册机位=原片拍摄位，夹爪/瓶同框）；F24-38 抓取瞬间无注册机位（37 帧采样不含），由四视图/右腕覆盖。
- **456**：无任何源相机注册（0/300 帧）→ 同源项 BLOCKED，不产 source_camera_sim/sync；四视图/独立 ZED/右腕/左右同步照常产出，且首次带黑红指垫投影与图例（F75 抓取/F95 离台/F150 搬运抽帧图例与红线可见）。

黑红指垫审计（round1 trace）：chairbottle 黑线==pair（0.0mm/0.0°），下发→实测 max 12.6mm；456 黑线 vs pair P95 289.41mm（pair 出自 contact-policy 重定向链，非逐位取自该 stage0；与 A 版记录一致），接近段 pair→下发 p50 0.5mm、下发→实测 max 15.7mm。


## [2026-11-29] Round 1: 456/chairbottle 站位与物理公共入口修复（approach 净空 + anchored 搬运 + 承重压紧）

公共入口共享改动（`pipeline/stage2/replay_multicontact.py` 为 `examples/r1_multicontact/replay_multicontact.py` 的符号链接，单一实现；sha256 51c2b51b…→b1503723…；`configs/mobile_suite.json` runner_args `--carry-path reference`→`source`，c91c7b29…→1aac08ae…）。物理门值（50/40 mm）与五样本输入 sha 全部未动；A 版 `five.b80uelkZ` 与既有历史产物未改动（`find -newer` 校验为空）。

1. `_probe_support_clearance` 支持带 `collision_mesh` 的支撑（原实现对 mesh 支撑整段跳过 → 探针法接近净空修正对 456/chairbottle 全部失效，456 腕相机 F47-53 碰桌）。mesh 顶面口径与 `carry_support_clearance` 一致（footprint 内最高三角顶点）。新增 `_support_seat_surface`（盒支撑保持原严格 footprint 判据；mesh 支撑同前述保守口径，`test_seat_surface.py` 自检通过）。
2. 接近净空修正数据驱动化：探针存在且存在 authored 闭爪事件时，对慢关前各行按探针证据计算抬升（原先只在 `--acquire-clearance`/`--scene-geometry-correction` 下生效）。探针无碰撞 → 零偏移 → 行为不变（chairbottle 实测 0 帧）。
3. `--carry-path source`（共享 runner_args）：搬运改走 anchored carry（行进段保持实测拾取高度 ≥50 mm、到站停稳后 anchored lower 落座目标支撑、承重由既有 50/40 mm 门与 release gate 把关），替代"沿冻结参考路径"——456 参考路径在 F118-123 穿桌面（最低 −21.6 mm，回放实测参考净空 39.35 mm<40 mm 门在 F103 预阻断）。
4. 承重压紧（armed measured seat press）：authored open 行武装、门未授权期间按 auto-grasp 路径同款限速（gap+0.6 mm/行，2·rest_span·substeps/transfer_count 封顶）从实测 pad 压紧落座；已验证载荷行保持压紧位姿不回弹；seat_wait 生效时让位于其自带 bounded descent（其原始 0.3 mm 收敛收养保持原样——放宽会导致指-椅磨碰，round1-fix3/4 实测 54 帧后回退）。

两样本验证（公共入口 + 只含两条的临时清单 `camera-contact.loSsWzVr/replay/round1_two_cases.json`，先过 `--check-inputs`：`Checked 2 cases: files and configured SHA-256 digests match`；GPU nvidia-smi 选卡 3；输出 `camera-contact.loSsWzVr/replay/round1`）：

- **chairbottle**：到站停稳（settled 500/592，F24 停稳→F30 双指）与夹持（bilateral 562，首 F30）保持；搬运阻断消除（A 版 F126 reference_local_clearance → 无阻断，transport 88 行 F43-130）；瓶落到木椅座（净空 −192 mm 稳定）；**release gate 首次授权**（armed 压紧 F156-169 → 载荷 F171-173 连续 3 帧 ≥0.05 N·s 门 → authorized F173-229；A 版 release_events=0）。开爪指令仍未执行（载荷在授权后仍振荡，seated_stable 门未稳）——如实记 unresolved。躯干实测 [62.6,75.3,33.4]° 仍超 [35,45,18]° 包络（A 版 [61.5,74.3,31.4]°），根因是 pair 站位 [1.3,0.97] 距瓶 0.835 m、方位偏 ~76°（注册相机 37 帧显示作业侧为桌南缘）；本轮未动 pair 站位，记录为下一轮项。
- **456**：F47 腕相机碰桌 10 帧→4 帧（F50-52 残余为探针/主跑轨迹差，压紧 29 行最高 14.6 mm）；F103 搬运阻断消除（transport 14→109 行 F89-199，盒落椅座 −202 mm，seam 26.2→2.3 mm）；target_to_measured P95 876→22.9 mm；release 仍 0（座面载荷 0.78 N=15×门限出现在 F230-232，授权 pending F232 起、3 帧确认窗内载荷已消失——座面接触弹跳耦合，记 unresolved，证据 chain 在 multicontact_trace/CSV）。新增指-椅擦碰 11 帧（F276-298，持物段指尖贴椅面），较 fix1（0 帧）为回归、较 A 版 10 帧接近段碰桌为不同相位。
- 黑线（Stage 0 指垫）与 pair `T_world_pad` 逐元素相等（0.0 mm/0.0°）；下发对实测跟踪 ≤12.6 mm（max）；pair 对下发的大偏差集中在搬运/落座段（p50 758 mm）——是 anchored carry 对源脚本轨迹（穿家具）的有意替换，执行层 `command_fk_to_measured` P95 7.0 mm。
- 迭代留档：round1-fix3/4/5 已删除（中间态），证据链在 CHANGE_LOG 与 /tmp/round1*.diff；复现命令见 `docs/mobile/README.md`，临时清单与正式清单共享参数一致。
- 下一步：456 座面弹跳与 chairbottle 开爪执行为同一"落座-承重-开爪"接缝；建议把 anchored lower 的收尾对齐 authored open 窗并引入持压+缓开爪（不降门值），再回归五条。

## [2026-11-29] HOT3D 002078 双手 Stage 0

**类型**: 修改（公共 Stage 0 脚本加性扩展） + 新增（仓外双手包与产物）
**影响范围**: scripts/stage0_trace.py、scripts/stage0_freeze.py、scripts/stage0_render.py；仓外 W=Real2SimGripper_artifacts/bimanual-stage0.Iupbqnhq

### 修改内容
- scripts/stage0_trace.py：validate_trace 增加可选左手字段（T_world_pad_left / left_pad_valid / grip_left 与 hand_observed_left / hand_filled_left / hand_missing_left 三态掩码，NaN 缺失行必须标 missing），pair 分支按 map 透传以上键与 base_se2；单手路径行为不变。
- scripts/stage0_freeze.py：冻结管线抽成 freeze_side()，右手沿用原顺序；trace 带左手时以同一共享策略对左手做短缺口插值与自由段平滑（缺失行保持 NaN 不外推、逐侧按各自指垫-物体距离做接触保护），manifest 增加 bimanual 段，diff CSV 追加左手列。
- scripts/stage0_render.py：sequence/IK-preflight 两种模式支持左手目标（限位逐帧 IK 或 solve_wbc_track secondary_tgt 双手联合全身 IK），四视图加蓝（左目标）/洋红（左 FK）轨迹与第三条观测条，CSV/metrics 增加左手误差与掩码列；无左手字段时输出与原来逐位一致。

### 验证结果
- 兼容性：对 round4 hot3d 归档 trace，用原版与改后 stage0_freeze.py 各跑一次，stage0_trace.npz 全键逐位相等、CSV 右手列逐位相等（compat/orig-firstpass-v1 对照）。
- 输入核对：clip-002078.tar 官方 MANO FK（mint-inference 环境）对 audited 左右手 NPZ 逐位相等（max_abs_diff=0）；回投重算与归档 coverage JSON 逐帧一致；can=uid 183136364331389（can_tomato_sauce，BOP 12）与 v6 obj_source 150 帧距离 0.0 m。
- 双手 Stage 0：W/hot3d-002078/ 下 stage0-source、stage0-firstpass-v1、stage0-render、stage0-render-preflight、package、projection、dual_follow 七个子目录，右手输入与 v6 pair 逐位相等，左手缺失 F0-11 保持 NaN+missing，无邻步异常；下游 from_stage0 交接通过（T_world_pad_left/left_pad_valid/grip_left 均到执行器合同）。

# Change Log

## [2026-11-29] 双手输入与 2D 快测验收

- 更新移动主管线合同、数据格式、Agent 2 交接和目录验收页。明确 ViDiHand2 双手 3D、EgoFound3R 接触候选、单手 HOI 与双手映射、Agent 3 的 GT 快测和统一四视图。
- 新增 ep4、HOI4D 单轨和 HOT3D 两条的 2D 投影证据，核对源帧、平滑行数、左右手字段、接触窗口和实际台面来源。当前未修改生产映射或重跑物理。

## [2026-11-29] 源相机与夹持首段验收

- 更新 [目录布局与五样本验收](../mobile/LAYOUT_AND_VALIDATION.md#5-相机站位和耳机盒首抓复验)，补源相机视角缺项、Chairbottle 注册和站位证据、456 离台与搬运阻断帧。核对相机和物理 trace，并抽看两条的原片、四视图、机身和腕部关键帧。

## [2026-11-29] 目录图与五样本成片验收

- `docs/mobile/LAYOUT_AND_VALIDATION.md` 和 `layout_sizes.png` 记录实际占用、规划目录树、两轮验收和五条视频。移动主管线 README 链接到此页。
- 核对仓外 `five.b80uelkZ` 的五个实际 pair 哈希和 40 个 MP4 的完整解码，确认搬运帧数与同参数参考组一致。保留原目录和原仿真产物。

## [2026-11-29] 五样本公共启动命令

- `pipeline/run_mobile_suite.sh` 复用现有五样本清单与参数，提供输入校验、分阶段启动、GPU 透传和仓外独立输出。
- 更新 [移动主管线运行命令](../mobile/README.md#五样本公共回归入口)。验证 Bash 语法、五条输入摘要、参数透传和两次独立目录分配。完整仿真由测试 Agent 继续执行。

## [2026-11-29] 固定移动五样本回归入口与配置

- `configs/mobile_suite.json` 固定五条既有输入及文件指纹，统一历史参考回放参数与 `configs/mobile_physics_gates.json`。Stage 1 编排改读 `configs/mobile_stage1_corridor.json`，两份配置与原引用逐字节一致。
- `pipeline/validate_mobile_suite.py` 支持输入只读校验、清单里的共享参数和独立输出目录，已有产物的目录会拒绝写入。
- 验证五条 pair 指纹与上轮实际加载回执一致。故障注入确认摘要不匹配和输出目录被占用时会提前退出。未启动物理或渲染，完整回归由测试 Agent 执行。命令见 [移动主管线](../mobile/README.md#五样本公共回归入口)。

## [2026-11-29] 五样本 Stage 0.0 站姿与统一物理 A/B

- `scripts/stage0_render.py` 与 `scripts/compat/large_range_track.py` 复用连续全身 IK，加入限速底盘朝向参考、躯干扭转递增软代价与独立机身 ZED，记录指垫、视线、姿态及净空代理。
- `pipeline/validate_mobile_suite.py` 在同一入口跑五条冻结输入的运动学与 R1 物理，共用 50/40 mm 配置并保存逐样本回读。参考和源搬运路径均完成五条，完整抓放 0/5。
- Chairbottle 的累计俯仰 P95 114.90° → 44.02°，仍有背向与 178 帧负净空代理。未将本次运动学候选下发到物理。复现命令、视频与分阶段结果见 [Agent 3](../agents/agent3/agent3_execution_history.md#五条统一的姿态预检与物理回放2026-11-29)。

## [2026-11-27] ep4 公共入口与同台释放验证

- `examples/egoexplore/video_to_r1/run_pipeline.py` 在写阶段日志之前创建运行目录，支持仅 pair 的新目录运行。`test/pipeline/run_summary_smoke.py` 验证真实退出码和下游中止。
- `examples/r1_multicontact/replay_multicontact.py` 同台按实际持物离台与承重分辨抓、搬和放，保持冻结搬运路径。放置进站从实测关节连续重解，承重前保持闭爪。
- 同源验证冻结 A 与零接触 B。A 恢复 F827 授权和 F828 开爪，续跑放稳仍未验过。B 新旧 runner 物理 trace 逐字节一致，证据指向初始注册手路与接触窗覆盖。归档 A/B 视频和逐帧结果，未启动其他样本。详见 [Agent 3](../agents/agent3/agent3_execution_history.md#ep4-公共交接分段验收)。


## [2026-11-27] Chairbottle 底盘路径先规划与锁定退出回接

- `examples/r1_multicontact/replay_multicontact.py` 与 `scripts/compat/bp14_dual_arm_sim.py` 增加显式实测关节回接，并保留原机械限位和速度界。F0–93 隔离物理中，F45 命令步进 188.97→6.38 mm，下发到实测 39.84→4.58 mm，前缀无支撑碰撞与自碰。
- 同场景用真实桌椅和底盘足迹做世界 SE(2) 规划，再以同一源帧轴实际回放 592 帧。碰支撑 498→0 帧，底盘末帧到下发 1.86 mm。腕姿、停稳标志、限位及抓放仍未通过。
- 456 A 完成 300 源帧搬运盒姿证据复核。F103 接缝及 F108 同帧投影不足，保留已验证的放稳和撤腕版本，未发布新搬运 pair。数据、复现命令和视频并入 [Agent 3 说明](../agents/agent3/agent3_execution_history.md#先验底盘路径与实测关节回接)。


## [2026-11-27] Stage 0 平滑、全身求解与物理跟随分层复核

- 同一冻结 Chairbottle 指垫、瓶姿及场景完成固定底盘和连续全身 IK 的 592 帧 A/B。全身 IK 的目标到计划 FK 位置 P95 为 16.57 mm，固定底盘为 386.00 mm。全身 IK 的实际底盘 F94 首碰桌，后续共 498 帧碰支撑。命令到物理回读位置 P95 为 2032.50 mm。此对照隔离了求解可达性和物理底盘路径的差别。
- 分层复核 456 历史 A 的冻结 Stage 0、最终 pair、规划 FK、实际下发和 250 Hz 物理读回。搬运段实测对下发位置 P95 为 3.85 mm，黑红差距主要来自参考和下发运动路径。记录前段进爪碰撞、承重面与原落姿冲突的证据。
- 456 A 同场景、同配置启用进爪净空、椅面落姿和清离后连续撤腕。碰支撑 42→0 帧，离台峰值 52.48 mm，撤腕净位移 136.34 mm，实测独立支撑 2.068 s。维持 50/40 mm。机械关节读回与源参考保真仍未过，未启动五条回归。
- 数据、视频和复现入口集中索引在 [Agent 3 验收](../agents/agent3/agent3_execution_history.md#平滑求解与物理跟随分层对照)。

## [2026-11-26] Round 15(重写):公共交接修复 + 硬/软姿态 A/B + 旧agent同预算A/B + 五样本回归报告

- **`test/runs/tabletop/pickplace7-regress.dwfrun-6/audit.json`**:7号桌面正例冻结回归 PASS
  (audit exit=0, 11/11 审计项过, carry 滑移 0.0717mm, 独立支撑 0.532s>=0.5, 末15帧漂移 2.631mm<3)。
- **`scripts/compat/large_range_track.py`**:encode 把"前帧弧度当归一化坐标"的 bug 修复 — encode=True 改为
  显式 unit=(value-low)/span 归一化并恒用真实角度驱动耦合; frame_bounds 改 torso_pitch_project 纯弧度投影;
  模块级 torso_encode_selfcheck() 断言。sha256 719b49dd...→ecf070f6...。零姿态/前帧弧度 299 窗 decode(encode)<=5.55e-17rad。
- **`examples/r1_multicontact/replay_multicontact.py`**:commanded_pad 记录改回实际下发 FK(FK(issued_arm,issued_base)),
  不再残留目标参考。sha256 67f934f1...→f2769a81...。冻结 456 pair 断言 commanded_pad==command_pad_fk p95=0.000mm。
- 修复 A 使 456 轨迹真实改变(verdict 129 项 diff):joint_step_over 240→0、bilateral 0→71、transport_confirmed 0→23 变好;
  target_to_measured p95 309.3→537.1mm、premature_transport 70→128 变差。run owner 裁决采纳正确修复,
  修复版轨迹为新基线(test/runs/multicontact/encode-fix/456-fixed5/)。
- **硬/软姿态 A/B(同一冻结 pair, test/runs/stage2/{456-A,456-B,ep4-A,ep4-B})**:456-A(PASS,硬包络躯干实测 in [12,16,18]),
  456-B(PASS,真soft,B 无 CONFIG_ERROR),ep4-A(FAIL:计划层硬包络保持但实测躯干超限 54 帧→hard gate 判 false),
  ep4-B(PARTIAL:soft 主路径生效但 rejoin 段 16 行残留 dispatch 硬裁剪)。soft 配置 pose_ab_soft.json sha fd0e100a...。
- **旧agent同预算 A/B(456, test/runs/stage2/ab456/)**:no-agent 4 候选最佳 158.19mm、agent 指导 4 候选最佳 163.81mm,
  均 FAIL(>50mm)。根因非站位:搬运段 carry 未带走物体。远端 VLM 不可达(RC=7)→agent 臂为失败帧实测误差的确定性候选,
  如实登记。
- **五样本联合回归(test/runs/stage2/regress-*)**:456=PASS(其余 4/5 FAIL)。首断点:456→物理实测层 F149;
  ep4→L2 计划IK F531;HOT3D→物理离台;HOI4D→计划IK/可达 F31;Chairbottle→物理承载(落地 525 帧)。
- **`archive/sample-history/r1_multicontract/runs/five-case-review/REPORT.md`**:顶部新增 Round 15(重写)章节(7号/旧agent核对、
  两处修复 before/after sha、硬软 A/B 生效配置与子步目标、旧agent A/B、五样本回归表 + 复现命令 + sha256)。
  改动前 sha256 b385104a...→改动后 3ea14fa2...;备份 REPORT.md.round15-before-20261126034316。



## [2026-11-22] Round 6: 7 号下放期摆动抑制(放稳漂移 19.65→3.05mm,仍差 0.05mm 过门)

- **examples/pickplace7-mobile-grasp/replay_paired_scene_new.py**:开爪/抬升序列由
  "向低位 lift_q 扫掠"改为"实际位姿零速度保持"。round5 根因复核:开爪后命令把手臂从
  驻留实测高位 (pad z≈1.05) 沿 lift_q (z≈0.82) 下拉扫掠, 指尖扫进已落座盘
  (i=133 实测指2 冲量 2.55、盘单帧被推 9.8mm), 是 19.65mm/1s 漂移的主要来源。
  改为对实际 pad/关节做恒持 (零速度保持), 手指停在盘上方不再扰动。
- **数据驱动**:逐帧 trace 复核确认下放期 solve_seat 重解使 pad 水平摆动 26–51mm/帧、
  鸭被甩侧倾落座后摇摆——所有 solver 扰动 (joint_step_max/权重/步长/垂直锁定/平滑逼近)
  均破坏落座或释放门, 属刀刃耦合不可静默改动; 开爪后扫掠可安全消除。
- **结果**(round6/pickplace7/): **settle-1s 末 15 帧漂移 3.047mm** (round5 19.65mm,
  改善 6.4x), 释放门 pass (F103 授权/F129 实测开爪), 盘在盘面范围内, 无家具/地面
  碰撞; **3.047 > 3mm 门槛, 差 0.047mm FAIL**。
- 残余根因: 下放期 solve_seat 使鸭 ~58° 侧倾落座, 低摩擦盘面持续摇摆/滑移
  (窗口内单调滑移 0.14–1.05mm/帧, 无手指冲量), 属下放配平刀刃耦合, 需 solver
  连续性重构 (out of minimal-diff scope) 才可压到 3mm 以下。


## [2026-11-21] Round 5:哈希链接通、公共执行时序修复、硬门槛如实计数

- **Stage 0→Stage 1 哈希链接通**:456/ep4 的 round4 first-pass 冻结 Stage 0 真正进入 Stage 1
  (456 复用 round3 已验证 AGILE 修正仅重绑哈希;ep4 按实测证据重建几何窗),pair manifest 的
  stage0_sha256/pair_sha256 与实际字节核对一致,R1 verdict loaded_pair_sha256 同步核对。
  窗外一致性保留(456=110 帧、ep4=19 帧位级相等),走廊接缝门通过。
- **`examples/r1_multicontact/replay_multicontact.py` 执行时序修复(全样本共享)**:
  计划侧 acquire 冻结(抓取尝试段底盘参考钉到站站位)、运输门全钉(短暂触碰不放行搬运,
  新增 transport_confirmed_rows 诚实计数)、臂目标随锁冻结+固定站位重解+分支 transplant、
  臂关节速度前馈、躯干 pitch 包络硬界(torso_pitch_coordinates 交空改为投影;frame_bounds
  逐帧投影;ik.torso_pitch_relax 入配置,round5=false)、驻停左手障碍球、机械最小开口下限、
  四层误差(目标→IK→下发→实测)与 hard_gates 块入 trace/verdict(add-only)。
- **`examples/egoexplore/video_to_r1/corridor_seam.py`**:grasp_aligned_pad 支持 mesh 中心偏移
  与逐走廊固定接近方向(源手指向轴);seat_down_objects 改用 A04 落体实测静止高度(替代
  支撑顶+半高算术),预抓取行 x/y 钉出生点位。
- **`examples/egoexplore/video_to_r1/merge_agile_contact_windows.py`**:接入
  widen_grasp_aperture(456 开口 15.2mm→按盒宽收紧)、--rest-origin-z(A04 落体)、mesh 中心
  口径的对齐筛;修复 grasp_alignment 摘要对字符串数组求和的既有崩溃;落座顺序调整为
  先落座后对齐。
- **`scripts/compat/large_range_track.py`**:torso_pitch_coordinates 硬投影;frame_bounds 躯干预投影;
  求解器障碍项支持随底盘平移。
- **`examples/pickplace7-mobile-grasp/replay_paired_scene_new.py`**:释放门改"承载连续 3 帧+
  无家具碰撞"(旧 bilateral 项在盘自然落座后使门永不满足);开爪前新增静置驻留(盘速
  <0.3mm/帧 连续 3 帧,至多 25 帧);门未满足前夹爪保持闭合;ROOT 路径修正。
- **新增**:`round5/scripts/drop_test.py`(A04 落体实测静止高度)、
  `round5/scripts/build_round5_inputs.py`(456/ep4 Stage 1 输入构建,数据驱动)、
  `round5/scripts/render_closeout.py`(closeout 三维渲染+provenance)、
  `round5/shared_stage2_config.json`(round5 冻结策略:硬躯干+最小开口)、
  `round5/PLAN.md`、`round5/REPORT_round5_section.md`。
- **系统性发现(量化入 verdict)**:约定硬躯干包络 [12/16/18]° 与注册站位物理不兼容
  (站位搜索最优残差 456=166.6mm / ep4=191.1mm;r4 的按误差放松对可达性是承重项)。
  按真实门槛计:完整抓放 0/5;反例门(短暂触碰不搬运)456/ep4 通过;自碰门(除同爪指对)
  456/ep4/hot3d/hoi4d 通过、chairbottle 5 帧未过;释放正对照(承载后开爪)7 号通过;
  放稳漂移门 7 号未过(19.65mm/1s;根因=下放配平摆动,r4 基线 3.80mm 对照保留)。
- **测试执行身份**:环境无 gpt-6-luna,测试子智能体按实际模型 GLM-5.3-Flash(最高推理档)
  执行并如实登记;其独立核验发现的四处报告表述错误已修正(摘要句证据化、456 盒滑移 213mm
  如实记录、归档三条门槛计数按 verdict 修正)。
- 报告与台账见 examples/r1_multicontact/runs/five-case-review/REPORT.md 顶部 Round 5 节;
  产物按 round5/<样本>/<运行ID>/ 组织。


## [2026-11-21] Round 4 收尾证据复核

- 核对两条 r6 的 pair、Stage 0 哈希、接触与物理裁决，记录实际未通过的门槛。
- 在当前五样本报告集中登记五条 Stage 0、r6 结果和 Round 5 交接。


## [2026-11-19] 简化五样本执行交接

- 将 dgx56 的 PRO_PROMPT_STAGE012.md 改成按目标、公共行为、回归和交付组织的任务书。保留原报告的详细技术方案，由执行 agent 确定实施顺序。

## [2026-11-19] dgx56 五样本入口与产物导航

- 文档总览优先指向当前 round3 报告、执行指令及三维产物清单。
- 当前报告新增服务器执行状态及五步计划，五个样本的 Stage 2 视频按同一目录结构查找。历史失败和原始日志仍可从旧路径复现。

## [2026-11-19] 五样本统一 Stage 0–2 求解与验收方案

- 在现有五样本报告补全场景前置、两次平滑、局部 HOI 底盘驻停、全身 IK 多解选择和物理门控。
- PRO_PROMPT_STAGE012.md 提供五样本共用实现、命令、7 号正反对照和 Luna xhigh 串行测试交接。
- 核对现有平滑、R1 IK 和 7 号复现脚本。此项为文档更新。

## [2026-11-19] 五样本三维工作流和渲染身份校验

- Stage 0 与 Stage 1 使用同一 R1 三维渲染入口，读取实际对象和支撑资产。Stage 1 显示接触修正权重，归档输入预览保留来源标记。
- 物理渲染在创建场景前核对 pair 与 trace 的完整源帧轴及已有 pair SHA-256。
- 456 和 ep4 共完成四段全长运动学视频。HOT3D、HOI4D、Chairbottle 完成三维输入预览。五个样本均有物理回放视频。HOI4D 269 帧正例及 156 帧旧 trace 错配负例通过。
- 验收、视频、逐帧数据和复现命令汇总于 examples/r1_multicontact/runs/five-case-review/round3/REPORT.md。

## [2026-11-19] Stage 0 到 Stage 1 公共交接

- 公共入口固定视频、Stage 0、配准、窗口及修正文件的身份。以源帧对齐 R1 模板和冻结映射，核对窗外指垫、夹爪及物体命令。
- R1 按声明换算底盘 yaw，在 trace 和 verdict 中记录实际加载的 pair SHA-256。审计与报告使用同一条 trace。
- 456 和 ep4 公共入口完成，窗外分别 128/128 与 310/310 帧一致。ep4 使用空窗基线。两个物理回放均未形成双指接触。456 修正哈希篡改负例被拒绝。
- 设计、证据、复现命令见 examples/r1_multicontact/runs/five-case-review/round3/REPORT.md。

## [2026-11-19] 公共入口故障摘要与五样本阶段进度

- 更新管线总览，按实际运行区分冻结对照、候选、阶段证据和缺项。
- run_pipeline.py 在子命令失败后保存本轮摘要。新增 run_summary_smoke.py 检查旧摘要覆盖与下游停止。
- dgx56 隔离 CLI 回归六项通过，覆盖新目录、旧摘要、缺输入、允许缺输入、缺解释器和正常输出。


## [2026-11-19] 移动抓放的三阶段验收工作流

docs/00: Stage 0 / Stage 1 / Stage 2 (MP4, per-frame metrics, physical replay).


## [2026-11-17] 底盘与躯干的渐增运动代价

- WBC 将底盘对参考速度的大修正、实测对应的速度变化、躯干累计俯仰引入二次与四次运动代价。小动作保留连续性，既有底盘、关节和躯干边界继续生效。
- 通用 R1 `--progressive-motion` 在同一个实测接触试跑后求线性和渐增分支。只在已验证搬运中段混合，保留起夹与落座的已验指令，帧间限速后复核关节和躯干边界。
- 耳机盒 P95 底盘线加速度 5.54→4.41 m/s²、偏航角加速度 542.66→367.45°/s²，独立承重保持 1.868 秒。Chairbottle 后半段保住承重释放，但偏航角加速度 10.07→15.40°/s²；这个样本继续使用原通过版。两条均保留同一仿真速度。


## [2026-11-17] 基于实测接触的全身抓放回放

- 通用 R1 入口增加 `--contact-policy`。保存 250 Hz 实测接触试跑、物体系抓姿及开口锁定、双腕有效性与持物手优先级、沿已有路点的站位前移计划。
- 释放分别读取双指和目标支撑的同物理步载荷。修复切换支撑的第一行丢失开口意图。保留已刚性的原始目标，避免等价重投影触发全身 IK 换支。
- 接入按支撑命名的世界坐标碰撞网格，报告双腕命令误差、底盘加速度、站位提前量、开爪与独立承重。四视图对照和独立右腕按实际仿真时间播放。
- 接触自检覆盖未接触、空中释放、重复抓放、源帧平移、等价刚性目标及站位前移。释放自检覆盖换支撑和缺少稳定载荷。ep4 同输入复跑保持 276 行持续双指和 217 步独立承重。
- 修正接近阶段与已持物时的开爪权限。在已观测目标支撑承重且撤腕会打断交接时保留站位和抓姿，载荷消失时有界下降，到达稳定承重再开。几何拟合提供的落座修正必须对应同源帧和实际夹持窗。
- 耳机盒、Chairbottle 后半段、ep4 的独立承重分别为 467、216、217 步。耳机盒仍有家具碰撞，Chairbottle 全段第一程失败，ep4 底盘提前量未通过。验收包含实测双腕覆盖、跟随误差、底盘抖动及对照视频。


## [2026-11-17] R1 双臂全身拟合与关节连续跟随

- 通用 R1 回放接入同帧左、右指垫目标，一起解两臂、底盘和躯干。继续支持仅右腕轨迹；左腕缺测行不添加目标。
- 全身最小二乘使用实际底盘和关节的帧间位移与变化量。底盘参考权重与连续性分开，关节命令按 250 Hz 子步线性插值。
- dgx56 对同一 ep4 输入执行速度、底盘参考权重、腕姿权重与插值对照。半速腕姿权重 10 的版本独立承重 217 步并直立，保留为可复现对照。复核 bp14 的 61 组双臂目标及缺测接口对照；仍记录源关节不可行和实际跟随误差。

## [2026-11-09] ee17 上身倾角约束与底盘提前到位

- `scripts/compat/large_range_track.py` 在原全身 IK 中加入可选的 R1 上身合成俯仰硬约束和抓放站位预定位。
- `scripts/compat/cb_large_range_sim.py` 接入关节裕度与抓放提前量，记录倾角指令及物理执行倾角。约束模式跳过会重新改变关节轨迹的后处理。
- `test/ee17/ee17_posture.py` 提供同输入 A/B 与约束自检。执行指南记录命令、动图路径与放置验收输入。
- dgx56 通过语法、边界自检及抓取附近 32 帧 IK。上身指令最大 25.0°，末端位置误差均值 2.19 mm，越限 0 帧。整段物理仿真与动图留给执行 agent。

## [2026-10-31] 关键修复: _place_collider 覆盖回归 + 释放冻结窗 + 姿态感知落高

- **_place_collider 覆盖回归**: chairbottle 修复时把初始化放在主循环前, 覆盖了
  物体块里已填好的接物桌恢复列表 → 接物桌全程无碰撞, 物体穿桌落地 (末态
  z 0.013 vs 台面 1.213; 实测下落全程碰撞组 [0,0,0,0])。初始化移到物体块前。
- **释放冻结窗**: 释放后手指张开 (~3 帧) 期间臂/底盘冻结在释放位姿 —— 手指未
  张净就收缩会扫飞刚落桌的物体 (实测落台后 77mm 滑移+弹飞, 接触混沌)。
- **姿态感知期望落高**: 按落地姿态的盒竖直半跨度 (开合轴倾斜→棱边立着, 平躺
  假设误判 +25mm; EF3R 链 1.216=1.216 精准)。
- 回归: AGILE 物理 5/6 (唯一近线 hold_creep 11.6 vs 10), EF3R 物理 5/6
  (259mm 抬升/精准落桌), chairbottle 锥形瓶逃逸=抓取位姿限制 (文档化)。

## [2026-10-31] B 阶段泛化: 同一自动推导逻辑跨链验证 (EF3R 直连 / chairbottle)

- EF3R 直连链 (run_ef3r_phys.py): 不同物体 (73×77×24 vs 50×47×25) + 不同手部轨迹源
  —— w_eff 自动实测 26.9mm (对 24mm 薄轴, |差|>2mm 告警正确触发), 交接预紧 ✓,
  抬升 ✓259mm, 落台后滑移 0mm, 末态 z 与**姿态感知期望落高**精确一致
  (释放时开合轴倾斜 → 物体以棱边立着落桌, 期望落高改为按落地姿态的竖直半跨度)。
- chairbottle 链: 重力模块自动检测出**第三种世界朝向** (竖直 ≈ +x, 91.5°,
  壳层验证 PICK 0.68°); 状态标签由上游工具补生成; 抓取时序/接物桌/背景对齐
  全部自动。锥形瓶身在 squeeze 下被锥面挤出 (深浅咬合均逃逸) —— 抓取位姿需
  选在圆柱段, 属抓取科学已知限制 (文档化, 非管线缺陷); A2 自检自动命中。
- 修复: physics 分支 _place_collider 未初始化 (chairbottle 物体无 surface_pick_V
  时 UnboundLocalError); 咬合量环境变量覆盖 (CB_SQUEEZE_NOMINAL/PULSE, 默认 3/6mm,
  非按任务常数)。
- 结论: 抓取逻辑跨链泛化成立; AGILE 链 (物理优化手, 95° 腕转) 握持滑移 ~11mm,
  EF3R 直连链 (原始手, 144° 腕转) ~48mm —— 滑移与腕转幅度正相关, 部署用 AGILE 链。

## [2026-10-31] 背景尺度对齐: 场景云/台面网格沿重力平移至手度量交互面

- 实测 EF3R 手部自标定 vs VGGT 场景度量竖直偏差 251mm (场景桌面 z 1.464 vs
  手度量交互面 1.213) —— 不对齐则背景桌子悬浮在交互平面上方 (背景不像)。
- cb 场景云与 Delaunay 台面网格沿 sim z 平移 _dh_scene (接物桌=手度量, 不动);
  抓取/落桌物理不变 (视觉-only 对齐)。
- 交付包 output/456483158_agile/README.md: 三判据量化证据 (移动交互 1.04m 行程
  + 218mm 物理抓取 / 重力 65.9° 修正+竖直落桌 / 尺度 s=0.902+骨长 2.5%+背景对齐)。

## [2026-10-31] 物理抓取闭环 (A1-A6): 朝向/标定/交接时序 + w_eff 实测自适应 + 指面摩擦 + no_collision 修复

**类型**: 修复 / 新增验收
**影响范围**: 物理抓取 (object_physics)、可视化纯视觉化、验收指标

### 修复 (几何根因 + 实测)

- 物体朝向: 旧 R_al 三列全取自 axes_sim 自身退化成 diag(±1) 且 verts_al 双重旋转
  → 局部坐标直接用 PCA 坐标, actor 姿态 = 抓取基 [接近轴,第三轴,开合轴];
  物体沿开合轴跨度 65.6→25.2mm, 碰撞盒尺寸从实际网格自算 (pca_ext 元数据错位)。
- 内距标定单一真源: GRIP_INNER_A/K = -0.0031/2.0 (URDF 推导), 减项 0.030 (实测),
  旧 0.017+2.22q 是另一版夹爪, 会把 25mm 物体判成 q=3.5mm。
- 交接时序: 内距 ≤ 薄轴+1mm 且预紧建立 (w_eff 实测目标已激活) 才切 dynamic;
  物体出生在两指内表面中点 (非 pad 原点, 实测差 13mm)。
- 物理抓取开合由物体几何自动推导 (grasp_width_for_object), 无按任务常数。

### 新增 (A1-A5)

- A1 w_eff 实测自适应: kinematic 段实测内距 plateau 最小值 = 两指真实能夹到的
  宽度 (含 1.2° 残余失配), 目标 = w_eff - 3mm (咬合 3mm); |w_eff-薄轴|>2mm 告警。
- A2 交接后阻性自检: 前 5 帧打印 (内距/物体-指中点/开合轴跨度); 内距低于 w_eff
  且物体偏离 >20mm 判"脱手"显式打印 (不再静默滑移)。
- A3 指面摩擦: shape 级 1.5/1.5 显式设置 + 打印 (物体 1.0, 组合 ~1.25)。
- A4 no_collision 静默失效修复: create_box 包装类无 get_components → 旧版空转
  (实测落地接触含 tgt_path_*)。带回读断言 + scene.get_all_actors() 兜底 + 失败抛异常。
- A5 统一验收 (替换 FPose 参考): 抬升≥183mm ✓218 / HOLD 段内漂移增量 ✓ (max 17.7
  为交接瞬态+楔入静置偏移, 非滑移) / 落台 z=1.225 (期望 1.226) ✓ / 落台后滑移 0mm ✓ /
  HOLD 接触 ✓ / 无脱手 ✓ —— 5/6, 物体真实动力学抓取-搬运-落桌闭环。

### 实测 (run_agile_phys, object_physics=True)

- 抓起 ✓ 218mm | HOLD 相对滑移段内增量 ~2mm (静置偏移 15.8→17.7) | 落台后滑移 0mm
  | 末态 z 1.225 = 台面+半厚 | 臂跟随 phys 7.3mm (IK 5.4)。
- 回归: agile456 follow (7.1mm/✓203mm)、ef3r456 (8.2mm)、test_ik_agent PASS。

## [2026-10-29] EF3R→AGILE 物理链（456483158 三段式）+ follow 后端物体交互修复 + 重力/尺度/坐标系对齐

**类型**: 新增链路 / 修复
**影响范围**: AGILE 对接层、follow 后端物体交互、重力对齐、配置透传、文档

### 重力/尺度/坐标系对齐 (gravity_align.py, 追加)

- 根因量化: EF3R meta 声称 y-up, 实测 456483158 竖直方向 ≈ +z (与 +y 夹角
  65.9°; 支撑壳层验证 1.85°/2.30°, 场景云高度尖峰, 物体薄轴三重证据)。旧链路
  整个仿真世界带 ~66° 倾斜; 跨链自由 Umeyama 出现非物理 18° 旋转 (重力偏 21.8°)。
- 新增 scripts/compat/gravity_align.py: 双探针 (MoGe 桌面 RANSAC + 场景云高度直方图
  峰度) 择优, 支撑壳层验证器, 缓存 g_ef/R_g/M_sim; M_sim 成为全链唯一轴变换
  (ef3r_to_targets / agile_to_targets / cb), 无数据回退旧 M。
- agile_to_targets 改重力约束相似对齐 (重力对齐旋转 + 1-DOF 偏航 + s/t),
  偏航实测 -2.5°, 残差 56.7mm (自由版 55.9mm)。
- cb: 重力对齐水平接物桌 (手度量系高度, RELEASE 时启用碰撞, Delaunay 台面转
  纯视觉), HOLD 滑移标签修复 (>=4→3..5), 新增落地滑移/末态 z 指标。
- 实测: agile456 物理 7.1mm / 抓取✓ 203mm / 落地滑移 12mm 末态 z=台面+半厚;
  ef3r456 物理 8.2mm 持平。详见 docs/12 §7。

### 新增内容

- **AGILE 物理链**: `scripts/legacy_examples/agile/agile_to_targets.py`（AGILE MANO 相机系 → Umeyama 锚定
  EF3R 度量 → sim z-up → svd_gripper_pose 重定向; 20 锚点 SLERP 上采样 300 帧,
  支持 --out-num 900 rt3）、`scripts/legacy_examples/agile/agile_object.py`（SAM3D mesh + FoundationPose
  轨迹 → object_instance 契约, 台面复用 EF3R 场景拟合）、
  `configs/agile456_large_range.json`。链路/踩坑/实测见 `docs/12_EF3R到AGILE物理链.md`。
- AGILE 侧一键驱动 `mano_ws/AGILE/tools/run_456483158.sh`（WiLoR→filter→
  process_hand→SAM3D→FoundationPose→物理优化→打包, 阶段断点续跑）——ACE 的 3D
  头在本视频失效（自身2D vs 3D投影 mean 274px, 竖屏窄FOV超相机先验），改走 HO3D
  同款 WiLoR 路径; 另修 wilor ragged npz 稠密化、pipefail 等, 详见 docs/12 §4。

### 修复内容 (scripts/compat/cb_large_range_sim.py, 对 EF3R 抓取链同样生效)

- 物理时序抓取: 物体 glued IK pad → 改为物理 pad 追上(<40mm)才算抓住并跟随物理
  pad, RELEASED 切 dynamic 落台; 旧版 kinematic 物体推着滞后手指走 (phys 6.3→67mm)。
- 碰撞组时序: 物体碰撞盒出生即清零、RELEASED 恢复; PLACE 台面碰撞延迟到 RELEASED
  (台面拟合自 AGILE FPose 漂移放置参考, z 1.32~1.62m 悬在搬运走廊, 轨迹 172 帧穿台)。
  带物体 phys 59.4→6.3mm, 与无物体完全一致。
- PICK 台面碰撞只在 object_physics 模式启用 (follow 模式指爪被台面顶住, phys 122mm)。
- 夹爪执行钳位 (follow+物体): data 信号可闭到比物体薄轴更窄 (2.3 vs 27.6mm)。
- labels UnboundLocalError (grip_mode=data + 物体 + grip_states 组合崩溃)。

### 修改内容

- scripts/compat/pipeline.py: run_large_range 补齐 object_npz/scene_cloud/grip_grasp/
  object_physics/phys_steps 的配置透传。

### 验证结果

- agile456: IK 5.0mm / 物理 6.3mm (p95 9.8) / 姿态 6.76°, 裕度<5° 帧 0, 抓取 ✓
  抬升 185mm; 无物体隔离实验 phys 6.3mm 一致。GIF/指标/对比图见 docs/12 §6。
- 回归: ef3r456 逐位复现 (物理 8.4 / IK 5.7), seq456 基线不受影响,
  scripts/analysis/test_ik_agent.py PASS。

## [2026-10-22] IK 预算接线、Agent GT 受控实验与缓存纠正

**类型**: 修改 / 修复 / 新增实验
**影响范围**: fixed IK、任务配置、agent 工具循环、缓存身份、实验与文档

### 修改内容

- scripts/compat/robotwin_r1_duck_grasp.py：验收默认 16，正整数验证，三个 IK 调用显式传种子；保留原数值求解。
- scripts/compat/task_config.py、scripts/compat/pipeline.py、configs/duck_to_plate.json：接通 tuning.ik_seeds，CLI 保留整数，删除无效的 ik.n_seeds 示例。
- scripts/compat/agentic_optimize.py：有效种子、完整核心参数、任务/GT 与碰撞选项进入缓存键；历史/最优过滤当前身份；扩展物理管线代码指纹。
- scripts/compat/agent_tools.py：修复邻域截断，保留 base_xy；过滤旧身份；增加厘米误差历史和实际动作结果。
- scripts/compat/agentic_agent.py：默认 fast=4，可覆盖 8/16；补全 GT 目标与 x/y 误差、递归隐藏开关；无效/重复动作有界推进；保留严格实验失败行为。
- scripts/compat/collision_config.py：仅更正“阈值普遍无效”的历史描述，执行 AST 不变。
- 新增 scripts/analysis/ik_benchmark.py、ik_convergence_probe.py、probe_pinocchio.py：完整物理计时、收敛计数与解析 pad 雅可比核对；benchmark 以原生输出锁和结果身份核对避免重复运行。
- 新增 scripts/analysis/quarantine_cache.py：按来源隔离十条合成 knock 记录，保存精确备份和审计。
- 新增 scripts/analysis/agent_gt_ab.py、coordinate_baseline.py、verify_agent_candidate.py：独立空缓存公平对照及 accurate 重放。
- 新增 scripts/analysis/test_ik_agent.py、replay_cache_identity.py：配置/缓存/循环回归与真实实验 trace 重放。
- results/ik_agent_20261022/：新增原始指标、模型响应、日志、代码/资产指纹、碰撞缓存原件、备份、迁移与验收证据。
- results/agentic_optimize_cache.json、agentic_optimize_best.json、agentic_agent_best.json：隔离合成条目，仅迁移实际测量，best 使用真实 accurate 候选，保留旧报告。
- README.md、scripts/README.md、docs/05_示范真值与创新点.md、docs/07_文件结构与职责.md、docs/08_IK与Agent受控实验.md、docs/plans/2026-10-22-ik-agent.md、llm-agent-project-learnings.md：同步用法、计划、实测及历史更正。
- work/：本次运行、临时源码副本、证据归档和报告整理脚本；未替换无关修改，未修改 HaWoR。

### 验证结果

- 完整 268 帧无缓存 IK：16/8/4 seeds 耗时 1928.80/976.86/507.82 秒，GT=0.115198/0.137078/0.148612，均 PASS；未达 600 秒/0.077 假设。
- 关闭阈值的完整 16 seeds 基线：GT=0.115198，threshold_never_reached=True。
- 三组同起点各 5 次真实物理评测完成。VLM 显示/隐藏 GT 最终指标相同（GT=0.338387），找到该候选的评测次序为 2/5；没有最终 GT 优势。
- 坐标下降选中 GT=0.339793；GT 组候选 16 seeds 验收 GT=0.324373，PASS。
- SAPIEN Pinocchio 三姿态 FK/pad 雅可比核对通过；生产尚未切换解析梯度，不能声称已解决速度和精度兼得。
- 冻结 12 源码/9 资产核验通过；交付修复只改变三个缓存函数和碰撞文档，物理执行 AST 保持一致。
- test_ik_agent.py 与 replay_cache_identity.py 通过，三组共 15 次候选/结果一致，8 条完整 prompt 逐字一致；编译和 git diff --check 通过。
- 精确备份、十条合成记录隔离及 12 条历史记录保留检查通过；仅迁移真实数据。

## [2026-10-22] 冻结阶段版本并提交

**类型**: 文档 / 版本归档

- 新增 docs/09_阶段总结与下一步.md；README 增加醒目入口，集中说明实测结果、未成立的假设与下一步。
- 提交范围为本轮 IK/Agent 源码、配置、实验数据、审计及文档；外部模型服务源码仅留指纹。
- 本次收尾不修改算法、不启动仿真；快速核对已验证的 Python 源码指纹、git diff 和补丁格式。


## [2026-11-09] ee17 三段躯干限位与实测接触验收

**类型**：修改 / 修复 / 验证

### 修改内容

- `scripts/compat/large_range_track.py` 对三个躯干俯仰前缀求交，保留抓放提前站位。增加基于近帧同子步双指受力和夹爪内距的重力交接判据，以及环上对准、下降和动态静置验收。
- `scripts/compat/cb_large_range_sim.py` 分离世界对齐与底盘误差旋转。逐物理子步累计双指、预期支撑面和地面冲量，保存动力学状态。环形代理分段构建碰撞，已测支撑后才开爪。点云、物体和环架共享世界对齐，并给对照组冻结相机参考。
- `test/ee17/ee17_posture.py` 要求显式物体契约，增加三段角度、指令余量与环形放置参数和边界自检。执行指南同步输入、指标及重跑命令。

### 验证结果

- `py_compile`、`test/ee17/ee17_posture.py check`、`git diff --check` 与 66/120 帧冒烟测试通过。共同源输入和代码指纹见 `/tmp/ee17-fix-vkg3vuoa/substep_validation_hashes.txt`。
- 1,050 帧归档组的 F260 底盘到抓点距离从 0.799 m 减至 0.432 m。改后三段执行峰值 22.13°、22.79°、26.27°，第三段有 11 帧超过 25°，三段指令均在 22° 内。动态抬升 61.1 mm，F499 落地。
- 600 帧真源标签窗口改后三段执行峰值 22.18°、23.44°、22.48°，均未超过 25°。动态抬升 187.2 mm，交接晚于持物段，失去双指后碰环并落地，放置未通过。真实彩色点云用于渲染，玻璃漏斗和环架碰撞用代理。


## 2026-11-11 456483158 移动抓放与源视频对照

- 新增 `scripts/compat/render_source_and_sim.py`，按源视频逐帧合成左侧原片和右侧 2×2 仿真。检查帧数和播放帧率。
- 在 `examples/456483158-mobile-grasp/` 保存 456483158 物理抓放实验与对照产物。用桌面和椅座分别支撑小盒，记录全程接触、桌椅碰撞和底盘位移。
- 将本次生成的 EE17 定底盘实验归到 `archive/sample-history/ee17-fixture-verification/`。


## 2026-11-11 恢复 456 AGILE 重定向并复核其他原片

- 大范围回放的执行轨迹新增重定向后的末端目标位置与姿态，以及物理执行的实际末端位置。
- 对照视频支持显式选择源帧区间。456 的 AGILE 对照覆盖 F0–F285，chairbottle 和 7.mp4 对照使用各自整段源帧。
- 在 examples 中保存 456 的轨迹跟随与接触测试，以及 chairbottle、chest_kettle 的实跑和 7.mp4 的历史结果对照。
- 大范围渲染新增可选的 cloud_follow_only。正面、侧面和机器人第一视角显示干净仿真，右下跟随视角叠加场景点云。


## 2026-11-11 456 ReplicateAnyScene 与 AGILE 联合数据流

- 在 `examples/456483158-mobile-grasp/scene_agile/` 复用 ReplicateAnyScene 建图，导出带源帧号的相机、静态点云及桌椅支撑几何。
- 用生成场景的内参、深度和支撑面对 AGILE 的手物对做共同初始化，接触时启用原有的遮挡接触与手物相对位姿损失。共同变换、物体纹理和逐帧相对位姿随样本一起导出。
- R1 从同一包读取 SVD 重定向目标、支持碰撞几何和动态物体初始位姿。导出关节命令、实测位姿、接触、独立机器人相机和原片四视图对照。
- 同源视频的 SHA-256 相符。重新跑建图时 32 个帧号、深度、内外参逐项相符。基线物理回放覆盖 F0–F285，2,383 个 4 ms 子步，只有桌面支撑，无移动双指接触或椅面落座。训练样本验收失败。
- 成对初始化后复跑 286 帧。搬运段两个指尖中较远者的距物体表面 p95 为 88.8 mm，零双指受力和椅面落座，三段躯干峰值为 11.21°、14.75°、17.24°。物体最终仍由桌面支撑。双版视频均为 286 帧、30 fps，纹理 SHA-256 与 SAM3D 输出一致。


## 2026-11-11 456 移动操作管线阶段化

**类型**　重构与验收

- `scene_agile/run_pipeline.sh` 增加独立的预检、建图、标定、初始手物包、AGILE、配对、IK、物理、渲染和验收阶段。保留 `all`，输入不匹配时终止。
- `scene_agile/build_paired_scene.py` 单独导出场景标定及地图指纹，配对阶段复用同一标定。
- `scene_agile/replay_paired_scene.py` 将 IK 计划保存到文件。物理执行记录绑定配对包，渲染回放已保存的物理位姿。验收核对配对包和执行记录的指纹。
- `scene_agile/README.md` 记录流程图、资产来源、单步命令和各阶段验收。`examples/README.md` 补充入口。
- 在 `scene_agile/stage-check.6OzjIu/` 用已有地图和 AGILE 导出依次验证预检、标定、配对、IK、物理、渲染和验收。几何记录与历史细化结果一致，错误配对的 IK 计划被拒绝。三个视频均为 286 帧、30 fps，渲染前后物理执行文件哈希相同。样本仍未通过移动抓放验收。


## 2026-11-11 统一 456 手、场景与全位姿 IK 的管线说明

- 更新 `examples/456483158-mobile-grasp/scene_agile/README.md`，说明 EgoFound3R 手和点云的同帧世界系、当前 RAS 仿真世界系、AGILE 成对变换和 R1 指垫 FK 的连接。
- 记录场景选位、关键帧可达性、多解连续性、约束优先级及无解诊断，并区分已实现的全身 IK 和待接的配准、选位功能。
- 核对文档与现有 EgoFound3R 转换、场景配对和 IK 实现。保留 dgx56 分阶段命令。README 本地与服务器 SHA-256 一致。


## 2026-11-11 Luna 分阶段检查 456 场景、配对和 IK

- 复用现有 RAS 地图和 AGILE 导出，在 `scene_agile/luna-smoke.aWXy1D/` 跑通 `scene`、`pair`、`ik`。20 个 AGILE 锚点均存在于地图中，IK 保留原片 F0–F285。配对矩阵重组最大绝对误差为 4.44e-16。
- 搬运段双指同时在 10 mm 内为 3/66 帧，IK 位置和角度 p95 为 105.18 mm 和 45.92°，最大位置误差为 F133 的 131.41 mm。计划躯干三段符合限位。验收记录为 `smoke_report.json`。


## 2026-11-11 456 局部接触细化与固定站位 IK

- Luna 定位历史手物对在 F127 掉出双指 10 mm 范围。F135 AGILE 锚点已有 39.9/53.4 mm 偏差。确认同源桌面抓放参考 `final300_stowed` 的实际双指、离桌和椅面承重记录。
- 新增 `scene_agile/refine_contact_windows.py`，从已对齐 AGILE 输出与纹理网格选相向接触面，保存局部细化后的 R1 指垫目标、开度与落座参考。搬运段传播同一物体局部抓持，接近及撤手平滑过渡。
- `scene_agile/replay_paired_scene.py` 接收显式指垫目标、仅规划源帧窗口与固定站位，并导出逐帧位置误差、旋转误差、关节角和限位余量。README 同步目标流程和可复跑命令。
- 在 `scene_agile/luna-contact.oMk2yQ/` 用同一配对包完成三组抬起站位和一组落座站位的全位姿 IK。四组无关节超限，抬起窗口东南站位 p95 为 27.62 mm / 14.33°。F133 指垫目标几何距网格约 0.25 mm，椅面参考底部误差 0 mm，指垫碰撞盒预留 2 mm。测试覆盖几何与 IK。


## 2026-11-11 补充 456 Python 调用图和整段联调入口

- 更新 `examples/456483158-mobile-grasp/scene_agile/README.md` 的 Python 调用图、数据交接检查和冻结配对包的 F0–F285 联调命令。
- 核对 286 源帧、配对资产和指垫到物体的变换组合。本次为文档与输入核验。


## 2026-11-11 自动修正 456 的 F0 桌面支撑并跑完整段

- `scene_agile/refine_contact_windows.py` 统一桌面和椅面的支撑姿态计算。F0 由网格和桌面几何自动确定摆放方向及 0.5 mm 初始间隙，保留修正前后数值和同源配对。
- `scene_agile/run_pipeline.sh` 增加 `contact` 与 `contact-full`，可直接生成冻结包并跑 IK、物理、渲染和验收。`scene_agile/replay_paired_scene.py` 导出逐帧物理接触、实测盒底和末端误差。`scene_agile/README.md` 同步复跑命令及验收。
- Luna 在 `scene_agile/luna-contact-full.NAPNPl/` 完成 F0–F285。F0 参考间隙从 −17.15 mm 到 +0.50 mm，物理首帧有桌面冲量。双指接触、离桌与椅面承重为零。两版视频均为 286 帧、30 fps，配对、执行与报告指纹相符。样本验收返回 1。


## 2026-11-11 复载 456 已通过的移动抓取环境

- 在 `examples/456483158-mobile-grasp/env-replay.v7ZoaC/` 复载 EgoFound3R 场景点云、桌椅碰撞体及带纹理动态小盒，跑完 300 帧移动抓放和原片对照。
- 逐子步记录验证 F83 双指、F108 离桌、37 帧离桌双指移动、F220 椅面承重及 F231 开爪。F238 起椅面独立承重 2.068 秒。两份视频 300 帧、30 fps。


## 2026-11-11 456 移动抓取增加源姿态与接触面验收

- `examples/456483158-mobile-grasp/replay_mobile_grasp.py` 记录指垫实际旋转与相向面接触子步。新增 `grasp_pose_audit.py` 对比原片手部的接近轴和开合轴，检查离桌前相向面、携物连续性、躯干与物理落座。
- 两组同场景实测在 `pose-audit.ZRfBAJ/`。旧姿态物理通过，源姿态误差 p95 120.41°/29.94°。东侧水平姿态误差 38.46°/29.35°，抬起后有一帧失夹，椅面承重晚于开爪。新联合验收两组均拒绝。README 同步复跑与指标说明。


## 2026-11-11 456 物体系抓取与移动样本复测

- `replay_mobile_grasp.py` 增加盒子局部抓取规划、桌椅两端站位搜索与 PhysX 关键帧家具筛查、三段躯干限位、承重与双指同时满足后的释放门控、右腕相机。
- `grasp_pose_audit.py` 输出逐帧实际夹爪姿态、接触面、移动搬运、支撑冲量、开爪和 IK 误差。复跑命令和与旧版底盘规划的关系已记录在 `scene_agile/README.md`。
- Luna 完成 456 F0–F299 的物理和双视频渲染。`object-grasp.WMKGQN` 记录 37 帧离桌双指随底盘移动，但椅面无承重，实际抓姿不达标，联合验收失败。审计也覆盖无椅面接触时的完整持物尾段，记录 25.60 mm 指垫系漂移。`pickplace_7` 与 `pot_carry` 物理复测均未完成动态抓取交接。
- 冻结同一指垫目标，对比固定底盘、旧版宽范围 WBC、站位邻域 WBC。抓取邻域解的姿态误差下降，落座仍存在位置误差与关节贴限位。逐帧诊断位于 `wbc-yaw-verified.cwy2kvee/`。


## 2026-11-11 456 固定试抓、实测夹持反推落座与全身 IK

- `examples/456483158-mobile-grasp/replay_mobile_grasp.py` 增加固定站位的 PhysX 试抓，用真实双指接触面和滑移筛选候选。通过试抓的实测盒子到指垫变换用于椅边落座姿态和站位，保留原片 300 帧和独立右腕视角。
- `scripts/compat/large_range_track.py` 允许从已验证的前一帧关节状态接入全身 IK，原有入口的默认求解行为保留。`scripts/compat/cb_large_range_sim.py` 为这条移动回放增加可选的 PhysX 平面底盘关节，真实接触求解使用驱动产生的底盘速度。
- `grasp_pose_audit.py` 增加盒子在夹爪内的转动、固定试抓复现误差、实际底盘移动、椅面承重和真实开度的逐帧核对。`scene_agile/README.md` 增加命令与指标。
- Luna 在 dgx56 跑完多轮 456 全段。已通过的固定试抓 `fixed-pick.aJdSxw/probe32` 抬升 142.26 mm、滑移 1.13 mm，相向面为 100%，无家具碰撞。`staged-grasp.33Mfpw` 全段无家具碰撞，65 帧离桌双指随底盘移动，夹内峰值平移 0.058 mm，仍缺椅面承重和开爪。后续复跑按测得的盒底间隙和指尖净空进行小幅下放。

- 最终物理运行 `staged-grasp.TGl7L5` 测到 F260–F262 持物时持续承重、F263 实测开爪、1.236 s 椅面独立承重，整段家具碰撞与源抓姿仍未过联合验收。


## 2026-11-11 456 接回 SVD 重定向与局部手物校正

- `scene_agile/refine_contact_windows.py` 读取已有 MANO 三点 SVD 的位置、姿态与开度，输出并检查自由帧的指垫目标。用 F124 的可靠 AGILE 局部接触观测选面，按原片约 F70 抓取、F78 后起抬，并以桌椅校准锚定同一抓持变换。搬运采用重定向轨迹，跨桌沿按实际投影净空补偿高度。
- `scene_agile/replay_paired_scene.py` 将重定向目标送入全身 IK 和物理，限制底盘参考的变化率，复用 PhysX 平面底盘，并输出 `retarget_frames.csv` 供对比原重定向、修正目标和实际执行。`run_pipeline.sh` 的 `contact-full` 使用新时间窗。
- 同场景旧回放相对 SVD 的 F0–F42 执行误差为 p95 87.79 mm / 19.08°。新分支 `retarget-full.TkgoSv` 为 20.89 mm / 1.03°，F71 双指、F81 双指离桌，27 帧双指随底盘移动。该轮在跨桌沿后脱手，整段物理验收仍失败。当前配对范围 F0–F285。

- 最新 `retarget-full.XmPsVi` 在保留 F0–F42 原 SVD 目标的前提下，用旧位姿清理和持物转腕限速处理 F128 单帧约 104° 的跳变。F71–F216 连续双指，F218 椅面开始承重。仍有 F217 提前失夹、落点偏差 96.86 mm 和 56 帧家具接触。


## 2026-11-11 456 椅边提前到位、承重开爪和 300 帧同源场景

- 新增 `scene_agile/finish_456.py` 和 `run_pipeline.sh finish`，冻结前段、生成单段 SE(2) 底盘路程与朝向、筛椅边站位，并把 EgoFound3R 尾段接入 F286–299。
- `replay_paired_scene.py` 用实测盒底与指尖净空闭环下放，三帧承重且双指接触后开爪。渲染加载 `video_scene_glb.py` 从 456 视频的标定 RAS RGB-D 生成的带纹理 GLB。复用现有 `write_hdf5()` 记录状态、动作、接触和四路相机。
- Luna 验证 `finish-full.qHL9Je` 共 300 帧，F217 仍保持双指，F241–243 承重后 F244 开爪，独立支撑 1.868 秒，落点误差 4.91 mm。尾段 14 帧均执行。前段冻结的 10 帧碰撞及躯干超限仍拒绝联合训练验收，HDF5 为诊断数据。

## [2026-11-11] 456 完整 RAS 接入与冻结重定向的 IK 修复

- `prepare_full_scene.py` 按视频哈希和同帧相机外参把 RAS GLB 注册到冻结目标的世界系，桌椅碰撞从同一 GLB 节点生成。 `replay_paired_scene.py` 在物理和渲染阶段校验场景哈希。
- `repair_scene_ik.py` 用腕部相机壳和双指几何避碰，按实测跟踪超调留躯干倾角余量，沿用底盘和原目标文件。 `run_full_scene.sh` 串联两种入口，`review_full_scene.py` 检查实际解码帧和原 R1 HDF5 并写逐帧验收表。
- 合成夹具已验证相机坐标变换、冻结文件、SAPIEN GLB 和真实桌椅三角碰撞接口。旧支撑体独立跑通 F0–F299，零机器人家具碰撞，F246–F248 承重、F249 实测开爪并独立支撑 1.700 秒。保留两路视频和诊断 HDF5，不标记为完整场景训练数据。

- 真正的 456 原片 RAS Stage 3 产出 `final_scene.glb`。用同源标定深度对齐桌椅支撑面，渲染和桌椅三角碰撞共用节点变换。第一轮真实场景暴露 F90 后失夹及 F120–127 擦桌；同场景标定持物变换后约束真实桌沿净空、手臂平滑回接原 IK，冻结目标逐字节一致。
- 新启动的 Luna 跑通 `full-scene-final.Qx54gh` 300 帧。零家具碰撞，三段躯干均在限位内，F245 承重后开爪，椅面独立支撑 1.800 s。原 R1 导出携带 RAS GLB 哈希；SimFoundry Application 缺少运行环境，未通过。

## [2026-11-11] ReplicateAnyScene + R1 移动抓放交接和 7 号回归

- 更新 docs/15_RAS_R1移动抓放.md、文档索引和 examples/README.md，加入 456 复跑命令、大范围样本筛选、原片场景到 R1 验收交接。
- examples/pickplace7-mobile-grasp 的 prepare_pickplace7.py 和 run_sample.sh 接入 7.mp4 的 RAS 场景、RGB-D 红布支撑、校准蓝盘和右手 R1，复用现有物理与视频入口。
- replay_paired_scene.py 接收样本放置支撑和撤离量，review_full_scene.py 按配对包的真实帧数和帧率验收。456 的 300 帧已有产物复验通过。
- Luna 复验 final-7.LZ8Nhu，113 帧双视角视频和 HDF5 对应同一 RAS 资产。F93–95 承重后 F96 开爪，原片内零家具碰撞，末 15 帧漂移 2.63 mm。额外续跑的末 15 帧漂移 11.28 mm。

## [2026-11-11] RAS + R1 移动抓放鲁棒性验收

- 在 docs/15_RAS_R1移动抓放.md 固化 456、7 原片回归与 chairbottle 大范围搬运、无承重不开爪、落座后续跑三个用例，记录命令、逐帧证据和通过条件。
- 明确 7 原片内通过与历史续跑漂移超限是两项结果。本次仅更新验收文档。
## [2026-11-12] Chairbottle T3 anchor audit

**类型**: 验证与研究记录

**影响范围**: `examples/chairbottle/t3-anchor-audit-luna-high/`

### 修改内容
- 新增逐帧接触面探针、JSON 结果与 README，记录 F12 桌面及 F580/F588/F591 白椅面的重建点云锚点、W2C/深度一致性和来源限制。
- 未更改生产代码、场景 GLB、重建数据或运行 R1/IK。

### 验证结果
- 使用 `embodiedgen` Python 重跑探针，并逐字段比较输出 JSON；6 个采样帧通过，最大 W2C 到预测深度误差为 `8.70e-7 m`。
- 独立尺度、来源关联的传感器深度及一致重力仍缺失；T3 保持 BLOCKED。

## [2026-11-12] Chairbottle GLB coordinate audit correction

- Corrected the chairbottle anchor audit by undoing only the exported GLB up-axis conversion before comparing with aligned RAS point-map patches. All six observed patch centers are inside their furniture XY bounds. Old-scene support height offsets are -87.2 mm at F12 and +14.1 to +20.7 mm on the white-chair seat.
- Reran the geometric audit against the saved GLB node transforms and point-map patches. The earlier meter-scale horizontal offsets are withdrawn.

## [2026-11-12] Chairbottle Stage 5 原片支撑状态

- 复用 Stage 3，新增 F12 桌面、F198 木椅座、F588 白椅座的实例级局部支撑摆放与同相机原片对照。使用一套共享家具网格，保留原版最高点贴合对照。
- 三个状态均有 160/160 个局部三角面交点，木椅间隙 p95 仍为 25.74 mm，未通过该候选的局部检查。保留独立留出帧和投影审核。
- 通过项目内持久输入独立复跑，三个 GLB 与最终报告逐字节一致。正式 RAS 入口与 R1 物理未变更。

## [2026-11-12] Chairbottle Stage 5 F0 初始瓶子与地板

- 新增 F0 同帧桌面接触和同源彩色地板网格。Stage 5 初始 GLB 以 F0 导出，四个快照共用同一套地板与家具。
- F0 通过 160/160 局部桌面采样，瓶底间隙 p95 5.46 mm。导出地板 10,548 个三角面，已核对首帧同相机渲染和所有快照网格一致。

## [2026-11-12] Chairbottle Stage 5 连续地板和水平支撑桌

- 扩展成一整块 z=0 彩色地板，覆盖观测地面、家具和原片相机路径。按 F0 桌面校平家具并保持落地，导出独立支撑层级 JSON。
- 实跑生成四个共享静态场景的 GLB，F0 瓶底采样间隙 p95 为 5.82 mm。R1 准备预检在相机配准处失败，未进入 IK 或物理回放。

## [2026-11-12] Chairbottle v4 对齐审计与固定底盘抓放

**类型**: 验证与诊断

**影响范围**: `examples/chairbottle/stage5-contact-luna-high-20261112/`

### 修改内容
- 在 `shared-static-v4/` 保留家具几何和首帧投影报告，更新样本 README。没有重跑 Stage 1 或修改正式场景和 R1 管线。
- 在 `r1-same-table-smoke/` 保留落体对照、原尺寸 v4 桌面及瓶子的固定站位 IK 与两次物理回放。

### 验证结果
- 桌面在 F0 支撑区校平，木椅和白椅仍有座面倾角和落地间隙。单桌碰撞落体试验以 250 Hz 步进，桌面独立承重通过，末半秒偏移 15.64 mm。
- 100 帧首跑 F38–75 双指持物离桌，持物期间沿桌面移动约 62 mm。F76 先开爪，最后 15 帧漂移 7.97 mm。
- 125 帧门控复测 F77–79 双指与桌面同时接触并达到承重门槛，F80 实测开爪。末段桌面独立支撑 1.20 s，最后 15 帧漂移 19.67 mm，未通过 3 mm 放稳条件。移动抓取和原片轨迹未纳入这两次固定底盘试验。

## [2026-11-12] Chairbottle 双椅座面校平和四脚落地

- Stage 5 共享场景按 F198、F588 实际局部座面网格校平两椅。定位四个低处连通脚端后，仅修正贴地段。更新 `build_shared_static_stage5.py`、`COMMANDS.txt` 和样本 README，输出 `shared-static-v5-gravity`。
- 重读 GLB 检查每把椅子的四处脚端最低点均为 z=0。木椅、白椅放置区座面残差倾角 1.79°、0.06°。常规入口重跑的四个 GLB 与两份主要报告逐字节一致。
- `chair-gravity-physics/run-v5-corrected` 使用原网格，分别从椅面瓶位上方 10 mm 自由落体，250 Hz 各模拟 2 s。两次测得重力约 −9.81 m/s²，0.048 s 首次测到对应椅面冲量。木椅上的瓶子侧倒约 80.1°，白椅上最后半秒仍漂移 8.14 mm。两次均由目标椅面承重，直立放稳未通过。

## [2026-11-12] Chairbottle EgoFound3R 右手接触帧审计

- 新增样本级右手接触审计和逐帧 CSV。核对 99 个瓶子掩码样本的原片帧号，使用 20 个内参与帧号一致的 EgoFound3R 深度锚点检查指尖到可见瓶面的三维距离。
- F192、F204 仍为离手，木椅重新靠近和闭合的候选区间移到 F222–F228。白椅松手候选为 F570–F576，F588 明显分离。保留原片叠加图和复跑命令。当前记录用于规划候选，尚未验证完整物体网格的逐帧碰撞。

## [2026-11-12] Chairbottle 瓶底碰撞与椅面落点对照

- 5 mm 实测瓶底截面导出为独立碰撞网格。相同物理材料的平面上，旧瓶底最终倾角 6.74°，修正后为 0°，末半秒漂移为 0 mm。
- 白椅原落点与 X 方向偏移 3 mm 均直立通过。原落点最终倾角 0.21°，末半秒漂移 0 mm。木椅原落点最终倾角 6.46°，末半秒漂移 6.18 mm。多个近邻落点发生侧倒，扩大几何搜索后最低整块瓶底高度差仍为 6.76 mm。
- 保留 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-gravity-placement/ring5-tests/summary.json`。木椅仍未通过，未启动 R1 移动抓放。

## [2026-11-12] R1 回放读取独立物体碰撞网格

- `examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py` 支持从回放包读取可选 `case_collision.obj`。碰撞体、瓶底间隙计算和回放包哈希都使用这份资产。渲染读取 `case_metric.obj`。
- 用现有 R1 回放包校验旧版哈希保持一致，加入独立碰撞网格后修改资产会改变回放包哈希。

## [2026-11-12] 源落点驱动的局部支撑碰撞修正

- 新增 `examples/chairbottle/stage5-contact-luna-high-20261112/seat-collision-repair/repair_support_collision.py`，从静态网格和动态物体的足迹检测局部支撑并导出碰撞资产，按覆盖率和顶点位移验收。木椅碰撞拓扑保留，渲染仍使用 v5 场景。
- 木椅原 XY 和 ±2 mm 扰动均通过 10 mm 落体验证，最后半秒 125 步均由木椅独立承重。白椅无需修正且落体通过，椅外锚点被拒绝。复跑导出与物理验收的碰撞网格逐字节一致。独立报告见 `seat-collision-repair/projection-v5/independent_validation.json`。

## [2026-11-12] Chairbottle R1 低位接触可达性

- 木椅与白椅通过落体后，按 EgoFound3R 复核区间选择 F225 和 F573 接触目标，运行 16 组 R1 站位与腕姿检查。现有躯干限位内均无可达解。
- 从实际 URDF 推得夹持垫中心的竖直下界为 416.65 mm，木椅和白椅目标低于该下界 61.39 mm 和 68.30 mm。只做了运动学验证，未产生移动抓放或两路视频。低位屈身的候选姿态还缺底盘支撑和避碰验证。

## [2026-11-12] R1 低位接触预检与首帧 IK 初值

- 新增 `scripts/analysis/r1_contact_preflight.py`。读取 R1 URDF、夹持垫偏移、底盘高度和躯干限位，输出接触高度的保守下界。默认限位复现 416.65 mm，低位候选限位输出需进一步 IK 验证。预检记录见 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/contact_preflight.json`。
- `solve_wbc_track` 新增 `initial_seed`，首帧使用完整可行域并遵循调用者设定的随机初值数。原 `initial_state` 仍表示实际上一帧，首帧保留步长约束。用同一单帧约束问题分别验证两种语义。
- R1 成对回放从运行包读取可选躯干限位和跟踪余量，旧包继续使用默认限位。

## [2026-11-12] Chairbottle 屈身支撑与路线跟踪

- 对四个低位候选执行自由底盘落稳与实际场景碰撞筛查。木椅、白椅各选一组，再用成对回放的 2400/150 驱动复测。两组在末段 125 个物理步均为三轮支撑，测得底盘倾角为 0°，未测到非预期碰撞。80 g 负载重心静态支撑余量分别为 122、128 mm。瓶子碰撞另用同一物体网格做快照；自由底盘落稳未挂动态负载。
- 成对回放支持可选的世界坐标底盘参考路线，按帧校验步长并在路线包络内联合求解底盘、躯干和右臂。路线模式把相邻帧底盘和关节的变化纳入优化残差，输出最大单帧位移、转角和关节变化，并记录物理回放中的非预期机器人接触。旧包不使用路线模式。
- 更新 Chairbottle 的 MOBILE_RUNNER.md，记录预检、物理支撑和回放的各自适用范围。用合成 IK 问题验证连续性项会改变求解结果，用接触分类样例验证预期的轮地与指瓶接触不会被记为碰撞。

## [2026-11-12] 成对回放承重开爪与独立视角复测

- 修正等待分支：原片开爪请求已到且未授权释放时，继续发出最后一帧闭合目标，不读取开爪帧的夹爪命令。新增实测双指分离帧诊断。Chairbottle 的首轮结果证明旧分支会误开，F576 双指位置约从 25.8 mm 变到 38.3 mm，虽然 verdict 没记录授权。
- 路线模式将未参与操作的左手夹爪置于现有打开位置，消除左右指头的初始自碰；取相同计划复测，非预期机器人接触由 376 帧降为 0。F573–575 连续测到椅面承重后 F576 才开爪，但瓶子还未放稳。保留首轮与控制复测，训练标签均为 false。用 7 号原无支撑回归包复跑，F93 后无实测开爪，轨迹 SHA256 与此前一致。
- 移动回放脚本用 Git 工作树根定位原片对照合成器，修复原来路径多一层 examples 的问题。首轮对照和独立右腕视频分别完整解码 376 帧，均为 30 fps。

## [2026-11-12] Chairbottle 木椅到白椅落座复测

- 从稳定双指搬运段 F450–500 估计实测手瓶相对位姿，保留 F216–429 的原腕目标和整条底盘参考。F430–480 平滑接入实测关系，F575 到 F576 保持同一腕姿并沿世界竖直方向撤离。旧开爪接缝会使底盘单帧转约 5°，修正后该帧的底盘转角接近 0°。
- 实际 F226 双指接触，F227 抬离木椅，F227–568 逐帧均有双指接触。底盘行程 3.125 m，F569 接触白椅，F573–575 连续实测椅面承重后 F576 开爪。此后 133 个物理步均由椅面独立支撑，末 15 帧漂移 0.0243 mm，最终倾角 0.50°、落点误差 2.245 mm。证据在 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/mobile-plan-paircorr3/replay`。
- 运行仍不标为训练合格。实际末端位置误差 P95 35.53 mm，躯干峰值 35.10/45.90/19.62° 超过指定上限 35/45/18°。额外跟踪余量的控制试验减轻了第二、三段超限，但末端未够到座面，始终保持闭爪，未采用。搬运用平面底盘，不能据此声明加减速时的自由底盘防倾能力。

## [2026-11-12] R1 落座与撤离站位同步

- 成对回放使用同一个底盘站位求解并执行落座和开爪抬腕，撤离时同步过渡底盘和手臂。逐帧输出记录实际发出的底盘指令，包含等待承重期间保持的站位。
- 冻结 Chairbottle 的物体、腕部、夹爪与时序输入，对照四组底盘站位。A 的搬运相对滑转从 20.95° 降到 1.37°，但按旧滑转补偿落座时瓶身倾斜。单独用 A 实测手瓶关系重新求落座腕姿并启用站位同步后，F579 开爪，椅面独立支撑 0.400 s，末 15 帧漂移 0.923 mm，XY 落点误差 1.714 mm。35°/45°/18° 物理上限未变，第二、三段实测仍超限。未替换已放稳的 paircorr3 基线。
- 使用冻结的 456 和 7 号计划验证共享改动，原有抓放验收均通过。7 号无支撑回归未实际开爪，轨迹 SHA256 与历史一致。高增益对照损坏两条既有回归，未采用。
- 站位、控制和逐帧 FK 审计在 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/station-ab-20261112` 和 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/drive-ab-20261112`。回放输入和已渲染的前后轨迹保存在独立目录。

## [2026-11-12] R1 关节跟随与躯干子步验证

- 在 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next` 保存原生驱动的执行时间、速度前馈和绝对躯干倾角制动试验。现用共享回放及 Chairbottle 原抓放轨迹未替换。惯量直接力矩方案有饱和与失稳，未采用。
- Chairbottle 诊断候选用相同的 35°/45°/18° 限位，物理时间 37.6 s，位置误差 P95 13.483 mm，全部物理子步峰值 33.802°/44.015°/17.999896°。F580 承重后开爪，椅面独立支撑 1.2 s，末段漂移 0.902 mm。搬运相对滑移、滑转比原版增加。复核后接触网格门槛未通过（最大残差 11.796 mm，门槛 10 mm），现有 15 源帧落座要求也未通过。修正接触元数据后重跑，除输入包哈希外轨迹数组完全一致。
- 用候选参数验证冻结的 456 与 7。456 新增 4 帧家具接触，7 未建立双指抓持。保留抓取时序后再调整速度的对照仍未通过两条完整回归。未更新控制器默认值。
- `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112` 保存跨样本回归视频、397 帧锅具物理失败及 EgoExplore ep5 276 帧 IK 结果。锅具沿现有抓取轴厚 116.6 mm，实测夹爪最大内距 96.9 mm，未建立动力学抓持。ep5 位置/姿态 IK P95 5.57 mm/0.085°，仅验证运动可达。

## [2026-11-12] 原抓取节奏的局部跟随试验与 EgoExplore ep5 配准诊断

- 在 `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/timing-local-20261112` 保存关节滞后触发的局部子步扩展、倾角制动、腕位补偿和实测轨迹迭代。保留 Chairbottle、456 和 7 号基线及共享默认回放。
- Luna 局部降速版把腕位置 P95 降至约 22.13 mm，但抬起延后到 F233，搬运相对滑移达到 11.84 mm/15.47°。同源时钟的局部修正首轮为 2.26 mm/0.056°，座面独立承重 0.532 s，但第二、三段子步峰值仍为 45.202°/18.718°，未作为新基线。
- EgoExplore ep5 旧点云 `already_sim` 来自旧转换 (x,z,-y) 并平移了地面。按当前腕部轨迹合同修正为 (x,-y,floor_y-z) 后，释放腕点到最近场景点距离由约 1050 mm 变为 5 mm（场景轴诊断，非碰撞注册误差）。旧物体资产抓取校准来自全片 F4，ep5 当前窗口闭爪在约 F363；实际抓取附近的重提取未生成可验收的烧瓶网格。
- `examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112` 保存 276 帧完整物理诊断和腕载相机重放。相机中心拟合留出 P95 53.2 mm。加入转换后的现有物体与支撑碰撞后腕位置 P95 669.01 mm，无物体物理对照 111.72 mm，均为 9.2 s。198 mm 碰撞跨度超过 96.9 mm 实测夹爪内距，全程无动力学交接、抬升或支撑接触。四视图、腕视角均核对 276 帧 30 fps。

## [2026-11-12] EgoExplorer 移动抓放管线和 ep5 原片核对

- 在 `docs/13_EgoExplorer转换管线.md` 记录 RAS、EgoFound3R、AGILE 和 R1 的输入输出、重力及尺度要求和实际物理验收。保留历史 mocap 路径说明。
- 核对 `file-004.mp4` 的源帧与双手有效性。F363 为开门，F450–456 可见瓶底移出，F584–586 可见双手撤离，烧瓶停在秤右侧的台面。旧 F303–578 诊断窗未覆盖该释放。现场验证用原片帧拼图、EgoFound3R 数组和旧诊断清单。文档通过 `git diff --check`。
- 保存原片关键帧和 RAS 自动掩膜对照。Stage 2 的五个自动烧瓶实例都落在烘箱后方的其他玻璃器皿，原片中被手取出的烧瓶需重新分割。分别导出 40 个关键帧的 VGGT-Omega 地图和原生 Stage 2 导出的对照数据，用地面与相机安装变换做局部配准诊断，未将其标记为抓放通过。
- ep5 用 F509 实际烧瓶的掩膜执行原生 SAM3D，保存纹理网格与单独的碰撞探针。用 F584/F708 放置轮廓拟合共用尺度，补做 F509 同尺度重投影。250 Hz 自由落体在 0°/3° 姿态下稳定，5° 姿态未通过。Chairbottle 原时钟与原版资产保留，子步限角和局部全身 IK 候选未同时满足滑移、落座和位姿门槛。
- F509 的同帧触觉和 MANO 接触表支持由人的左手接触烧瓶。原生 AGILE 单帧优化产出了手物数据，左手到物体的最近距离中位数从 20.38 mm 降到 16.41 mm，但烧瓶轮廓 IoU 从 0.822 降到 0.778，瓶轴变化 10.38°。该结果保留作对照。F460/F467 向遮挡段反推的手物相对位姿差约 38–65 mm、45–55°，首次夹持、实际初始支撑和开门后的净空仍须核实，当前样本未进入完整 R1 回放。

## [2026-11-13] EgoExplorer ep5 烘箱碰撞对照

- 隔离试跑保存在 `examples/egoexplore/ep5/replay-oven-agile.high`。用冻结的第二版轨迹和 IK 复现原物理记录，SHA-256 一致。再加载本片 F380/F394 深度重建的开门门板和烘箱内壁碰撞，保留原控制与时序。
- F303–720 共 418 帧。F421 双指接触，F459 离架，F459–593 搬运的相对夹爪最大位移 1.51 mm、最大转角 1.23°。实测 F597–599 连续承重，F600 开爪。之后台面独立支撑 3.404 s，末 15 帧漂移 0 mm，落点 XY 偏差 1.60 mm。装载的门板和内壁未记录机器人或瓶体碰撞。
- 用同一份物理轨迹渲染门板、内壁、架板、黑台面和原瓶纹理，两段交付视频均解码为 418 帧、29.97 fps。净空采样和手部重定向核对随运行证据保留。当前结果为场景碰撞对照，AGILE 接触窗仍待建立可验证的连续参考轨迹并接入回放。

## [2026-11-13] EgoExplorer ep5 接触窗与腕轨迹预检

- Luna high 在 `examples/egoexplore/ep5/replay-oven-agile.stageb-high` 保存 418 帧的双来源手部重定向候选、逐帧源索引与质量审计。原生右腕采样仅 1701/2384 有效，10.500805 s 断档的补值覆盖源 F428–741。首个来源拼接跳变为 F427 的 89.61 mm / 49.80°。F499 和 F686 也未通过连续性预检。旧 IK 报告与新候选无输入关联。
- `release_anchor` 保存 F584 固定落座瓶姿的原生 AGILE 试跑及 F577/F584 精确相机回投。F584 是撤手后单帧，优化达到 60 次迭代预算。F577 左拇指和食指到已落座网格最近顶点分别为 12.64/61.01 mm，缺独立当帧瓶姿和双指接触证据。
- `v2_scaffold_F503_515` 运行冻结 V2 的局部 IK 和 108 步 PhysX 对照。核对包哈希和轨迹哈希，短窗与全段同窗目标数组逐元素一致。实际夹爪位置 P95 分别为 95.49 mm 和 110.05 mm，物体相对夹爪位移分别为 1.83 mm 和 1.56 mm。本轮未将短窗当作 AGILE 或整段交付。
- `v2_scaffold_F394_515` 从 F394 连续重算并回放 122 帧。与冻结全段使用相同目标，实际位置误差 P95 为 60.14 / 64.91 mm，最大误差均在 F509（107.71 / 110.87 mm）。F459–515 夹爪系内滑移为 2.28 / 1.51 mm。这轮覆盖取物及搬运前段，未覆盖放置。
- `docs/13_EgoExplorer转换管线.md` 补充原生腕轨迹质量、单爪交接和接触窗连续性检查。复核 ep5 V2、烘箱碰撞对照、7 号冻结轨迹的 SHA-256。

## [2026-11-13] EgoExplorer ep5 补帧标记接入和交接复核

- 隔离输出在 `examples/egoexplore/ep5/replay-oven-agile.fill-high`。新增 `export_hand_provenance.py`，修改本轮的 `build_dense_pad_reference.py` 读入源帧、补帧模式、已接受锚点和拒绝原因。F303–720 的 259 个相机手部输入中含 82 个锚点、148 个时序估计、29 个补帧。
- Luna high 的 `audit_f427_registration.py` 以已接受且未补帧的同侧右手锚点进行留出验证。修正刚体拟合的矩阵约定后，F427 位置差 88.94→32.39 mm、姿态差 49.09→43.75°，留出姿态 P95 84.77→94.23°。该校准未通过全位姿预检。
- F499–520 左侧相机手 22 帧全为补帧，左侧触觉持续。新增 `segment_F578.py`、`fit_F578_pose.py` 导出确切源帧的同尺度烧瓶轮廓证据。F499/F508/F518 投影 IoU 0.863/0.901/0.642。F578 固定尺度拟合 IoU 0.474→0.737，仍待确认接触几何。
- F509 左腕原生 mocap 的手套关节回投与原片不一致。拇指和食指到烧瓶网格最近顶点分别约 60.81 mm 和 133.28 mm，左手触觉为 8 区。保留 `f509_left_mocap_corroboration.py`、原片叠图和数值对照。
- 新增 `build_object_frame_carry.py` 和 `check_contact_package.py`。合成输入验证恒定瓶系夹持与开口、拒绝未经复核的瓶姿，以及窗外位姿和开口严格相同。真实预检仍未建立可用的连续目标，未进入新的 AGILE 抓放回放或渲染。
- `docs/13_EgoExplorer转换管线.md` 和试验目录 `README.md` 同步数据合同及复现命令。复核 V2、烘箱对照、7 号的已冻结包和物理轨迹。

## [2026-11-13] EgoExplorer ep5 代码阅读、手指轴和原抓取窗复核

- 新增 `docs/17_EgoExplorer_ep5代码阅读与验收.md`，把原片、场景、手部数据、重定向、AGILE 两窗、R1 物理和渲染的入口与验收字段放到一个阅读顺序，`docs/13_EgoExplorer转换管线.md` 增加入口链接。
- `examples/egoexplore/ep5/replay-oven-agile.axis-high/audit_f427_axis_semantics.py` 比较同侧腕相对指尖与夹爪轴。保留原指序的训练最优映射在留出帧的指垫误差 P95 仍为 57.73 mm／85.74°，未通过全位姿预检。
- `audit_v2_neck_geometry.py` 复核冻结瓶颈截面，宽 26.85 mm，两侧法线沿外向开合轴投影为 0.938／0.940。F499–520 冻结烘箱物理对照双指接触 22/22 帧，瓶体相对夹爪移动 1.57 mm、旋转 1.26°。
- `audit_frozen_grasp_projection.py` 将冻结瓶姿和同帧右手回投到原片，F447–450 发现明显的瓶姿偏差。归档 F405–472 原片与触觉表，并用 `audit_extraction_source_fit.py` 复核 F460／467 同帧烧瓶姿态及指尖几何，尚未确定源片起始支撑和真实相向接触。
- 新试验停在 AGILE 与新全段回放之前。复核冻结 V2、烘箱碰撞对照和 7 号哈希，运行 Python 语法检查与 `git diff --check`，验证阅读指南文件链接。

## [2026-11-13] 文档入口与 EgoExplorer ep5 历史整理

- `docs/EgoExplorer_ep5.md` 成为 ep5 阅读入口，旧 17 号文档保留跳转。更新根 README、`docs/00_管线总览.md` 和示例索引，修复根 README 的历史归档链接。
- `docs/13_EgoExplorer转换管线.md` 保留场景与接触背景，2026-11-07 mocap 命令、结果和限制移入 `docs/archive/EgoExplorer_mocap_2026-11-07.md`。
- 新增 `examples/egoexplore/ep5/README.md`，索引 8 个实际目录及其源帧、产物、验收角色。物理对照、配准和 AGILE 预检均保留原位置，冻结 V2 的运行说明补充对照身份和索引链接。
- 核对文档链接、冻结包和物理轨迹 SHA-256，并检查 `git diff --check`。

## [2026-11-13] EgoExplorer ep5 起始支撑与多事件轨迹验收

- 在 `replay-oven-agile.support-high/` 用 `segment_source_flask.py` 和 `fit_visible_flask.py` 保存同帧 SAM3 掩膜和 F447/F450/F455 可见瓶体的固定尺度拟合。另保存 F394–440 遮挡证据、平面占据与空架深度对照。原始支撑和相向夹持仍缺证据，本轮未进入 AGILE 或全段回放。
- 新增 `scripts/analysis/audit_pickplace_trace.py`，基于原轨迹哈希和源帧核对逐事件搬运、实测承重开爪、撤手再接触和静置。复核 456/7 正向通过、两项反例失败。冻结 ep5 揭示 F608–618 再接触，保留原轨迹和旧报告。
- 合成 1,254 帧三事件测试得到通过／失败／通过并返回非零，验证逐事件失败隔离。同步现有 ep5 阅读指南、运行索引和通用移动抓放文档。

## [2026-11-15] R1 continuous multi-contact runtime

- Added the continuous R1 runtime, per-object/support release gate, four-view renderer, separate wrist FPV, and source-left comparison through the existing compositor.
- Added the continuous R1 runtime, per-object/support release gate, four-view renderer, separate wrist FPV, and source-left comparison through the existing compositor.
- Verification: syntax checks and gate self-check pass. Latest 100-frame physics run completed without an authorized release and is not a passing multi-cycle proof; both diagnostic render videos decode to 100 frames. The new video remains unvalidated.

## [2026-11-15] EgoExplorer 未调长片跨工位回归

- 在 `examples/egoexplore/ep16/full_video` 保存 6079 源帧的 EgoFound3R、50 帧 RAS 点图、重力探针、留出配准和原片证据。白盖小瓶跨工位搬运后于 F4290 在台面站立，F4320 再次被拿起。
- 新增 `examples/egoexplore/video_to_r1` 的视频阶段入口、同源相机注册和按源帧／物体 ID 合并 AGILE 窗。窗口内更新位姿和开口，窗外冻结原重定向与已存在的相对变换。
- Python 语法、Shell 语法、双窗口数值一致和重叠拒绝通过。原片在确认重力变换后配准留出 P95 705.7 mm／19.9°，用于配准比较的外部传感器未接入规划。状态和运行证据见该回归目录的 `RESULTS.md`。

## [2026-11-15] file-015 夹爪原片回投、瓶实例和密集相机诊断

- 新增 `examples/egoexplore/video_to_r1/project_r1_gripper.py`。复用原 SVD 重定向，按实际 R1 URDF 滑动轴画 A/B 夹爪轮廓，逐源帧叠加可选的 SAM3 瓶掩膜。验证 `file-015` 预览解码为 352 帧。
- 新增 `trace_sam3_identity.py`、`reconstruct_sam3d_track.py` 和 `audit_sam3d_projection.py`。保留全部 native SAM3 实例 ID 和源帧，板上白盖瓶为两窗共有的 ID0。基于精确同帧 RGB、掩膜和深度生成纹理 GLB，F4284 单帧回投 IoU 0.7935。
- `examples/egoexplore/ep16/paired-followup/dense_map` 产出 49 帧密集 RAS 对照，保留 20 个旧锚点的原行，加入 29 个有效 EF3R 深度源帧。抽查 PnP 覆盖变为 33/33、22/23；两窗共同接触尺度仍不成立。
- `examples/r1_multicontact/replay_multicontact.py` 增加 `--speed`，保存源帧索引、有效播放速率和 250 Hz 物理时间。独立夹具在 0.5x 下以 200 个仿真子步处理原有 100 帧。没有通过释放或重抓测试。渲染器按轨迹记录的有效速率输出独立腕部视频。
- Python 语法检查、门控自检、密集图锚点一致性检查、源码回投与快慢时钟检查通过。逐项复现与待验证的手物接触限制见 `examples/egoexplore/ep16/paired-followup/FOLLOWUP.md`。

## [2026-11-15] file-015 Stage 0 场景、物体与 R1 运动学重放

- 新增 `examples/egoexplore/ep16/stage0-replay/build_stage0_trace.py` 和 `crop_stage0_scene.py`，按同源相机和原始重定向生成底盘与手部目标，独立重放 SAM3/SAM3D 白盖瓶，并保留 RAS 彩色点云。
- 新增 `stage0_render.py`，在原底盘路径上用带限位的六轴手臂及四轴躯干 IK，残差高时比较中立种子。输出左原片右四视图、独立右腕和逐帧 FK／观测日志。
- 两个完整视频均验证为 409 帧、5 fps，源帧 F1980–4428，双视频 P95 指垫位置误差为 4.66 mm（相对原重定向）。同目录 README 记录 Stage 0–3 各阶段和复现命令。现有 Stage 0 结果为运动学，后续阶段仍需判断真实手物接触。

## [2026-11-15] file-015 原片回投与逐窗接触检查

- `examples/egoexplore/ep16/stage0-replay/render_stage0_in_source.py` 按同源相机渲染 SAM3D 瓶和 R1 末端，沿用冻结关节角。新增 `audit_both_hands_source.py`、`probe_source_support.py` 保存同帧双手和支撑面证据。后续 Stage 0 导出会保存原始 SAM3 物体 ID。
- `examples/egoexplore/ep16/stage1-planning/` 保存基于原片观测的接触候选和质量检查。右手撤离时保留另一只手的观测，承重证据不完整的窗口保持待确认。
- `examples/egoexplore/video_to_r1/compile_stage2_contact_windows.py` 和 `merge_agile_contact_windows.py` 支持按源帧和物体 ID 应用已审核的局部目标。窗外及底盘、物体轨迹冻结；部分已审核时单独输出审阅包。保留既有连续源帧合并接口，新增 `stage2_contact_smoke.py`。
- `examples/egoexplore/ep16/stage3-verification/luna_multicontact/` 保存临时回放器、门控和独立 SAPIEN 实验。测试分别记录承重授权、实际开爪、双指脱离和再接触。
- 验证了 409 帧回投、原合并接口和两窗合成测试。保存 456、7 号和两个物理反例的历史轨迹复核。有支撑夹具两次撤离并再接触，无支撑夹具始终无开爪授权。file-015 的接触窗和连续 R1 物理抓放继续等待可靠的公制支撑配准。复现和输出见 `examples/egoexplore/ep16/source-reprojection/RESULTS.md`。

## [2026-11-16] file-015 支撑复查和源相机纹理对照

- 在 `examples/egoexplore/ep16/file015-support-resume.VCJjTS` 以 28 个精确同源 RAS/SAM3 帧审阅瓶底，复核 MoGe 深度和青色架可见边缘。三帧的主平面仍低于单帧 ICP 网格底端。SAM3 的通用架查询定位深色架，蓝架查询未返回掩膜，槽内承重几何保持待确认。
- 新增隔离诊断 `file015_support_footprint.py`、`file015_render_support_ab.py`、`file015_texture_ab_sheet.py`。三视角共享瓶位姿和尺度分别将真实纹理渲染中心误差从 19.1、33.2、9.1 px 降至 5.0、2.7、2.3 px；两版均验证解码三帧。
- `file015_observed_hand_boxes.py` 从 EgoFound3R 实测且未补帧的右手关键点投影导出三帧的全图框，供独立 WiLoR 重试。文件与命令见该运行目录的 `RESULTS.md`。
- 同目录 `file015_tactile_window_audit.py` 核对重抓候选三帧的同源双手触觉。WiLoR 使用 EgoFound3R 观测框后输出三帧右手原生预测。左手有触觉活动，右手无 L4 激活，保留为视觉重抓诊断。
- `examples/egoexplore/ep16/file015-agile-regrasp-diagnostic-20261116-a` 保存 WiLoR 原始未检出和基于 EgoFound3R 观测框的重试，成功导出右手 MANO；原生 AGILE 完成 F4326、F4338 两个精确源帧，两个物体求解耗尽迭代，接触梯度异常，保留数值结果与日志供复查。
- `examples/egoexplore/ep16/file015-support-resume.VCJjTS` 增加 `file015_agile_output_audit.py`、`file015_seed_depth_audit.py` 和 `run_file015_agile_seed_ab.py`。复核原片轮廓和同源深度差，隔离复跑原种子初始化。公制支撑和连续 R1 的验收仍待完成。

## [2026-11-16] file-015 保留种子复跑与同帧支撑复核

- `file015-support-resume.VCJjTS` 用 Luna max 验收保留种子 AGILE 两帧，库内补原生纹理网格回投输入和对照视频。F4326 IoU 由 0.209 升至 0.646，F4338 从 0.550 变为 0.509。两帧接触损失均上升，未编译新 pair。
- 同目录新增试管架三视角、逐帧时序和提起后留出复查。可见角靠近管底，F4341 留出回投未达到一致。没有证据确认槽底或内壁承重，未进入 R1 物理回放。复现和局限见该目录 `RESULTS.md`。

## [2026-11-16] file-015 夹爪重定向与物体系抓取验证

- 隔离运行 `examples/egoexplore/ep16/file015-r1-abc-diagnostic-20261116-luna-max` 验证原重定向、仅 AGILE 瓶姿、原生 MANO 重定向和固定物体系抓姿。F4326、F4338 的直接 MANO 指垫目标相对原参考偏 175、201 mm，在全身 IK 前已偏离瓶体。
- `file015-support-resume.VCJjTS/gripper-geometry-review/file015_object_pinch_probe.py` 从实际 R1 仿真 URDF 的指轴与指垫矩形估计开口和接触范围，检查物体系相向点和摩擦锥，可视化结果及误差保存在同目录。
- `file015_pinch_physics_fixture.py` 用 native 瓶网格凸包和原尺寸指垫做独立 SAPIEN 测试，抬升 6.5 cm、搬运 12 cm 期间检查的 260 个子步保持双指接触，最大相对平移 0.263 mm。渲染和无渲染结果一致。架内承重和整段连续 R1 仍待验证。
- 同一诊断目录补同帧热启动 IK 审计、源相机彩色双指网格回投和两帧 3D 场景及右腕对照，复现命令与实际误差见 `gripper-geometry-review/RESULTS.md`。

## [2026-11-16] file-015 MuJoCo 模型与双指物理验证

- `examples/egoexplore/ep16/file015-support-resume.VCJjTS/mujoco-r1-pipeline` 验证实际 R1 URDF 碰撞模型、平面底盘、15 个命名执行器和同源关节到两引擎 FK 的映射。F4326、F4338 指垫最大位置差 0.000497 mm。
- 在原 RAS + R1 管线文档增加双指物体系抓姿和物理引擎接入约定。隔离工作记录、入口对应、两引擎验证范围与复现命令保存在同目录 `PIPELINE.md`。
- Luna max 在隔离 MuJoCo 台架复跑同一 file-015 瓶网格与指垫。原开口 260/260 子步双侧接触，4.50 mm 滑移，29.75° 最大瓶轴倾斜；凸包开口对照减小倾斜但滑移增加。SAPIEN 复测补充同指标的轴倾斜。两版物理、原开口的 60 帧动画与执行命令可复查。
- 同一管线诊断目录保存 MuJoCo 真实 R1 碰撞的冷启动与热启动检查。F4338 的冷启动存在持物和躯干重叠，原连续关节分支热启动后两帧未出现瓶与躯干相交。连续物理回放仍需架内支撑和逐帧净空。

## [2026-11-16] file-015 SAPIEN 整机外观回投

- `examples/egoexplore/ep16/file015-sapien-visual.po57pK/render_r1_visual_replay.py` 沿用 R1 URDF 并渲染全部 34 条外观连杆，用同源相机叠加双指与 SAM3D 纹理瓶。
- 生成冻结 Stage 0 的 409 帧原相机对照，以及 F4326、F4338 两帧的同一物体系抓姿对照、整机四视图和独立右腕。逐帧指标、复现命令和运动学与物理验收范围记录在同目录 `RESULTS.md`。
- dgx56 上 Python 编译通过，导出视频帧数与长度已校验，在 F4326、F4338 目视确认整机与两根右指爪的外观网格。Stage 0 文档加入对照包入口。

## [2026-11-16] file-015 完整 R1 的 SAPIEN 抬升诊断

- `examples/egoexplore/ep16/file015-sapien-full-r1-physics-20261116-luna-max` 保存同目标两组 IK 的 SAPIEN 接触预检及 F4326 自由瓶动态抬升。50 mm 计划抬升实测指垫 26.3 mm、瓶中心 7.4 mm，瓶相对指垫的最大平移 19.0 mm，台架验收未通过。
- `examples/egoexplore/ep16/file015-sapien-visual.po57pK/render_sapien_lift_trace.py` 用测得的关节和瓶位姿渲染完整 R1 与原纹理瓶。Python 编译通过，109 帧视频解码和末帧视觉检查通过，复现命令和诊断结果写入同目录 `RESULTS.md`。

## [2026-11-16] file-015 夹爪闭合与抬升平滑对照

- `examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max` 在隔离的 SAPIEN 整机台架中比较原指令、仅闭爪、仅抬升和两者使用五次时间曲线。四组使用 4 ms 物理步、相同的闭爪与抬升子步数、驱动参数和输入资产，保存指令到实际关节、瓶姿与接触的逐步记录。
- 编译及五次曲线两端的速度和加速度检查通过。复跑精确复现旧结果。仅平滑抬升时瓶中心升高 14.46 mm、最大相对滑移 14.45 mm，计划抬升 50 mm。加入全程缓闭爪的两组在闭爪阶段均未建立双指受力。
- 复核冻结 Stage 0 及 ep5 子步 I/O。file-015 的 F3504–3510 夹爪姿态跳变已出现在相机局部手部重定向，ep5 的 Hermite 作用于臂和躯干关节指令。

## [2026-11-16] 移动抓放场景与规划模板

- 新增 `docs/18_mobile_manipulation_template.md`，记录点云、外观网格、支撑碰撞、底盘绕行、全身 IK 和逐帧放稳的输入与复现步骤。
- 在独立目录 `examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt` 重跑 456，F245 实测开爪，椅面独立承重 1.836 s，双视频各 300 帧，逐帧审计通过。
- `examples/chairbottle/contact-audit.6heRds` 保存连续底盘扫掠、绕行图和独立 SAPIEN 底盘驱动探针。空载绕行 2.02 m，2982 个物理子步未碰家具。完整持瓶搬运仍待验收。


## [2026-11-16] EP5 场景和手物模块快测

- 新增 `docs/19_mobile_module_smokes.md`，保留一条主管线，增加可独立复现的场景碰撞和固定支撑手物测试。
- 新增 `scripts/analysis/probe_scene_floor.py`，使用 SAPIEN 动态落体和抬高碰撞网格的反例验证重力、支撑面高度和面内承重。ep5 地板与固定台面均通过，结果在 `examples/egoexplore/ep5/module-floor.jfWG8k`。
- 按文档命令重跑 `examples/egoexplore/ep5/module-hoi.VHctWG` 的 Legacy/Hermite 物理对照。同一固定 pair 和 IK 下，两组均通过台架逐帧审计，F600 开爪、独立承重 4.036 s。原片 MANO 参考另行验证。
- `examples/egoexplore/ep5/module-floor.jfWG8k` 验证 SAPIEN 原生 RGB 点云渲染的深度遮挡，导出 F508 场景诊断和同源坐标系桥接误差。`module-hoi-view.NJDfve` 从固定台架 Hermite 的实测轨迹渲染左原片右四视图与独立右腕，尺寸和原片帧率已校验，两条均为 418 帧。
- `examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116` 使用离线 CLIP 恢复 RAS，并保留 Stage2 的 42 实例缓存及自可见帧的复核。重建的 z=0 地板、烘箱架板和台面通过独立落体验证，同源 RGB 背景已按掩膜过滤。Stage3 案例在隔离运行目录继续，原片 MANO 到 R1 的新接触位姿暂无可用留出结果。

## [2026-11-16] ep5 释放接触窗放稳对照

- 在 `examples/egoexplore/ep5/release-rocking-probe.y2mlgfih` 用同一凸包和台面隔离复现开爪后的摇摆。F600 倾斜姿态零速度起步仍峰值横移 23.08 mm，扶正后的零速度对照为 0.42 mm。
- 在 `examples/egoexplore/ep5/hoi-release-upright.gq0rgtuc` 只在释放接触窗按实测瓶系抓姿、目标瓶轴和瓶底净空调整腕目标，用原全身 IK。F592 前物体、腕、夹爪、臂和底盘指令逐项一致。Python 编译、物理逐帧验收和两路 418 帧视频校验通过。F601–603 实测承重后 F604 开爪，开爪倾角 0.39°，峰值横移 0.63 mm，末 15 帧漂移为 0。
- 同一固定台架的开口渐变对照见 `examples/egoexplore/ep5/hoi-release-openramp.b6T2n8`。实际 250 Hz 指令确认渐变已生效，开爪后摇摆未显著改善。

- RAS 隔离源的 Stage2 跨类掩膜与 Stage3 资产去重都加入手/人体与刚体的分组保护。修复补丁和缓存验收资料见 `examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116`。同一输入 109 个候选由 42 个输出实例修正为 45 个，烧瓶与手套分离，bottle/flask 的同物合并保留。使用同源重力变换和支撑资料完成 Stage3 续跑预检，完整资产生成等待显存。

- 同一 HOT3D 短片用本机 MANO 模型实际解码。模型的 transl 与解码腕点 J0 相差约 94 mm，使用 J0 后右手跨表示留出平移 P95 约 5.80 mm。审计留在 `examples/egoexplore/ep5/hoi-hot3d-axis-clip002083`，ep5 的源手接触与 R1 配准分别验证。

## [2026-11-16] ep5 固定放稳版 250 Hz 验收

- 在 `examples/egoexplore/ep5/hoi-release-upright-250hz.mbg1djn_` 扩增冻结控制器的观测区间，Python 编译、物理复跑通过，执行轨迹 SHA-256 与冻结放稳版完全一致。
- `release_250hz_audit.json` 记录 F601 首个承重子步至片尾峰值横移 0.761 mm，以及 F604 双指实测张开至片尾峰值 0.796 mm。开爪后连续支撑约 3.9 s，无指爪再接触。原视频帧采样的峰值 0.630 mm 保留。
- 搬运滑移 0.385 mm 对应 F459–591，F459–600 包含落座调整，扩展窗口最大相对位移为 1.187 mm。以上使用固定台架，合并场景继续单独验证。

- 在 F462、F467 两个原片可确认的右手接触帧，复用 AGILE 原 EF3R→MANO 入口按源帧拟合，marker 残差为 9.72 mm 和 6.57 mm。保留原片、精确 frame map、K、回投和拟合产物。这里的结果是拟合手输入，物体/contact loss 另行验证。
- `examples/egoexplore/ep5/hoi-r1-bottle-contact-readback.4z9jbucj` 用与冻结一致的物理轨迹读取两指真实接触点。F462 瓶系接触点间距 35.34 mm，接触中点与工具参考原点相差 31.33 mm。原片 F462 拇食点距为 98.89 mm，两种几何和测量口径分别记录。
- 将冻结 F604 姿态桥接到新 Stage2 台面碰撞片做零速度试验。直接桥接的残余倾角约 3.01°，瓶体离开局部台面。相同 XY 对齐新重力后峰值横移 0.12 mm、末 250 子步均承重。该测试使用自由瓶体，无整机执行。


## [2026-11-16] ep5 RAS scene merge preflight

**类型**: 修改
**影响范围**: examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/

### 修改内容
- 更新 SCENE_REPORT.md，明确 Stage2 新资产缺少烤箱腔体/门碰撞体，记录旧同源网格桥接候选、release 坐标变换和 GLB 单位/up-axis 接入条件。
- 新增 preflight_old_oven_bridge_20261116/oven_cavity.obj、oven_door.obj 和 bridge_manifest.json；只写独立预检目录，没有覆盖 scene_assets_stage2_final/ 或旧资产。

### 验证结果
- 两个 OBJ 的所有三角面、顶点颜色和索引保持；最大顶点变换误差 2.22e-16 m；旋转正交误差 4.44e-16、行列式约 1、奇异值全 1。
- 输入/输出 Trimesh 引用顶点与三角面数量相同；两者均为 open surfaces。腔体 AABB 与新同源观察点相差不超过 6.30 mm；门网格最低点比新观察门点低 174.34 mm，明确标记为待 R1 碰撞复验。
- 冻结 250 Hz F604 释放桥接到新重力后瓶轴倾斜 3.013 degrees；独立 fixture 对比已验证重力轴重定向，但未运行 R1。

## [2026-11-16] 456 移动抓放复跑与场景碰撞短测

- Luna xhigh 在 dgx56 原样复跑冻结的 456 F0–299，输出 `examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/`。250 Hz 审计通过，执行轨迹 SHA-256 与冻结版一致。F80–241 每帧双指接触，最大搬运滑移 4.902 mm，椅面 F242–244 连续承重后于 F245 开爪，独立支撑 1.836 s。
- ep5 用 SAPIEN/PhysX 抽测 RAS Stage2 地板、架板、台面三份碰撞几何。五个采样点的落体支撑通过，抬高碰撞体的反例均触发。结果在 `examples/egoexplore/ep5/simple-scene-physics.a34ggF/`，Stage3 仍等待显存和缓存条件，未生成本轮的 final_scene.glb。
- 读取保存的 Chairbottle 碰撞记录，两条路线首碰同为 F89。原路线为 `steer_motor_link3` 与桌面碰撞，route-B 为夹持物体 `case` 与 `torso_link1` 碰撞。该样本本轮只读复核。

## [2026-11-16] 移动抓放 Stage 0 及逐片轨迹验收

**类型**: 新增 / 修改
**影响范围**: docs/18_mobile_manipulation_template.md、docs/20_stage0_tracking_and_acceptance.md、456 已有回归审计

### 修改内容
- 新增主管线与逐片验收页，集中记录六条源视频的轨迹误差口径、物理验收、Stage 0 MP4 和待验证问题。现有移动抓放模板链接到该页。
- 用已冻结 pair、计划和物理 trace 核对源帧、重复运行身份并重算可用的指垫位姿 P95。保留历史重定向参考的来源限制。现有回放及控制器代码未编辑。

### 验证结果
- 文档命令通过 shell 语法检查、Stage2 双窗合并 smoke，以及 456 和 7 的原长度物理 trace 审计。审计输出为 `examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/frozen_regressions.json`。
- 文件号 015 的两段 Stage 0 MP4 均为 409 帧、5 fps，手观测与补帧覆盖率记录在该样本的渲染指标。dgx56 与本地展示版哈希一致。

## [2026-11-17] 统一轨迹报告与 ep5 合场景复核

**类型**: 修复 / 验收
**影响范围**: scripts/compat/unified_trajectory_report.py、456 和 file-015 统一报告、ep5 合场景报告、docs/20_stage0_tracking_and_acceptance.md

### 修改内容
- Stage 0 分段位置统计改用各自分段的源帧。物理报告新增实际命令源帧和累计仿真时间，并保留源帧/物理执行口径。
- 从已保存的碰撞与物理数据核对 ep5 的实际躯干上限、开爪帧和滑移。更新合场景报告中 RAS Stage2 派生资产的来源，区分首次双指接触到贴合与抬升后的带载滑移。

### 验证结果
- 用 456 全 300 帧和 file-015 稀疏 409 帧执行公共报告器，逐分段独立复算位置 P95 和有效样本数。逐行核对 456 命令源帧和物理时钟，两个样本全段误差与修复前一致。
- 复核新版 456、file-015 的两路 Stage 0 和 ep5 合场景的两路 MP4。ep5 新增 trace_audit_20261117.json，F458–590 连续持物且最大滑移 1.67 mm，台面 F597–599 承重后 F600 开爪，独立支撑 4.036 s。
- Chairbottle 路线 C 在 20 Hz 目标节奏下完成独立对照（7,400 个 4 ms 物理步），仍于 F128 碰木椅，躯干中段峰值由 55.7° 到 63.3°，未授权两次释放。456 的 pair provenance 复核确认 F75 主偏差来自目标改写，并发现 Stage 0 的盒体轨迹沿用了改写后位姿列。
- ep4 使用环境中已有的 CUDA 12.6 头文件、库和 ninja 通过 nvdiffrast A100 独立编译及加载预检。同源 mainv3 在 GPU 4 的新运行目录启动，PID 3651062，验证进程存活，最终资产待生成。

## [2026-11-17] 456 独立物体基线与接触窗物理 A/B

### 修改内容
- `scripts/stage0_trace.py` 增加按源帧接入独立物体位姿的配置，456 通过 `configs/stage0-independent-object.json` 使用前序同源盒轨迹，保留此前 456 配置以复现历史结果。
- `scripts/stage0_render.py` 在盒体位姿缺测时隐藏盒体，并从画面取景及轨迹中排除占位姿态。`scripts/compat/unified_trajectory_report.py` 从物体误差排除缺测帧，补充仅源锚点结果。
- `docs/20_stage0_tracking_and_acceptance.md` 记录 Stage 0–3 的抓取窗对照与独立历史通过基准，包含原片及新物理视频链接。

### 验证结果
- Stage 0 共 300 帧，前序盒姿 20 个可用源锚点、266 个插值、F286–299 缺测。与原盒轨迹及原夹爪目标逐项核对；双视频均为 300 帧、30 fps，误差摘要的物体可用帧分母为 286，锚点分母为 20。
- 两组以精确原重定向为窗外约束，在 F64–90 内修改目标，分别执行全 300 帧、2,500 物理步并渲染。旧逻辑局部版无双指/抬升。原片证据版 F72–134 夹持并净移 0.738 m，F135 失夹，F148 触地。无目标支撑承重及开爪授权，两版均未通过。

## [2026-11-17] EgoExplorer ep4 Stage 3 恢复与 RAS 导出

- 从同源 41 帧重建缺失的 VGGT 置信度并逐项验证像素、对齐点抽样和外参，恢复 57 个完全匹配的实例可见帧和最佳视角。原任务在工作进程退出时丢失内存队列移交结果，恢复流程按实例保存并在 GPU 3/4 复跑，从磁盘合并 57 个网格。
- RAS 生成 `final_scene.glb`（76,174,024 字节，SHA-256 `8599aabf1f7fefee2e38ff5976a702c25f7aee1ffda324cddbab7b69b4ec8617`）。GLB 容器和 57 个三角几何读取通过。项目验收页和本地 HTML 已同步，记录个别资产尺度保护和待复验的 R1 碰撞。

## [2026-11-17] 456 慢速搬运复跑与 ep4 原生场景物理预检

**类型**: 物理回放 / 验收
**影响范围**: scripts/compat/replay_timing.py、scripts/compat/render_source_and_sim.py、scripts/compat/unified_trajectory_report.py、456 成对物理回放、docs/20_stage0_tracking_and_acceptance.md

### 修改内容

- 支持将原片源时间、回放索引和实际物理时间同时保存。合成视频严格按同一源帧解码，逐帧误差使用慢速网格中精确对应的源帧。原回放节拍仍可复现。
- 456 保存 B 起夹前缀，验证盒系抓姿与闭爪慢速搬运，记录失滑和承重释放数据。
- 验证 ep4 原 RAS 的最终 GLB、Z-up 地板、黑台面局部支撑与原生大烧瓶。记录小烧瓶的对象缺失及同源相机尺度问题。

### 验证结果

- 三个报告/时间模块和 456 回放器通过 Python 编译。重新运行 B，24 个 trace 字段逐数组一致。
- 半速实际物理 517 行、4,308 步，F0–81 实测前缀与 B 一致。盒子未触地，椅面未承重，未开爪。左右合成视频与独立右腕均为 517 帧、30 fps，本地哈希与 dgx56 一致。
- ep4 球体地板和黑台面落体对照通过。原生大烧瓶末 125/125 个物理步持续承重，记录 16.4° 姿态变化。
- ep4 台架半速执行 5,171 个真实物理步，大烧瓶未离开起始台面，无目标台面接触和开爪；记录逐帧误差、四视图和独立右腕。静态深度对应交叉验证支持局部正缩放，但留出残差不足以做夹爪配准。
- 三分之一速与半速在 300 个原片整数帧指垫目标逐元素相同。执行 6,116 个 4 ms 步，F90–210 滑移 P95 2.51 mm，未接触椅面，未开爪。ep4 补渲染原 GLB 的 56 个可视环境网格，物理 trace 未改。
- 末段定位试验保留三分之一速实测前缀至 F180，F230 最后双指接触，F230.333 椅面首次承重。独立承重尾段 6.8 s、落点误差 9.97 mm，受控释放未通过。未放宽碰撞、躯干限位或开爪门限。

## [2026-11-17] 共同承重释放证据与 ep4 小烧瓶物理接入

**类型**: 修复 / 物理验收

**影响范围**: examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py、examples/r1_multicontact/replay_multicontact.py、docs/20_stage0_tracking_and_acceptance.md

### 修改内容

- 释放使用真实同一子步的双指受力与支撑冲量。修掉授权后渐开命令被立即全开覆盖的问题。456 的撤离尾段随包内源时域，R1 多接触回放新增同子步夹持承重、实测开口、独立支撑和支撑家具碰撞轨迹。
- 456 保留三分之一速搬运后试验支撑间隙驱动的座面接近。ep4 用源视频中的实际小烧瓶、SAM3D 网格、独立放置锚、同帧尺度及真实右腕观测运行 R1。所有原生场景和已冻结包保留。

### 验证结果

- 历史 456 通过新版验收。偏移 +731 的编号回归物理逐数组一致。无支撑和接触/承重错开的负例均未授权。
- 456 新版保持夹持至椅面近旁，盒底与椅面仍有约 2.35 mm 间隙。ep4 小烧瓶落体验证站稳，原片驱动的物理抓放运行没有建立持物抬升，只测得 2 行双指夹持。更新局部质量与逐帧验收页。


## [2026-11-17] Chairbottle R1 contact-policy diagnostics

**类型**: 物理回放 / 诊断
**影响范围**: `examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/`

### 修改内容
- 新增 full route-B 592 行诊断包和 wood→white 376 行包。只补 `object_ids`、`support_ids`；原手腕、瓶体、夹爪、底盘轨迹逐数组保持原样。包内登记桌面、木椅、白椅世界坐标三角碰撞网格、静态场景 GLB、同源视频哈希及来源限制。
- 保存两次 `contact-policy` 物理 trace、公共 `audit_contact_replay.py` 审计，以及原片左侧 + R1 四视图和独立右腕视频。历史 2026-11-16 运行未覆盖。

### 验证结果
- full route-B：592 行、9,866 个 250 Hz 子步；双指接触仅 F32–36，支撑碰撞从 F94、触地从 F138，498 个机器人/支撑碰撞帧、454 个触地帧，未授权释放或完成木椅/白椅转移。此包首段 F42–150 为旧插值诊断路径，不作源跟踪通过结论。
- wood→white：F227 获得夹持、F234 抬起；座等策略在 F578 授权、F579 开爪。独立支撑到 F589，但瓶体移动 22.89 mm 并倾斜 39.98°，最终放置未通过。
- 两组四视图和源片合成视频分别核对为 592/376 帧、15 fps；独立右腕视频帧数相符。source registration 仍未验证，源数据只有单侧右腕；瓶体质量沿用既有仿真值 0.08 kg，非实测。
- 未改公共回放代码。`examples/r1_multicontact/README.md` 和 `docs/` 接口未受影响，无需同步。


## [2026-11-17] R1 共享时钟平滑物理对照

**类型** 测试与诊断

**影响范围** `examples/r1_multicontact/runs/shared-time-20261117/`、`docs/20_stage0_tracking_and_acceptance.md`

### 修改内容

- 实验目录保存冻结关节目标回放、共享时间排程、逐帧审计、250 Hz 执行 trace 和同时间渲染。延用公共物理及承重开爪，未把测试选项接入默认控制器。
- 验收文档记录输入来源、重现步骤、抖动、滑移、落座和碰撞结果。

### 验证结果

- 456 A 与冻结实测关节、指垫和盒体逐行相等。B 重跑的 250 Hz 指令、状态、物体和接触数组相等。
- B 保持相同路径点与 10 秒时长。搬运窗底盘线 jerk P95 为 240.60 → 182.49 m/s³。两版各 1,216 个自由搬运步均双指夹持，承重后开爪并在椅面稳定，碰家具各 26 行。B 的末态落点比 A 多偏 0.62 mm。
- 公共 release gate 自检通过，A/B 对比与独立右腕视频完成全解码。
- C 复用 B 的步表，对 73 行搬运目标做全身分窗求解，实际底盘线 jerk P95 进一步降至 136.12 m/s³，椅面承重开爪后稳定 1.968 秒，24 行机器人/家具碰撞。C 的 250 Hz 遥测可重复，视频解码通过。
- HOT3D clip-002088 的 20 帧同杯观察用于双腕平滑运动学测试，归档相机关键帧、逐帧手物表面距离和双腕 A/B。整窗固定杯系腕姿引入明显原片跟随误差，未做 R1 双臂物理。


## [2026-11-17] HOT3D 与 R1 执行轨迹视频

**类型** 可视化与验收

### 修改内容

- 新增实验目录 `examples/r1_multicontact/runs/shared-time-20261117/trajectory_overlay/`。HOT3D 输出校准回投和固定世界坐标轨迹。456 C 输出与原片并排的实测夹爪、输入目标、实际盒体和底盘轨迹。
- 本地验收 HTML 增加两个带轨迹的 MP4。场景、轨迹输入和 SAPIEN 执行沿用已存档结果。

### 验证结果

- HOT3D 150 帧、456 300 帧，两个视频均为 30 fps 并完整解码。逐帧仿真时间、源行和 SAPIEN 静态相机校准通过检查。


## [2026-11-17] R1 人手腕轴与开口初值对照

- 新增 `examples/r1_multicontact/hand_landmark_retarget.py` 使用解剖腕轴、显式安装旋转、物理开口和关节限位生成带掩膜的腕姿与开口参考。
- `runs/humannet-alignment-20261117/` 保存同序列深度注记、R1 运动学和 250 Hz 物理对照，以及红色实际指垫与黑色目标的轨迹 MP4。
- HOT3D 150 帧固定底盘 IK P95 为 8.89 → 8.87 mm，完成运动学验证。HOI4D 的 156 帧物理对照在进爪开口保护下，两版均验证承重后实测开爪。指垫位置 P95 为 29.55 → 26.87 mm，保护版独立支撑 0.200 秒，放稳未通过。三条主视频完整解码，手部适配器测试通过。


## [2026-11-17] 五例夹爪双指中心轨迹对照

- `examples/r1_multicontact/runs/pad-trajectories-20261117/mobile/` 保存 456、Chairbottle 木椅到白椅、ep4 的 MP4、来源核对 JSON 和渲染脚本。456 和 ep4 使用 R1 仿真视角叠加双轨。Chairbottle 源坐标与 R1 分栏显示。
- `examples/r1_multicontact/runs/pad-trajectories-20261117/datasets/` 保存 HOT3D 花纹杯和 HOI4D 饮料盒的同源帧 MP4、坐标 CSV、来源 JSON 和渲染脚本。HOT3D 的两份目标中心重合，用黑色外缘保留 Stage 0。
- `examples/r1_multicontact/runs/pad-trajectories-20261117/chair/` 保存 Chairbottle 的独立 XY/XZ 对照和逐帧坐标。当前验收 HTML 增加五例播放、来源和有效帧链接。
- 五个主视频均通过 H.264 完整解码和抽帧检查，按顺序为 300、376、310、150、156 帧。ep4 仅对 248 帧有效手部观测绘制黑线。


## [2026-11-17] R1 重定向视频交付与验收规范

- 新增 `docs/21_retarget_render_acceptance.md`，约定整段四视图、黑红双指中心、误差和平滑门槛，提供 456、HOT3D、ep4、Chairbottle 和 7 的执行 prompt。
- 在 `docs/20_stage0_tracking_and_acceptance.md` 加入规范链接。读回 456 各级轨迹对照、HOT3D 运动学范围、ep4 右手来源、Chairbottle 全段及配准证据。将 7 号历史四视图、右腕和判定复制到本地验收产物目录。
- 规范本地与 DGX56 文件哈希一致，两个 Bash 块做了语法检查，原 7 号视频核对为 113 帧。

## [2026-11-18] Chairbottle 全身避碰、延迟前馈和移动第一视角对照

- 在 `examples/r1_multicontact/runs/pixel-umi-ear-20261118/` 的同一份 `REPORT.md` 补齐两组物理对照、逐帧证据和复现命令。全身 IK 实验隔离在 `whole_body_ab/`，ep4 延迟实验隔离在 `delay_physics_ab/`。
- `replay_moving_views.py` 输出原片、R1 虚拟躯干和腕部第一视角、外部黑红指垫轨迹，以及运动 CSV 和相机位姿。
- Chairbottle 两组各完成 592 帧 250 Hz 物理回放，家具碰撞从 463 帧降到 4 帧，B 失去持续双指抓持，两版未通过。ep4 延迟对照关闭通过，开启未抓起。两项实验均未进入主流程。A、B 的八个 MP4 完整解码，每个 592 帧。

## [2026-11-18] Chairbottle 首抓保护和全身 IK 自碰物理复跑

- `examples/r1_multicontact/runs/pixel-umi-ear-20261118/chair_contact_self_ab/` 保存同输入 A 和新候选的完整 IK、250 Hz 回放、接触和逐帧净空审计。保留 A 的起夹命令，实际双指离台后解锁绕行，加入 39 对右臂/夹爪与躯干自碰项。关闭延迟补偿。
- 复跑 A trace 哈希一致。新候选保住 F32 双指和 F42 抬升，家具碰撞减少到 1 帧，F162 木椅过渡自碰失夹。木椅重抓和白椅承重放稳未通过。
- 更新同一 `REPORT.md`。新四视图、独立躯干与腕视角均通过 592 帧解码，本机验收页校验新旧文件路径。
- IK 默认源帧范围改为从冻结 pair 读取并重算全部 592 帧。记录网格采样造成的重算差异，保留原物理用计划与 trace 身份。

## [2026-11-18] Chairbottle 木椅过渡全身 IK 与最终下发净空验收

- `examples/r1_multicontact/runs/pixel-umi-ear-20261118/chair_joint_seat/` 保留首抓和实测离台门控，加入木椅入座逐步底盘/手臂联合求解和限速后独立 FK 七点自碰扫掠。延迟补偿关闭。
- 首轮和更换站位种子的第二轮都跑完 592 帧，且实际自碰、瓶落地均为零。第二轮家具接触从 394 帧降至 5 帧，连续木椅承重最多 2 帧，未触发开爪和重抓。
- 同一 `REPORT.md` 保存逐帧、物理子步和复现命令。本机同一验收页追加两次整段及第二轮独立机器人第一视角、右腕。输出均按 592 源帧完整解码验证。

## [2026-11-18] 五条原片的公共管线复核与 EgoDex 桌面对照

- 在 examples/r1_multicontact/runs/five-case-review/REPORT.md 整理五条样本的代码入口、映射与物理分项条件，并接入 docs/00_管线总览.md。
- 重跑三个公共 SAPIEN 包和 HOT3D 运动学，复核已有 Chairbottle trace，完成 EgoDex 订书机的 126 帧原片右手投影。两项接触窗合并测试通过。

## [2026-11-25] 场景、手部与 Stage 0–2 交接

- 补充三部分输入、输出、代码入口、GT 对照、R1 验收和五样本快照。
- 更新文档首页，指向公共交接和五样本总报告。历史执行与覆盖清单保留。

## [2026-11-25] 移动操作失败归档与三路执行指令

- 归档历史诊断、实验判断和负例，将证据链接到原报告及产物。保留原路径。
- 新增场景、手部、Stage 0–2 三份执行指令。同步项目首页与交接文档。
- 静态核对入口、资产路径、文档链接及 Bash 示例语法。

## [2026-11-25] 躯干限位与下发读回审计

- 在失败归档记录实际硬包络、关节角解码误用和下发与驱动目标差异。
- 更新 C 路指令，先核对角度表示与子步驱动，再做硬／软姿态单变量对照。
- 读取 Round 14 原 trace 重算连杆俯仰，并单独复算零姿态映射。项目执行代码与现有运行配置未修改。

## [2026-11-25] 澄清软姿态对照的运行配置

- C 路的现有 Round 11 配置标为硬包络基线，合并和候选运行须显式选择策略配置。
- 补充软姿态模式的求解、下发及读回检查。核对现有配置确为硬包络且两项软权重为 0。

## [2026-11-25] 整理生产入口、桌面回归与实验归档

- 新建 `pipeline/` 入口视图，下分 scene、hand、stage0、stage1、stage2、tabletop。生产脚本和历史调用路径保留。
- 六个可复用检查迁入 `test/`，历史路径以相对链接兼容。冻结 7 号 pair、几何包与 trace 的现存身份，保留桌面 agent 受控版本。
- 两份旧执行指令、历史索引和四棵错误输出空目录树归档。失败经验保留一本，现行 agent 交接合入管线首页。
- 验证五个 CLI、四个冒烟检查及 7 号原始 trace 短窗审计通过。审计写入 `test/runs/tabletop/pickplace7-audit.tv5izS/audit.json`。

## [2026-11-26] 暂停 VLM 站位建议

- 现行交接改用已重建场景、物体轨迹、支撑碰撞和物理回读分析站位与搬运，同时核对验收渲染加载的场景。

## [2026-11-26] 三路测试分工与官方数据起跑

- 核对 HOT3D 002078 原始标注、物体网格、两份 150 帧轨迹和历史 Stage 1 空窗回执。
- 更新现行管线总览，补充场景、重定向和全流程三个 agent 的职责、验收指标与可直接运行的 HOT3D 诊断入口。
- 逐帧核对 HOT3D Round 15，记录空支撑标签阻止原支撑卸载计数，并写入 Stage 2 的首项回归。

## [2026-11-26] 场景分阶段验收与夹爪尺寸适配

- 总览与管线交接加入局部物理、完整移动场景的两阶段验收，以及独立桌面回归口径。
- 将原尺度夹持预检、可选均匀缩放副本和缩放后物理复验纳入 Agent 3 的 Stage 1→2 交接。

## [2026-11-26] 五个样本全流程验收

- 将五条 Stage 0–2 的正式交接命令和诊断输入写入总览。7 号桌面转为历史验收参考。

## [2026-11-26] 统一 Agent 3 阶段验收与姿态配置

- 明确五样本的 Stage 0、Stage 1、Stage 2 跟随与物理判据，逐条保留源帧和证据。
- 将正式命令拆成阶段验收与物理执行，取消固化的硬基线配置，改为显式选择本轮策略。
- 核对当前主 IK、回接和 Round 15 产物，登记全链软姿态尚未验证。

## [2026-11-26] 固定五样本数据交接格式

- 新增数据格式 v1，核对现有场景资产、手部注册、Stage 0、窗口、执行 pair 和物理约定。
- 总览和验收文档引用同一格式，标明现已读写的字段和待补的交付字段。

## [2026-11-26] 记录 456 物理正例及交互驻停规则

- 链接 456 已验收的旧渲染与物理回读。总览、验收和数据格式登记局部交互窗内固定底盘目标、持物移动及第二次到位后交互的顺序。

## [2026-11-26] 补充两工位间持续持物与协同

- 明确局部交互锁定底盘、搬运保持物体系抓姿并由全身 IK 协同、下个工位实测到位停稳后再交互。
- 在数据约定补充实际离台、首个持物移动和到位后的交互时序证据。

## [2026-11-26] 按五类重整项目文档

**影响范围**：项目 README、docs、变更日志。

- `docs/00_管线总览.md` 改为五类入口，项目 README 指向新总览。原交接、数据与三路命令的三个文件保留迁移入口。
- `docs/baselines/README.md` 汇集 456 移动与 7 号桌面冻结基线、MP4、代码及验收范围。
- `docs/mobile/{README,contract}.md` 整理移动操作状态顺序、逐阶段验收、五样本状态和生产代码索引。
- `docs/agents/README.md` 和三个子目录的 README 归并职责、交付条件、Agent 3 命令及报告入口。
- `docs/data/{README,format,parameters}.md` 归并字段、参数、软硬配置和已有 456 软姿态证据。
- `docs/archive/{README,round14_pipeline_snapshot,2026-11-26_three_agent_commands}.md` 归档旧指令、阶段快照和失败经验索引，原实测产物继续使用原路径。

在 dgx56 校验了 17 份 Markdown 的 197 个内部链接和 7 个 Bash 命令块语法，文档差异检查通过。本次交付为文档整理及对已有证据的核对。

## [2026-11-26] 成功案例与开题报告素材

- 456 移动抓放和 7 号桌面抓放的历史基线归入 `docs/succeess/`，旧基线入口转向新目录。同步更新文档总览、移动管线、参数页和历史索引。
- 新增 `docs/succeess/PROPOSAL_MATERIALS.md`、两个案例的原片／四视图关键帧 PNG 和与原始回放对应的 MP4 链接。图注标明源帧，报告区分历史通过范围与五样本进度。
- 核对两张拼图的画面和帧号、六个 MP4 的帧数与帧率，以及修改文档的相对链接和段落锚点。

## [2026-11-26] 成功案例逐项验收与 Agent 3 执行断点复核

- `docs/success/456/README.md` 和 `docs/success/pickplace7/README.md` 分别登记通过证据、未通过项和当前缺证据的范围。文档入口改用 `docs/success/`，旧拼写保留兼容链接。
- `examples/r1_multicontact/audit_contact_replay.py` 的逐帧 CSV 与 JSON 区分计划请求、底盘下发和仿真实测。补充交互锁定和承重等待各自的底盘步长及目标误差峰值，偏航按环形角差计算。执行器继续采用现有控制与门控。
- `docs/agents/agent3/agent3_README.md` 记录两个共享断点。456 软姿态版有 24 个停稳标签与同口径下的实测位置不一致。HOT3D 45 个双指接触帧缺 pair 支撑标签，但原台凳物理冲量可追溯。同步纠正数据参数、移动管线与历史索引中提前搬运的采样口径。
- 在两个独立输出目录重新审计现有 trace。456 的 300 帧 CSV 和 JSON 均复核，196 个运输锁定帧下发 XY 与偏航步长峰值为零，实测最大单帧 20.91 mm，实测与下发最大差 55.96 mm。本次复核未启动端到端仿真。

## [2026-11-26] Round 16 独立复核、资源盘点和对照视频修复

- 核对五个 Round 16 物理 trace、pair 与渲染身份，核实三种全段视频及实际物理结果。记录五条诊断未启用的净空门和独立严格 456 结果。
- `scripts/compat/render_source_and_sim.py` 只读取合成需要的数值帧字段，保留时钟校验和禁用 pickle。用原 trace 与含对象字段的双时钟样例验证，再解码 HOT3D 150 帧和严格 456 300 帧的整段 MP4。
- `docs/agents/agent3/round16_and_resources.md` 记录项目文件占比、环境与机器人外部依赖、三项冒烟、两次真实物理复跑及三维渲染的时间、显存与内存。复跑 trace 分别匹配 Round 16 HOT3D 和 strong-soft 456。

## [2026-11-26] 收敛 Round 16 失败说明与交付

- Agent 3 的五样本说明逐条区分实测断点与待验证原因。重新读取 456 trace，登记最后双指接触、实际末态位移及目标椅面的承重证据。
- 日常交付收敛为一页说明、一份五样本回读、一条严格 456 对照 MP4。成功案例回到开题素材入口，历史重复产物保留原运行目录供复现。核对报告内部链接和默认交付文件。

## [2026-11-26] Agent 3 共享执行器实测门控

- `examples/r1_multicontact/contact_replay_policy.py` 核对实测底盘位置、偏航和静止历史，区分待站位闭爪与已承重授权开爪。原自检扩展到实测往返、偏航环绕、无负载和承重释放。
- `examples/r1_multicontact/replay_multicontact.py` 在同一入口执行抓取/放置站位，按实测承重锁存原支撑，用变换后的碰撞体检查离台及搬运净空。夹稳时可在锁住底盘后恢复净空。目标支撑另行判定释放，修复授权后仍被右爪持物钳制的问题，并统一帧目标与子步驱动。
- `examples/r1_multicontact/audit_contact_replay.py` 导出停稳、起始支撑、净空、携物放行与下发开爪的逐帧证据。字段和实测结果同步到现行 Agent 3 和数据格式文档。
- 运行接触策略、循环释放及两个 Stage 1 冒烟。HOT3D 严格回放确认了空源标签下的实测原支撑 stool。严格 456 最终复跑为 52 个获授权的底盘下发行，物体净移 462.32 mm，F155 滑移超过门槛，F156 失去双指接触，未发生使用目标支撑的释放。严格阈值仍沿用 50/40 mm。

## [2026-11-26] Agent 3 阶段收口

- 在 Agent 3 现行文档明确 Stage 0/1/2 各自的验证边界，登记 456 历史宽走廊和 HOT3D 空窗适用范围。
- Luna 独立运行停稳及开口策略和循环释放自检，并核对冻结包与实际 trace 哈希。沿用已有物理证据，后续执行验证聚焦连续持物轨迹。 同源逐帧核对记录 F153–154 输入与下发变化，区分失夹前的时序和待验证根因。

## [2026-11-26] 连续携物对照基线

- `examples/r1_multicontact/audit_contact_replay.py` 核对 trace 与冻结 pair 的身份，并按每次搬运开始的实测物体系抓姿汇总滑移、下发步进和物体／底盘实测净移。暂时停运沿用原抓姿，撤手后才重新计算下一次参考。
- 在原 Agent 3 文档登记同一份 456 pair、实测基线及 50/40 mm、10 mm 和独立放稳验收条件。原 trace 保留，基线复算和代码哈希存入一次独立审计目录。
- 在真实 456 基线上复算下发最大步进 88.00 mm／33.27°、固定物体系最大滑移 42.58 mm。额外合成两轮交互回读验证临时锁定时保持参考、撤手后按正确源帧建立下一轮参考。

- 携物参考使用固定实测抓姿、五次时间轨迹和前向变换后的碰撞体最低点。自检覆盖持物净空、抓姿不变、末端物体位姿及下放时底盘保持。456 离线联合 IK 进一步核对了首行偏移、底盘规划净移和指垫步进。

## [2026-11-26] 连续携物的显式释放请求

- 循环门支持锁存已确认的释放请求，保留实际承重和双指证据；同动作状态下的开口回落保留该请求。回放侧集成和严格物理验收按独立运行记录。
- 已在 dgx56 运行循环门自检并核对五个冻结包的源帧连续性、pair 身份及引用几何。五条物理回归仍以严格 456 的实测验收为启动条件。
- 接入首个实测离台时的物体系抓姿、固定锚点携物参考与 WBC 重解。审计增加已锁存抓姿一致性证据，并用临时停运时重新取锚的负例验证能检出滑移遮蔽。

## [2026-11-26] 连续携物物理对照与下放断点

- Luna xhigh 在 dgx56 用同一 456 pair、Bstrong 软姿态配置和 50/40 mm 实测门完成 300 帧物理复跑。保持 SAPIEN 临时场景引用，修复携物联合求解调用时的生命周期错误。
- 独立 trace 审计复核 F103 实测物体系抓姿与运行锁存一致。新搬运下发最大指垫步进为 16.27 mm／1.38°，滑移峰值 0.0156 mm，底盘实测带物平移 937.45 mm。
- 定位 F218 实测原桌净空降至 38.23 mm 后，下一帧起下放被搬运门冻结。实测椅面无承重、无释放。另保留前段 42 帧碰支撑与同源轨迹保真差距。更新 Agent 3 现行文档与五样本报告入口。

## [2026-11-26] 456 原物体路径半速 A/B

- 在共享回放入口接入实测驻停后持物下放，沿用 50/40 mm 净空门和相同接触探针。A 走两端插值。B 保留冻结物体路径并在第一个净空冲突前停止。
- 给多接触四视图增加经 pair 验证的 Stage 0 黑线与 PhysX 回读红线。两版左原片右四视图均解码核对 300 帧、15 Hz，B 标明 F143 阻断。
- 记录 A 在 F213 开始下放、F238 指连杆碰椅，B 在冻结参考净空冲突前停止。两版均未发生承重开爪。复现、影片、逐帧资料和同源对照写回 Agent 3 现行 README。

## [2026-11-27] 456 盒姿溯源、就位下放与五样本逐阶段验收

- 对五条 Stage 0、最终 pair、逐窗清单和实际物理身份逐项核对。Agent 3 现行 README 登记冻结通过范围、各段首次错误和缺证据，保留历史 456 与 ep4 物理正例。
- 用相同网格、原片、相机和碰撞面复核 456 盒姿写入谱系。追到 Round 8 执行走廊已出现桌面穿入，Round 13 继承全部 300 行盒姿。独立跟踪在搬运转场缺可信米制深度，保留原包。
- 共享 R1 执行器在实测到位后进入放置，沿用连续下放解；目标支撑承重继续参与开爪门控，路径阻断禁放。编译和两项策略自检通过。相同 pair、配置、接触探针和 50/40 mm 下做两次物理控制器对照，A 消除原碰椅并完成承重开爪，仍因重新闭爪未达到 1 秒放稳；B 保持 F143 阻断。两版 MP4 解码校验与复现均写入原 MD。

## [2026-11-27] Stage 0 缺帧和固定锚点平滑

- 对同物体、同自由运动段的短手部缺口按源时间做位置插值和旋转 SLERP，记录新补帧掩码。冻结前平滑修正在固定端点附近收敛，原接触保护、开口、物体和底盘字段保持。
- 用同一配置冻结 456、ep4、HOT3D、HOI4D、Chairbottle。Chairbottle 最大平移步进 63.42→45.75 mm，HOT3D 66.47→42.71 mm，ep4 补 F534–538。保留 ep4 和各条残余姿态诊断，后续实测需继续检查。
- 在原 Agent 3 文档登记五条数据、平滑、手物与执行的分层证据，以及执行时钟上的插值和减速口径。

## [2026-11-27] 固定场景的开爪保持与放稳对照

- 实际授权开爪后锁存开口，禁止旧尾段命令回闭。只有实测清离后遇到明确登记的独立抓取窗，并核准对象、支撑和站位时才允许下一轮闭爪。两项策略自检和编译检查通过。
- 同一冻结输入完成物理 A/B，50/40 mm 保持。A 真实开爪后 517/517 物理子步独立支撑，连续 1 秒验证通过；末态姿态、早期碰撞、机械限位和主动回撤仍需验。B 保持 F143 阻断。原 Agent 3 MD 更新双视频和逐帧对照。
- 保持米制网格和原时序试算 F120–150 的共享刚体配准。五个留出帧平均轮廓 IoU 0.388→0.434，不同起始方向恢复的姿态分歧很大，未发布恢复包。保留证据，不启动五条全链路回归。

## [2026-11-27] 冻结 ep4 A 落姿与开爪后接触隔离

- 公共 R1 入口新增冻结 pair 的源帧、对象、刚体变换和资产身份检查，并导出指垫中心相对场景和瓶体的逐帧几何证据。A/B 均通过格式校验，零接触 B 的几何异常保留。
- 记录落姿的实测线速度、角速度和清离后每次机器人物体接触的帧、子步、连杆与冲量。冻结 A 的 F829 重碰定位到右夹爪第二指。
- 同 pair 的隔离撤腕候选消除了重碰，首秒仍位移 41.06 mm，未写入公共默认流程。逐帧对照、视频和 dgx56 复现命令登记在 Agent 3 原报告。
- 取相同瓶、台和物理配置做 250 Hz 无机器人落姿对照。F827 零速能站稳，F827 实测速度与 F828 两种初速均翻倒，把剩余问题隔离到支撑落姿及卸力过程。

## [2026-11-27] 基于实际落座的连续慢放、卸力与撤腕

- 公共 `replay_multicontact.py` 增加 `--settled-release`。相同 pair 的同台落座使用碰撞体底面限速，开爪前检查实际承重、瓶姿和速度，逐步降低指爪力上限并对每指开口限速，保留 250 Hz 和 50/40 mm 读回。输出实际时钟、两指位移目标和力上限。
- `release_clearance.py` 复用已验证的实际碰撞体短步选向，开爪清离后按读回撤腕。冻结 A 同源实测 267/267 子步独立承重，1.068 秒位置跨度 0.332 mm，撤腕 74.0 mm 后仍零重碰。
- 在 Agent 3 原报告登记严格基线、两次失败验证和慢放通过结果，以及同源 MP4、右腕、逐帧表和复现命令。公共流程与接触门控自检通过。
- ep4 放稳通过后，同入口同 50/40 mm 配置复跑 HOT3D 和 HOI4D。完成物理和审计，分别见 9 与 2 帧双指接触，均无真实离台搬运授权。原报告新增四视图、右腕和逐帧证据。

## [2026-11-27] 公共抓取站位、工具净空和实测夹姿搬运

- `contact_replay_policy.py` 从同一状态内的累计开口变化识别渐进闭爪及开启事件。`replay_multicontact.py` 增加实验开关 `--acquire-clearance`，按实际驻停、双指持物和实测 50/40 mm 净空先后放行，导出站位和抬升审计。
- `release_clearance.py` 根据 R1 相机、手指和支撑碰撞几何计算抓放共用的物体系抓姿净空。`bp14_dual_arm_sim.py` 在重选站位阶段复用累积躯干限位坐标迭代求解。
- HOT3D 同一冻结 pair 通过真实离台、搬运和 1.068 s 放稳，全程无支撑碰撞。HOI4D 同入口达到真实离台，增加同桌异位搬运使用实测抓姿锚的公共分支。旧 ep4 的 8 项物理读回数组逐元素不变。验收和同源视频登记在原 Agent 3 报告，7 号未运行。
- 最终净空恢复用运行时物体与腕姿计算重新抬升。HOI4D 在 F105 实测重过搬运门，F179 清离后独立承重 1.068 s、跨度 2.260 mm。最终 HOT3D 物理读回与已验放稳逐元素一致。

## [2026-11-28] 定位 R1 参考、IK、下发和物理跟随误差

- 用冻结 trace 重建公共回放的内部规划参考。记录 HOT3D 端点重规划造成的源轨迹偏差、HOI4D 首段下发躯干越限，以及 ep4 离台时仅实测越限的两帧。
- 在 HOI4D 首帧原站位上做 URDF 界、硬躯干界和带规划余量三种数值 IK 对照。原 Agent 3 报告增加逐帧 CSV、单帧证据和求解代码定位。

## [2026-11-28] 隔离修复 R1 的携物参考、躯干下发和离台切换

- 公共回放增加冻结物体路径携物、统一累积躯干规划与下发约束、基于双指接触和卸载的起升重定时试验入口。公共下放使用原有 40 mm 持物条件，首次进入搬运与重新放行保留 50 mm。
- 用相同 pair 完成 HOT3D、HOI4D 和 ep4 同源前后对照及独立承重读回。ep4 消除躯干过冲并保持放稳，HOI4D 通过躯干门但仍有滑移和落点偏差，HOT3D 搬运参考更接近源轨迹但全段跟随仍待改善。
- 在 Agent 3 原报告登记逐帧数据、原片与黑红四视图、独立右腕、未通过的门控及隔离复现命令。数值单测、接触窗交接自检、物理和审计均执行。

## [2026-11-28] 分阶段验证无交互跟随与物理携物

- `scripts/stage0_render.py` 统一 Stage 0／1 底盘坐标语义，增补黑色冻结目标、红色运动学 FK、逐帧底盘和关节余量。公共预览支持固定参考底盘和联合全身 IK 对照。
- `scripts/compat/large_range_track.py`、`examples/r1_multicontact/contact_replay_policy.py` 和 `replay_multicontact.py` 增加公共携物净空残差、同进度源帧记录及实测跟随滞后的局部重定时。以两个冻结样本验证 50/40 mm，候选有跟随改善也有落点退化，保留对照记录。
- `docs/agents/agent3/agent3_README.md` 登记 ep4 冻结、Stage 0、Stage 1、Stage 2 视频与逐帧证据，`docs/21_retarget_render_acceptance.md` 同步两种红线口径。修正坐标后的 Stage 0、Stage 1、Stage 2 共 20 个交付视频逐帧解码通过。

## [2026-11-28] 共享全身 IK 起手与原生接触窗

- `scripts/stage0_render.py` 的全身预览用逆序终点为正序初始站位和关节种子。HOT3D 与 HOI4D 使用同一套跟踪、连续性、底盘搜索和步长配置。两个冻结轨迹的无交互位置、姿态、机械限位和步长验收通过。
- `examples/egoexplore/video_to_r1/merge_agile_contact_windows.py` 接受 R1 执行器已支持的旧版底盘参考坐标约定。用原片、米制注册、实际 SAM3 掩码与原生 AGILE 产物交接四个窗口，窗口外手、开口和物体逐元素一致。
- Agent 3 原报告登记视频、逐帧误差、原生窗口身份、物理加载哈希和 50／40 mm 门槛。按阶段保留夹持几何、碰撞和离台的真实判定。
- `examples/r1_multicontact/replay_multicontact.py` 在缺未来有效释放指令时锁住搬运并保存完整物理回放。HOI4D 同一冻结 pair 的失败复跑确认离台但未放行搬运或释放，门值保持 50／40 mm。HOT3D 物理复跑未确认离台。

## [2026-11-28] Stage 0 起手解与 AGILE 释放意图接入 R1

- 新增公共执行包准备脚本，用碰撞网格筛相向夹持方向、保持 AGILE 朝向连续性，并绑定 Stage 0 起手解与原片事件。验收 HOT3D 128 帧、HOI4D 251 帧窗外逐元素一致，以及各窗口端点一致。
- 公共物理入口加入起手净空检查、实测双指法向力预紧和显式释放意图。50／40 mm、连续承重与停稳门保留。两条最终物理回放均未过完整抓放。原 Agent 3 报告记录 HOT3D 双指滑失、HOI4D 躯干包络投影后的首帧误差，以及独立视频、逐帧表、判定和统一复现命令。

## [2026-11-28] HOT3D 单样本公共入口 A/B

- 在同一场景、配置和 50／40 mm 门槛下，从公共入口新算历史 pair 和 Stage 0＋AGILE pair 的探针与物理回放。测试输入差分、复现入口、逐帧读回和视频归档到 `test/runs/stage2/hot3d-frozen-ab.xwll5Y2N`。
- Agent 3 原报告记录历史版复现离台、搬运、承重开爪和 1.068 s 放稳，保留 F72 微小关节超限。新版的起手实测与历史版一致，首个物理失败出现在夹紧后的抬升，离台和后续门控未通过。本次对照保留执行代码。

## [2026-11-28] HOT3D 自动夹持筛选和源轨迹执行

- 公共 R1 回放的 `--auto-grasp` 从注册抓姿、网格和夹爪行程生成候选，以短段实际夹持、离台、滑移与碰撞筛选。入选后沿原参考搬运，按执行滞后局部增加物理子步，接近净空门槛时做高度反馈。
- HOT3D 使用原 50／40 mm 配置通过试抬、搬运和承重释放，独立复核 F131–145 的 250 连续支撑子步。接触策略支持从释放后的物理读回选取首个连续独立放稳窗口。原 Agent 3 报告记录诊断、渲染、复现和残余关节超限。

## [2026-11-28] HOI4D 与 HOT3D 公共起手、试抬及放置回归

- 公共回放使用执行约束下的首帧全身 IK 初始化，记录首帧实际目标误差。相向夹持的试抬按桌面合拢与空中滑移分别验收，并修复站位变量覆盖候选及试抬 JSON 布尔值序列化。
- 平面支撑在计划下放后使用物体碰撞底部的实测间隙慢放，并在实测承重、开爪后通过已有几何避碰逻辑撤腕。50／40 mm 及 1 s 验收保持。HOI4D、HOT3D 的结果、复现和媒体在 Agent 3 原报告记录。

## [2026-11-28] 移除公共 R1 执行的躯干硬裁剪

- 删除 `--consistent-torso` 和公共执行器的躯干硬投影分支。主 IK、站位搜索和固定站位重解统一使用软残差；保留机械关节限位、指令步长、原躯干实测验收和 50／40 mm 物理门控。
- 同输入重新跑 HOT3D 和 HOI4D。两份真实 trace 的躯干软模式已启用且硬投影计数为零。Agent 3 原报告登记新命令与物理回归缺口，同步更新当前参数页。

## [2026-11-28] 标明公共入口与历史复跑的边界

- Agent 3 页面把带旧躯干参数的 A/B 标为历史对照，在当前操作区标明唯一公共移动抓放入口、旧独立入口与测试产物的用途。旧配置、视频及物理取证按原样保留。

## [2026-11-28] 按当前管线生成文件索引

- 新增 `scripts/maintenance/organize_r1_workspace.py`，按公共入口、三组交接、成功证据、测试和历史硬躯干命令整理目录。Stage 2 展示已有判定与缺失终态的异常退出，过滤短试夹和探针的重复结果。
- 在 dgx56 用真实仓库验证扫描和 Markdown 输出，并用隔离目录核对旧脚本、缺 trace 和异常退出的分类。Agent 3 文档登记使用方法。

## [2026-11-28] 生成 Real2SimGripper 现行入口与成果索引

- 新增 `docs/WORKSPACE_INDEX.md`。标明现行阶段入口、旧独立入口、成果与复现收据、冻结依赖和中间诊断的归档标签。独立审计的符号链接归到原回放，各运行目录和证据保留原位。
- 检查索引全部链接、ep4 冻结包 27 项校验及 HOI4D U6 的两项探针依赖 SHA-256。

## [2026-11-28] 验证 Chairbottle 的真实移动、头部相机与连续 IK

- `examples/r1_multicontact/replay_multicontact.py` 为已发起的抓取记住当前站位，只有最终回放的实测离台证据解除抓取等待。
- `examples/r1_multicontact/render_multicontact.py` 和 `pipeline/video_to_r1.py` 由公共合成入口按 R1 头部 ZED、右腕 RealSense 安装位渲染并记录相机位姿。
- `examples/egoexplore/video_to_r1/register_video_observations.py` 从已通过的配准导出米制相机到世界位姿，保留源帧、时间戳和有效掩码。
- 已验完整 Chairbottle 视频解码，核对 37 个源相机朝向，并以既有 R1 URDF 实测 Pink 固定站位热启动。代码、结果和复现命令汇总在 `docs/agents/agent3/agent3_README.md`。
- 同一 Chairbottle 输入的完整 PhysX A/B 验证了抓取失败后保持首个站位。HOT3D 正例仍可在真实离台后推进搬运并在承重后开爪。通过公共入口合成测试和相机注册的已知变换验证。

## [2026-11-28] 接入源相机证据与可重建的上游源码

- 公共 `compose` 支持 `--source-cameras`。核对原片 SHA-256、相机刚体位姿和源帧后并入 SAPIEN 头部回读，输出原片和机器人光轴对照。EgoFound3R 注册现在写出源片哈希。
- `pipeline/dependencies/` 固定八个上游源码版本，并记录 PhysX 和 Pink 的分离环境。用 `R1_ASSET_DIR` 选择 Galaxea R1 资产。
- `pipeline/stage1/` 保留 AGILE 的窗口启动及原本地补丁、4D-HOF 的准备、推理和模型产物打包命令。
- 已验证同源 Chairbottle 592 帧视频和相机输出、不同原片的相机拒绝、八个源码 checkout、AGILE 配置预演及 4D-HOF 的 20 帧手和物体预测导出。资源与迁移配置写入 Agent 3 原文档。
- Luna xhigh 的隔离 Pink 物理 A/B 通过了实测停稳、首抓离台和部分搬运检查。保存同输入逐帧表、计算代码、重跑命令与原片同视角媒体。后续抓放仍停在冻结物体参考的 40 mm 净空门。

## [2026-11-28] 对齐 Stage 0 空间尺度、Stage 1 资产交接和 Stage 2 头部参考

- 新增 `pipeline/dependencies/README.md` 说明发布源码、固定的引用库、R1 资产及数据环境。
- `scripts/stage0_spatial.py` 和公用 Stage 0 入口支持同源相机与承重高度的统一空间缩放。合并和执行校验同一尺度的几何哈希。旧轨迹的完整物体 ID 及可选阶段名称得到兼容。
- `scripts/compat/large_range_track.py` 及 Stage 2 启用实际 ZED 链的头部软目标，保留实测角度和误差。正式右腕视频在保留光心和光轴的同时校正滚转。
- Chairbottle 592 帧在同一配置下完成新尺度 Stage 0、无优化窗口交接和真实 PhysX。资产和轨迹同倍率校验通过。首帧头部倾角更接近原片，全段朝向、夹持和放置尚未通过。
- 统一逐帧报表安全跳过不参与指标的旧 runner 对象记录，保留禁用 pickle。已有完整 PhysX trace 的报表重生成成功。

## [2026-11-29] 公共 Pink 首抓和冻结 pair 相机 A/B

- 公共 R1 物理入口增加可选固定站位 Pink、原片外参读取、相机 IK 开关和实际头部回读。沿用实测停稳、物理接触、50/40 mm 和承重释放门。
- 隔离 Pink 工作进程并复核 URDF、手臂和躯干关节次序与热启动。冻结物理的缓存身份包含外参、共享配置及启用 Pink 时的相关实现。
- Luna xhigh 用同一已存在的 Chairbottle pair 完成双侧全段物理与渲染。两侧首抓、实际离台和部分搬运成立；F40 相对偏航未改善，原参考路径的在途净空仍中断完整抓放；原片独立尺度和绝对外参未核准。结果已写回原验收 MD。

## [2026-11-29] Chairbottle 拉片与 Stage 0/1/2 验收说明

- 更新 [Agent 3 原验收文档](../agents/agent3/agent3_README.md)：保留冻结 pair 的相机 A/B 正负证据，定位 F40 站位与 Pink 分层、F89 原支撑固定高度与瓶姿补帧，记录注册、到站规划和局部净空的统一验证顺序。
- 拉回 Stage 0 和两套 Stage 2 MP4，核对服务器 SHA-256，并抽验机身头部、右腕和合成视频的源帧对应。未改代码、场景、pair 或 50/40 mm 门槛，未启动新物理运行。

## [2026-11-29] Chairbottle 局部搬运净空与站位朝向验证

- `examples/r1_multicontact/release_clearance.py` 增加按冻结碰撞体、物体扫掠脚印和地板计算的保守局部净空。`replay_multicontact.py` 在参考路径搬运下接入参考与实测两路净空，保留 50 mm 实测离台及 40 mm 搬运门，记录触发类型及逐帧遥测。
- 冻结同源 592 帧物理回放，独立净空对照使实际搬运 F42–88 延长至 F42–125。F126 在木椅附近触发参考净空保护，双指连续夹持，未进入承重释放。桌面、自由区域、障碍与扫掠负例检查通过，头部、右腕及黑红四视图已核对解码。
- 同源场景示例的修正前后三件家具逐顶点留出记录在原 [Agent 3 验收](../agents/agent3/agent3_README.md)。
- 隔离站位航向 A/B 保持 pair、物理策略与通用 IK 头部开关一致。开启试验选中覆盖首抓的长段 −15° 候选，F40 实测航向更接近原片，零双指接触，33 帧机器人家具碰撞。保存两版三视视频、逐帧、差分和同包 Stage 1 零窗预览。站位开关未合入公共入口。
- 从同帧四视图裁出 Chairbottle 搬运保护停运、456 承重开爪并独立放稳的两个 GIF，校验图像解码和帧范围，更新原 Agent 3 验收文档链接。

## [2026-11-29] Chairbottle Stage 0.0 与到站路线

- `scripts/stage0_render.py` 增加 Stage 0.0 固定路线预检及半速输出。采用 URDF 上下限、上一帧关节热启动与 10° 步幅，增加同源头部偏航/俯仰逐帧读回。两组完整 592 帧视频、逐帧和图形解码通过。
- 对照原尺度和统一 1.15×。固定底盘扫掠余量从 17.49 mm 提升至 47.10 mm，同时手目标到 FK 全段位置 P95 从 81.42 mm 增至 211.56 mm。运动学结论、三条历史物理媒体及复现命令更新至原 Agent 3 文档。
- 隔离 PhysX 路线回接采用原冻结 pair、Pink 与 50/40 mm，第一版 F149 实测停稳下放，F175 承重授权并于 F177 清离。回接旧规划后缀导致释放后再碰触及 F215 落地。保留整段 GIF、逐段实测和差分。
- V2 驻停和卸力回放使用同一冻结输入，F178 实测开爪、F179 清离，确认木椅独立承重 1.000 s。第二抓发生自碰和推瓶，F232 落地。V1/V2 整段 GIF、逐段偏差与碰撞存至隔离运行目录，归入原 Agent 3 验收。

## [2026-11-29] Agent 1–3、VLM 与 ViDiHand2 交接

- 更新 `docs/mobile/LAYOUT_AND_VALIDATION.md` 的规划目录树、模块交接面和旧 VLM 代码归属。同步 `docs/agents/README.md` 及 Agent 2 入口。
- 在 `pipeline/dependencies/sources.tsv` 锁定 ViDiHand2 官方源码与 V2 入口。依赖 README 记录权重、dgx56 已有环境、调用代码与 HOT3D 002088 复现。公共双手生产适配仍按验收任务登记。
- 通过文档链接、源码锁字段及临时隔离目录从本地镜像检出固定提交的检查。现有代码目录和运行产物原位保留。

## [2026-11-29] 明确 Agent 1–3 代码归属与 HOI 边界

- 目标目录统一按 `pipeline/agent1/`、`agent2/`、`agent3/` 命名。Agent 2 的 hand 交全段双手观测，hoi 交 AGILE／4D-HOF 的已注册短窗手物结果。Agent 3 负责到 R1 的适配、执行 pair、物理和正式指标。
- 更新目录布局、Agent 交接、依赖页、主管线合同与数据格式。记录仓根各目录的现状，区分现用实现、评估与历史产物；核对当前源码链接及两个 HOI checkout 的版本。文件沿原路径保留。

## [2026-11-29] 按 Agent 归位主管线并打包源码

- 场景适配归 `pipeline/agent1/`，原片手部与原生 HOI 适配归 `pipeline/agent2/`，Stage 0–2 实现归 `pipeline/agent3/`。独立 VLM 入口归 `pipeline/vlm/`。保留旧 Python 和 Bash 入口兼容，未改抓姿、物理门值和冻结输入。
- 通过隔离源码包的工作流冒烟、接触合并、Stage 0／2 新旧入口和 AGILE dry-run。大资产、权重与运行视频留在 dgx56。

## 2026-11-30 · 原仓代码与文档归位

文档顶层保留 00–03，Agent 3 归集 Stage 0/1/2，历史成功证据集中在 docs/success/。历史测试输出归档到 archive/test-runs/，ep3 两组渲染帧归入 archive/intermediates/。RAS 使用 third_party/VGGT-Omega，依赖恢复补丁同步。旧主管线转发归档，公共代码位置见 docs/00_管线总览.md。本次仅检查路径、补丁与归档完整性。
历史演示导出改读归档或当前 outputs，新演示写到 outputs。归档后核对五组冻结输入路径、两个成功样本的六个视频、HOT3D 两窗的九份 SHA-256 和 RAS 补丁。未运行模型或物理回放。

## 2026-11-30 · 运行入口、历史工具和失败证据

根 README 增加可执行的五样本与 HOT3D 命令。scripts/analysis、maintenance、legacy_examples 归集诊断、维护和旧样本入口；test/ee17 与 legacy_mocap 归集历史检查。根 envs 和 results 路径撤下，RoboTwin 与历史 results 直接使用真实目录。失败证据归 archive/failed-runs，原报告保留链接。项目经验与本日志集中到 docs/archive。输入清单的五组哈希通过，Python 语法和现行文档链接已核对；本轮未重跑物理。

## 2026-11-30 · 三类代表结果

examples/README.md 汇集桌面、Agent 和移动五样本，原始素材和同批运行在文档中逐项注明。40 份文件复制前后 SHA-256 一致，五组正式输入通过清单核对。范围外的 15 棵历史目录归 archive/sample-history。没有新增仿真回放。

## 2026-11-30 · 分开 Agent 使用指南、设计与运行记录

三个 Agent 的短指南改用 agentN_README.md。原场景、手部笔记和执行历史各自保留，交接文档解释正式链与冻结回归的差别。根 README 说明 configs、dataset、bin，outputs/README.md 与 test/README.md 分别说明产物和历史检查。更新文档及维护脚本引用。

## 2026-12-01 五样本续验

独立仓发布 9c824e5。公共落座和未确认试抬延续候选在 dgx59 串行验完五条，补跑 HOT3D 成片成功。补丁和证据按批次与样本存放。[回归报告](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)

## 2026-12-01 物理落座续跑与纸盒夹持审计

保留已验证的重抓工作实现。续跑实验、两例补跑、五样本结果与证据见[原批次 REPORT](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01 从实测末态接续落座

修正 Stage 2 物理续跑的接入时序，共用支撑边界、连续承重、开爪和撤腕门控。回放时间、审计 CSV 及渲染区分源图与续跑物理行。冻结输入和 50/40 mm 保持原值。[五样本证据](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01 HOI4D 接触与物理 A/B 验收

恢复 dgx59 后核读同物理步指垫接触，继续用同一冻结 pair、网格和 50/40 mm 净空运行隔离候选。B 试抬、搬运、承重释放及 1 秒独立放稳已验证。主管线源码和默认配置无改动，视频、逐帧与命令更新到了[原 REPORT](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01 公共抓取试抬接入

Stage 2 和共享物理配置依据登记交接启用现有自动抓姿候选及实测短试抬。保留末态续跑和同物体重抓，50/40 mm 不变。五样本运行、支撑和碰撞结果、逐帧证据与视频写回[原 REPORT](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01，Agent 3 已登记抓放窗的执行交接

公共入口用同源事件绑定 Stage 0 全身 IK 和物体系夹持轴。候选筛选、试抬、正式执行沿用同一条进窗轨迹，已确认分离后的撤腕使用原有机械开口余量。HOT3D 新 pair 通过承重释放和 1 秒独立支撑，视频、逐帧证据与回归范围见[实跑报告](../../outputs/experiments/registered-handoff-20261201.IRuyCNkY/REPORT.md)。

## 2026-12-01，移动操作的相机与 IK 同帧验收

公共入口将注册外参传给 Stage 0、物理回读与渲染。Stage 0 支持独立的相机侧站位预检。修复头部相机漏乘安装旋转、右腕画面被水平化和原相机主点没有使用的问题。新增原片、同相机仿真、R1 实测头部三栏对照及光轴和画幅检查。Chairbottle 的冻结回归保住了两次独立放稳；主动相机 IK 和新的运动学站位候选均未通过整段验收。见[同帧对照、代码位置和实测结果](../../outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/REPORT.md)。
