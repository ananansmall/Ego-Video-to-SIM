# Real2SimGripper 五样本数据交接格式 v1

适用于 456、ep4、HOT3D 002078、HOI4D、Chairbottle。数值轨迹用 NPZ，文件身份、标定和事件用 JSON，逐帧验收用 CSV，视频用 MP4。沿用现有运行器的字段和文件名。下文标为「交付约定」的字段由报告或清单补齐，当前运行器尚未全量自动校验。

## 1. 一次运行的文件

| 文件 | 写入者 | 用途 |
| --- | --- | --- |
| `manifest.json` | 运行交付方 | 本次样本、源视频、源帧、米制世界、资产与配置索引。交付约定，可复用已有阶段清单的字段，汇总时明确所用版本。 |
| `geometry.json` 和网格资产 | Agent 1 | 物体、支撑、碰撞和场景。执行包内带本文件，资产路径按该包解析。 |
| `registration.json`、`registered_hands.npz` 或带同等字段的标注输入 | Agent 1、2 | 相机、重力坐标配准、双手观测、数据质量。官方标注和重建字段保留各自来源。 |
| `stage0_trace.npz` | Agent 3 / Stage 0，消费 Agent 2 观测 | 原始重定向的冻结参考与观测掩码。 |
| `agile_windows.json`、窗口修正 NPZ | Agent 2 | 必需的手物窗口、源帧证据与局部目标。文件名沿用入口约定，算法通过来源字段辨识。 |
| `paired_targets.npz`、`agile_pair_manifest.json`、`handoff_frames.csv` | Agent 3 / Stage 1 合并 | 当轮最终执行目标、输入输出哈希和窗外差分。 |
| `multicontact_trace.npz`、`verdict.json`、逐帧 CSV、MP4 | Agent 3 / Stage 2 | 计划和实际下发、物理实测、分阶段验收。 |
| `episode.hdf5`・`issued_drive_episode.hdf5` | Agent 5 | 观测与实际状态在 `episode.hdf5`；逐子步指令另存，或合并进 `/issued_drives`，供 Agent 6 重放。仿真证据保留 NPZ、JSON、CSV 和 MP4。训练资格另按实测物理判定。 |

新实验写入 `outputs/experiments/<batch>/<sample>/`；多种子实验在样本下加 seed 和方案子目录。五样本公共入口的默认批次在 `outputs/regression/`，以启动时打印的路径为准。旧实验的 `archive/test-runs/stage2/` 供追溯。可引用已冻结的外部输入。总清单给样本 ID、运行 ID、格式版本、原片路径及 SHA-256、源帧范围／时间映射、标定和世界变换、手物／支撑来源、代码版本、配置与实际生效值、输入输出路径及哈希。缩放副本另有样本身份，登记原网格哈希、系数、原点及动力学策略。跨阶段核验 Stage 0、窗口、最终 pair、Stage 2 trace 和 verdict 的身份。

## 2. 公共坐标和时间

- **帧和时钟。** `source_frame` 是原片整数帧号，端点包含左右两端。代码中 Stage 0／1 用 `src_frames[N]`，注册与物理 trace 用 `source_frames[N]`。Stage 0 可抽帧，现有连续物理入口要求 pair 的源帧连续递增。录制帧号和当前 MP4 帧索引不同就附映射。源时间用秒，优先保留原时间戳。仿真时间用 `sim_time_s[N]` 和实际 `physics_substeps[N]`，慢放时保留原源帧。现有 `source_time_frames` 的单位是帧。
- **世界和姿态。** 右手米制，Z 朝上，地板 z=0，重力沿 −Z。变换 `T_A_B` 把 B 系点变到 A 系，齐次矩阵为 `[N,4,4]`，平移用米、旋转为 SO(3)。相机登记内参、畸变模型、分辨率、`T_world_camera` 方向及帧映射，留出帧验证。记录用于数据配准的尺度变换；量纲和坐标统一后再合并。
- **夹爪和底盘。** `T_world_pad` 指 R1 指垫目标。现有主手字段按右侧解释，双手观测的顺序和输出手侧须显式登记。`grip[N,2]` 是两个手指关节目标，单位米。实际指间净距另外按机器人碰撞几何标定。`base_se2`／`base_reference_se2` 为 `[x_m,y_m,yaw_rad]`；新包显式写 `world` 或 `r1_relative`，相对表示需保存初始底盘位姿。历史约定由原入口读取并注明。
- **有效性。** 保留观察、补帧、缺失。给控制器的有效姿态和目标必须是有限值。缺失行可以保留占位供数组对齐，验收时根据掩码排除。数组使用数值、布尔及 Unicode 字符串类型。历史物理 NPZ 有少数 object 类型辅助字段，外部交付把可变长度事件放 JSON，核心数值数组可用 `allow_pickle=False` 读取。 [现有校验](../../pipeline/agent3/stage0/stage0_trace.py#L63) · [R1 输入和帧连续性](../../examples/r1_multicontact/replay_multicontact.py#L187)

## 3. Agent 1、2 的输入

| 数据 | 最小交付 |
| --- | --- |
| **场景** | `geometry.json` 的 `objects[id]` 给 `mesh`、`collision_mesh`、`mass_kg` 及质量来源，可加 `texture`。物体网格为物体局部米制，与轨迹姿态配套。 `supports[id]` 给实际静态支撑或障碍，按现有运行器使用世界系碰撞网格，或 `center[3]`、`half_extents[2]`、`yaw` 与适用高度。此处 `center.z` 为盒状支撑顶面。场景渲染资产可用 `scene_visual`，同时给局部物理验收、完整重建状态及资产哈希。 |
| **手与相机** | 现有 `registered_hands.npz` 输出 `source_frames[N]`、`timestamps_s[N]`、`world_joints[N,H,J,3]`、`valid[N,H]`、`filled[N,H]`、`contact_logits`。(H) 为手槽数，(J) 为关节数。显式登记手槽顺序、关节名、可见性来源和接触分数含义。ViDiHand2 或官方手关节以同样语义对齐，分数来源独立保留。 |
| **物体与支撑观测** | 按同一源帧的 `object_id`、`T_world_object`、观察／补帧／缺失及对象资产引用。每个任务窗口登记原支撑与目标支撑的 ID 和对应证据。当前运行器支持单个动态任务物体与多个静态支撑，双手可引用同一任务物体。 |

现有相机注册、支撑加载与重建验证入口见 [观测注册](../../pipeline/agent2/hand/register_video_observations.py) · [资产加载](../../pipeline/agent3/stage2/replay_multicontact.py)。

## 4. Stage 0、1、2 逐字段交接

### Stage 0 冻结原重定向

- 必需核心数组沿用 `src_frames[N]`、`video_fps`、`playback_fps`、`base_se2[N,3]`、`T_world_pad[N,4,4]`、`grip[N,2]`、`T_world_object[N,4,4]`、`object_visible[N]`、`hand_observed[N]`、`object_observed[N]`。给 Stage 1 交接时也提供 `object_ids[N]`。
- 双手交接保留右手旧字段和 `T_world_pad_left[N,4,4]`、`left_pad_valid[N]`、`grip_left[N,2]`。每侧分别记录观测、短间隔补帧和不可用掩码，缺手时该侧显式无效。单手交互仍保留另一手的观测及目标。现有代码已有左手重组、冻结、预检和按手侧合并入口；每条实际加载的左手数据由运行回执确认。4D-HOF 当前原生导出使用右手 MANO，左窗需独立验收。旧验证器将 `hand_filled` 推成 `~hand_observed`，三态观测由上游独立掩码和清单补齐。冻结审计用实际源帧、观察掩码、标定与轨迹哈希。 [Stage 0 写出](../../pipeline/agent3/stage0/stage0_trace.py#L201)

### Stage 1 交接窗口并生成执行 pair

- `agile_windows.json` 全局给 `source_video_sha256`、`stage0_sha256`、`template_pair_sha256`、`world_registration_evidence`、`world_registration_sha256`、`stage0_base_yaw_convention`。每窗给 `window_id`、`object_id`、`hand_side`、`first_frame`、`last_frame`、`contact_evidence_frames`、`correction`、`correction_sha256`，并保存真实算法来源与原生资产回执。窗口修正 NPZ 用 `source_frames[M]`、标量 `object_id`、`weight[M]`、`T_world_pad[M,4,4]`、`T_world_object[M,4,4]`、`grip[M,2]`。
- 最终 `paired_targets.npz` 的执行字段为 `src_frames[N]`、`video_fps`、`grip_states[N]`、`grip[N,2]`、`T_world_pad[N,4,4]`、`T_world_object[N,4,4]`、`object_ids[N]`、`support_ids[N]`。正式包保留 `T_world_pad_retarget`、`grip_retarget`、`base_reference_se2`、`base_yaw_convention` 和适用的双手字段。状态编号须有数据说明；真实抓稳、开爪及承重以 Stage 2 回读取证。
- `support_ids[N]` 是逐帧支撑候选，悬空行可为空。每个抓放窗口另登记起始支撑和目标支撑。起始支撑由 Stage 2 从本次抓取前的物理荷载锁存，目标支撑仍按窗口及 pair 注册。现有合并器已核验对齐的原生 AGILE 和几何候选，4D-HOF 需要带来源的适配，当前正式合并路径的左手局部修正也需验证。 [冻结 Stage 0 绑定](../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py#L207) · [合并身份与差分](../../examples/egoexplore/video_to_r1/merge_agile_contact_windows.py#L458)

### Stage 2 记录物理回读

- 身份与时钟读 `loaded_pair_sha256`、`source_frames[N]`、`source_fps`、`playback_fps`、`physics_substeps[N]`、`sim_time_s[N]`。与最终 pair 一一对应，续跑另标仿真延长时间。
- 报告按 **冻结 Stage 0 → Stage 1 目标 → IK 计划 FK → 实际下发 FK → 物理实测**。已有 `source_pad` 为 Stage 1 的 pair 目标，`command_pad_fk` 为保存的关节下发目标计算出的 FK，`actual_pad` 和 `actual_object` 为世界系实测。 `target_pair` 是指垫系中的物体参考变换。实际子步驱动目标及完整计划 FK 仍需按验收补证据。
- Stage 2 运行时交付 `origin_support_ids`（实测起始支撑）、`object_clearance_mm`（碰撞体世界最低点到起始实测承重点）、`base_settled` 与 `base_arrival_delayed_frames`、`carry_permitted_rows`、`transport_confirmed_rows`、`placement_active_rows`、`carry_lift_correction_mm`（腕部净空纠正量）及 `release_drive_rows`。净空缺少观测或未启用时以非有限值表示。搬运确认要求物理放行且最终底盘下发确实步进。释放驱动表示承重授权后实际下发张开命令，实际开爪与撤手仍读物理反馈。
- 连续携物回放额外交付 `live_carry_object_to_pad[N,4,4]`、`live_carry_anchor_rows[N]` 和 `carry_plan_replanned_rows[N]`。有效行按起始稳定夹持的同一抓姿回读，审计单独核对实测起点和滑移。
- 核心接触字段为 `bilateral_substeps[N]`、`support_names[S]`、`support_impulse_by_name[S,N]`（N·s）、`authorized_release[N]`、`measured_opening[N]`、`withdrawal_clear[N]`。带底盘目标和实测、碰撞、姿态模式、净空门值、开爪与放稳。局部抓取、放置和重抓窗用源帧范围交接，按窗报告底盘世界系 XY／偏航目标是否固定和实测漂移。记录从实测夹稳与离台到首次持物移动、从下一个工位实测到位停稳到开始下放或重抓的源帧与仿真时间。持物移动段另报实测双指接触、物体系滑移及底盘与指垫的目标和实测。 `release_event_indices` 为数组行号，报告用源帧打印事件。在旧 trace 中 `sim_time_s` 是当前帧末累计物理时间。 [Stage 2 trace 写出](../../examples/r1_multicontact/replay_multicontact.py#L1579)

## 5. 五样本报表和检查顺序

逐帧 CSV 以 `source_frame` 为主键，同一帧有左右手时加 `hand_side`，追加 `sim_time_s`、`object_id`、`window_id`、观测状态、原支撑与目标支撑、位置误差 mm、旋转误差 °、净空 mm、接触冲量 N·s、实际开爪与碰撞。缺测留空并保留掩码。JSON verdict 对 Stage 0、Stage 1、Stage 2 跟随和 Stage 2 物理各给状态、首个失败源帧、实测值、门槛与证据。渲染标明黑线为冻结 Stage 0、红线为实际指垫。只有通过物理验收的训练导出才能标记 `training_data_pass`。

读取先校验帧号、shape、单位、矩阵、对象与支撑身份，再校验窗口范围和资产／pair 哈希，最后读取物理及视频。已有记录可按映射复用，缺来源或字段时标出缺项。 [Agent 3 的通过条件](../workflow/mobile/contract.md#agent-3-统一验收表) · [既有桌面导出](../../scripts/legacy_examples/vlm/robotwin_r1_duck_dataset.py)

## 下游 episode

A1–3 的 NPZ、CSV 与判定保留为物理执行的来源记录。A5 把同次执行的图像、动作、实测状态、物体和子步接触按时钟打包。7 号和 [Chairbottle](../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md) 各有可读回 HDF5；后者采用物理执行行索引、双臂有效掩码、具名支撑冲量与整段 MP4。[字段表、可下载样本与读回命令](../plan/deepplan/agent5_robotwin_eval.md)

显式归一化场景时，Stage 0 到执行 pair 保留 `spatial_scale_factor` 与 `spatial_geometry_sha256`。外部世界系相机通常来自原始注册；已有匹配几何标识的相机沿用原值。相机文件的源视频 SHA 和世界标识参与校验。R1 关节位置、开口与工具安装继续使用其自身标定。 [尺度对齐计划](../plan/camera_mobile_sim.md#尺度与相机联合对齐)
