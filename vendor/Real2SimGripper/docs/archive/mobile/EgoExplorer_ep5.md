# EgoExplorer ep5 代码阅读与验收

本页从一段原片追到 R1 物理记录。ep5 的源片是 LeRobot 的 `file-004.mp4`，回放区间为全片 F303–720，共 418 帧。以下帧号均为原片帧。文中“冻结对照”指已有的烘箱物理运行，“当前试验”指在独立目录复核手部轴和接触证据的试验。

## 先从这里读

- 当前代码阅读与验收用本页。版本与产物索引见 [ep5 运行目录](../../../examples/egoexplore/ep5/README.md)。
- 已冻结的物理对照为 F303–720 的烘箱回放。当前 AGILE 接触窗仍处于预检，最近证据在 `replay-oven-agile.support-high/`。
- 项目通用移动抓放流程见 [RAS + R1](15_RAS_R1移动抓放.md)。旧的 EgoExplorer 批处理见 [2026-11-07 mocap 记录](../EgoExplorer_mocap_2026-11-07.md)。

## 1. 整体流程

```text
原片 file-004.mp4 + 相机 / 手套 mocap + 17 区触觉
│
├─ ReplicateAnyScene mainv3 / VGGT 地图
│  → 原片帧索引、相机外参、RGB-D、场景几何
│  → SAM3 + SAM3D 得到本片烧瓶纹理网格，另备同尺度碰撞网格
│  → 地面、烘箱架、门、内壁和黑台面注册到同一世界
│
└─ EgoFound3R
   → 双手 21 关节、相机手部坐标、有效性、补帧和锚点质量
                    ↓
        同源帧号 + 米制尺度 + 重力方向 + 世界坐标
                    ↓
        右手拇指 / 食指 / 腕 → 夹爪位姿与开口参考
                    ↓
        原抓取窗确认瓶颈相向接触和进爪净空
                    ↓
        瓶局部夹持位姿 + 烧瓶轨迹 → 单个 R1 夹爪连续搬运
                    ↓
        AGILE 微调抓取和放置两窗 → 与重定向拼接 → paired_targets.npz
                    ↓
        底盘参考与提前量 → 全身 IK → PhysX 实际跟随
                    ↓
        exec_trace.npz → 逐帧接触 / 落座验收 → 四视图和独立右腕
```

## 2. 按顺序读代码

路径相对于 dgx56 项目根目录。每行的最后一列给出该步骤最该看的数据。

| 顺序 | 入口 | 从哪里读起 |
| --- | --- | --- |
| 1 | [scene_build.py](../../../examples/egoexplore/ep5/replay-next.e5kCas/scene_build.py)、[build_oven_surfaces.py](../../../examples/egoexplore/ep5/replay-oven-agile.high/build_oven_surfaces.py) | 先读场景脚本的注册、支撑面和 `world_shift_xy`。再看 `registered_surface()` 如何用 F380/F394 同源深度补门和内壁。对应证据是 `scene_audit.json`、`scene_load_audit.json` 和碰撞 OBJ。项目的 RAS 入口见 [RAS + R1 移动抓放](15_RAS_R1移动抓放.md)。 |
| 2 | [export_hand_provenance.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/export_hand_provenance.py)、[build_dense_pad_reference.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/build_dense_pad_reference.py) | 追 `hand_metric_valid_full`、`hand_missing_fill_full` 和 `hand_anchor_filter.clips` 到 `hand_provenance.npz`，然后看手侧、源帧和质量如何进入 `frame_mapping_diagnostic.csv`。诊断轨迹复现了来源切换，当前仅供查错。 |
| 3 | [audit_f427_registration.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/audit_f427_registration.py)、[cb_svd_retarget.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/cb_svd_retarget.py) | 读左右来源的坐标变换、训练和留出帧。再读 `svd_gripper_pose()` 的腕关节、拇指尖、食指尖三点定义。夹爪 X 为进爪方向，Y 为开合轴，Z 由叉乘构造。分别看腕位置、指尖相对腕的向量和最终指垫轴，单项位置改善不足以放行。 |
| 4 | [solve_grasp2.py](../../../examples/egoexplore/ep5/replay-next.e5kCas/solve_grasp2.py)、[build_ep5_package.py](../../../examples/egoexplore/ep5/replay-next.e5kCas/build_ep5_package.py)、[audit_v2_neck_geometry.py](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/audit_v2_neck_geometry.py) | 先读 F412 起的触觉和 F450–467 的出炉观测，再看 V2 如何选瓶颈、进爪方向、底盘站位。用同尺度碰撞网格截面检查指垫跨度、相向法线和架板净空。F509 是搬运中的交接观测。 |
| 5 | [audit_f499_f520_contact.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/audit_f499_f520_contact.py)、[build_object_frame_carry.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/build_object_frame_carry.py) | 前者按原片帧对齐触觉、手侧、质量和瓶姿证据。后者只接收经过核对的瓶姿及夹持锚，输出 `T_world_pad = T_world_object @ T_object_pad` 和恒定夹持开口。人手交接在证据表里保留。 |
| 6 | [refine_agile_in_scene.py](../../../examples/456483158-mobile-grasp/scene_agile/refine_agile_in_scene.py)、[refine_contact_windows.py](../../../examples/456483158-mobile-grasp/scene_agile/refine_contact_windows.py)、[check_contact_package.py](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/check_contact_package.py) | 前两份是 456 的现有实现，重点复用原生 AGILE、`fit_pinch()`、`support_pose()` 和旋转插值。ep5 需要显式的源帧映射，456 入口内部有 `frame_id * 3` 且原接触权重覆盖搬运。ep5 按抓取、放置两窗写实际修正与权重，单独验收窗外。 |
| 7 | [replay_paired_scene.py](../../../examples/egoexplore/ep5/replay-oven-agile.high/replay_paired_scene.py)、[review_full_scene.py](../../../examples/egoexplore/ep5/replay-oven-agile.high/review_full_scene.py) | 从 `replay()` 的包、场景和全身 IK 检查进入物理循环。重点追 `measure_contacts()`、`chair_vertical`、`chair_threshold` 和 `release_ok`，再看实际指距和落座指标。代码中的 `table` 是烘箱架，`chair` 是黑台面。 |
| 8 | [render_trace.py](../../../examples/egoexplore/ep5/replay-oven-agile.high/visual_review/render_trace.py)、[render_source_and_sim.py](../../../scripts/render_source_and_sim.py) | 两版输出读同一份物理轨迹。四视图是 PhysX 渲染，左原片按 F303 至 F721 左闭右开截取，独立右腕来自机器人相机。确认 `artifact_verification.json` 的帧数、帧率和轨迹哈希。 |

## 3. 交接给 R1 的数据

- `src_frames` 和 `video_fps` 保存原片时钟。EgoFound3R 的时序估计、补帧和 mocap 缺帧插值各有独立来源字段。接触锚用原片、触觉、已注册物体和可靠手部观测交叉核对。
- `T_world_pad_retarget` 和 `grip_retarget` 是批准的重定向参考。 `T_world_pad` 和 `grip` 是最终执行目标。抓取和放置两窗之外，以及两窗边界，权重为零，位姿和开口逐元素等于参考。
- `T_world_pad @ T_pad_object == T_world_object`。新包里的刚体变换都要有末行 `[0, 0, 0, 1]`。冻结 V2 的 `T_world_object` 末行历史上为零，回放读取位姿的前三行。几何审计只在内存副本修正末行；冻结包仍作原样复现。
- `base_reference_se2` 是底盘世界坐标 X、Y 和偏航。IK 输出计划误差，实际 PhysX 轨迹另报指垫跟随误差、接触和滑移。验收以实际执行记录为准。

## 4. 如何逐帧验收

| 位置 | 看什么 |
| --- | --- |
| F427 前后 | 同侧右手留出帧的拇指、食指、开合轴和进爪轴误差；源切换前后的位姿、开口增量。F427 本身是诊断点。 |
| 原抓取窗约 F412–456 | 触觉与原片的时间对齐、瓶颈相向面、实际双指接触、架板和门的净空、瓶底何时离架。 |
| F499–520 | 同一只 R1 夹爪保持闭合。逐帧用 `inv(actual_pad) @ actual_object` 测相对平移和转角，并与冻结对照比较。 |
| 放置和开爪 | 台面垂直冲量连续三帧达到承重阈值，随后实际指距才增大。开爪后检查独立支撑、末段漂移和落点 XY。 |
| 视频 | 左原片右四视图与独立右腕都覆盖 418 帧。首尾源帧、帧率、渲染所用 trace 哈希一致。 |

## 5. 手指轴与原始抓取历史检查

- [F427 轴向诊断](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/f427_axis_semantics.json) 分开测腕位置和腕相对手指向量。训练集最优映射保留五指对应及指节顺序。局部旋转后的留出指垫误差 P95 为 57.73 mm／85.74°，全位姿预检未通过。
- [冻结 V2 瓶颈几何](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/v2_neck_geometry.json) 显示 F426 候选接触截面宽 26.85 mm，两侧法线沿外向开合轴的点积为 0.938／0.940。冻结 PhysX 对照在 F499–520 的 22 帧都有双指接触，瓶相对夹爪的最大位移 1.57 mm、转角 1.26°。
- [源片回投](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/frozen_grasp_source_backprojection.jpg) 显示 F447–450 的冻结 V2 瓶姿低于原片可见烧瓶。F450 右手拇指和食指估计到 V2 网格最近顶点为 126／154 mm，混合了瓶姿和手部估计误差。应以同源支撑面、瓶姿和触觉确认真实接触位置。
- [F447／F450 触觉与几何核对](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/source_grasp_geometry_diagnostic.json) 记录了原片确切帧号。两帧的右手拇指、中指和掌侧有触觉信号，食指区无信号，尚不能把拇指和食指设为一对已证实的原片接触。
- [F460／F467 同帧瓶姿回投](../../../examples/egoexplore/ep5/replay-oven-agile.axis-high/extraction_F460_F467_source_fit.jpg) 使用可见提取帧的同尺度瓶姿。右手估计拇指到瓶网格最近顶点约 25／23 mm，食指约 16／12 mm。两帧晚于初次抓取，最近顶点距离不能确认相向夹持。
- 该轮 F427 全位姿门槛未通过，运行止于预检。现有四视图和右腕仍属于冻结对照。

## 6. 起始支撑复核与长序列验收

- 用相同注册和固定尺度烧瓶网格重拟合 [F447、F450、F455 可见瓶体](../../../examples/egoexplore/ep5/replay-oven-agile.support-high/visible_flask_447_455.json)。最佳可见区域 IoU 为 0.901、0.934、0.939，瓶底约为 1.291、1.300、1.283 m。拟合保留了被手遮住的颈部和底部不确定性。
- [同坐标深度对照](../../../examples/egoexplore/ep5/replay-oven-agile.support-high/intermediate_surface_clearance.json) 检查了低层架板、约 1.22 m 点层和约 1.385 m 上层。所有 IoU ≥0.85 的候选距约 1.22 m 点层约 55–96 mm，距实测低架板至少约 154 mm。F447 的最佳瓶姿距上方约 1.385 m 平面约 1.8 mm，需视作可能的净空约束。原片较早的玻璃件与架板掩膜相互混叠，未确认抬起之前的同一烧瓶与支撑接触。该轮未生成新的瓶系抓姿、AGILE 包或物理视频。
- [统一轨迹回归](../../../examples/egoexplore/ep5/replay-oven-agile.support-high/trace_regressions.json) 用同一检查器复核 5 份实测轨迹。456 和 7 号通过，无支撑反例全程未开爪，7 号续跑在末 15 帧漂移 11.28 mm。冻结 ep5 搬运相对滑移 1.51 mm，F597–599 承重，F600 实测开爪，F608–618 撤手再碰瓶，F619 起才持续独立支撑。自开爪最大位移 18.47 mm，末 15 帧漂移 0 mm。旧通过报告只覆盖稳定尾段，对撤手再接触的验收为失败。
- 事件表驱动的长序列验收见 [通用移动抓放流程](15_RAS_R1移动抓放.md)。[1,254 帧检查器合成试验](../../../examples/egoexplore/ep5/replay-oven-agile.support-high/long_trace_verifier_smoke.json) 验证三次放置分别给出通过／失败／通过。真实长片多次抓放的连续 PhysX 验收仍待完成。

## 7. dgx56 复现入口

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
ep=examples/egoexplore/ep5
py=/tmp/embodiedgen-local/bin/python
"$py" "$ep/replay-oven-agile.axis-high/audit_v2_neck_geometry.py" \
  "$ep/replay-next.e5kCas/refined" \
  "$ep/replay-oven-agile.high/physics_oven/exec_trace.npz" \
  "$ep/replay-oven-agile.axis-high/v2_neck_geometry.json"
```

原始补帧与接触的复现命令见 [补帧试验说明](../../../examples/egoexplore/ep5/replay-oven-agile.fill-high/README.md)。冻结运行的历史命令见 [V2 运行说明](../../../examples/egoexplore/ep5/replay-next.e5kCas/RUN_COMMANDS.md)。可执行的新 pair 必须先过两窗检查，然后依次调用回放入口的 `--plan-only`、`--plan`、`--render-trace`。通过后才使用 `render_source_and_sim.py --source-start-frame 303 --source-stop-frame 721` 合成原片。

## 8. 撤手回归与原片抓取支路状态(2026-11-14)

- **撤手再接触已修复并回归通过**。冻结 oven 对照复核发现 F608–618 闭爪压倾瓶顶
  (blend 窗不覆盖 gripper_target,落回计划闭合值 0.0153,推瓶 18.5 mm,自开爪独立
  支撑仅 0.268 s)。隔离对照复现后,同一规则修复:**授权后夹爪目标钳制在开爪值
  (0.045),不再落回计划闭合值**,应用于共享/oven/隔离三份 replayer。修复后重跑
  F303–720(冻结输入):再接触帧 **[]**,自开爪独立支撑 **4.036 s**,末 15 帧漂移
  0.0 mm,审计 **pass**。证据:`replay-next.CsZ7f1/frozen_trace_audit.json`、
  `withdraw-fix.WS7zy7/{event_audit_repro.json, event_audit_fixed.json, physics_iso/,
  physics_fixed/, DELIVERY.md}`。456 与 7 号在统一轨迹回归中正向通过
  (`trace_regressions.json`);V2 冻结包(e5kCas)同规则重跑在
  `withdraw-fix.WS7zy7/physics_e5kcas_fixed/`。
- **原片抓取支路 BLOCKED**(replay-next.CsZ7f1/T1_blocked_original_grasp.md)。
  F447/450/455 可见瓶体拟合(IoU 0.901/0.934/0.939,瓶底 ~1.29 m)高于全部支撑候选
  (实测下层架板 +154–187 mm、~1.22 m 点层 +55–96 mm、~1.385 m 上层为净空);本轮新增
  触觉首触高度探针(touch_height.json):左 F402 / 右 F412 首触掌心 z 1.38–1.44 m,
  与烘箱内腔结构重合而非瓶在任一候选支撑上的高度——触觉亦无法钉住初始支撑。
  F447 前无瓶掩膜,玻璃/架板掩膜混叠。按判据不采用同一瓶系抓姿跨 F499–520,
  AGILE 两窗接入暂缓;F427 轴向失败继续作为输入质量证据。
- **长片候选筛选完成**(ep4-candidates/T3_candidates.md):18 集扫描,caption 抓/放
  动词挖掘 + 帧级抽验。首选 **ep4(file-003.mp4,3109 帧)**:同一圆底烧瓶台站提起
  (F390-420)→ 穿房搬运(头部位移 3.62 m)→ 旋蒸站安装,另有小玻璃容器二次循环;
  VGGT-Omega 地图已建(`ep4/ras-ep4.1BaO9z/ras_map/ras_raw.npz`,41 帧),mainv3 因
  Lustre 停滞中断待重启;事件表草案与回放器多事件改造点已列入 T3_candidates.md。
