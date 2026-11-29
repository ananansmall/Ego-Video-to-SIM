# 456483158 移动操作数据生成管线

以 `456483158.mp4` 的原片帧号和一个米制世界系统一手、点云、仿真场景、活动物体和 R1。先从场景与 EgoFound3R 得到连续的重定向参考，再在抓取和落座窗口做 AGILE 手物微调。冻结配对后，用相同目标比较机器人站位和全位姿 IK。

## 流程图

```mermaid
flowchart TD
    V["原片 456483158.mp4<br/>F0–F299 · 30 fps"]
    E["EgoFound3R<br/>手、相机、点云和动作分段"]
    M["map / scene · RAS 建图与场景标定<br/>源帧、米制重力、桌椅支撑"]
    W["统一场景世界系 W<br/>手、相机、点云、物体和碰撞几何"]
    T["重定向<br/>保留整段位置与朝向，分段平滑自由运动"]
    P["AGILE 观测与 SAM3D 资产<br/>抓取和放置邻域的手物位姿与物体表面"]
    A["局部接触细化<br/>抓持定相对位姿、搬运保持、落座后开爪"]
    B["冻结 pair<br/>同一源帧的指垫目标、开度、物体位姿"]
    I["站位比较与全位姿 IK<br/>底盘、躯干、手臂与关节余量"]
    X["physics · 执行固定计划<br/>物体受重力，每个子步记录接触"]
    R["render · 回放实测轨迹<br/>左原片右四视图、独立右腕相机"]
    Q["check · 样本验收<br/>双指抓持、移动、落座、静置和限位"]
    V --> E
    V --> M --> W
    E -. 跨地图显式配准待接 .-> W
    V --> P
    W --> T --> A
    P --> A --> B
    B --> I --> X --> R
    B --> X
    V --> R
    X --> Q
```

## 统一手、点云、场景与机器人

EgoFound3R 的现有做法可以沿用。`hands/joint_xyz_world.npy` 已在 EgoFound3R 世界系 `E`。`scripts/ef3r_pointcloud.py` 用锚点帧的米制深度和 `camera/K_full.npy` 反投影，再用同帧 `camera/traj_c2w.npy` 把点变到 `E`，并与同帧世界系手关节对照。`scripts/ef3r_to_targets.py` 则把世界系手关节做重力对齐，再用 MANO 腕、拇指尖、食指尖求夹爪目标。这里已经有可复用的**手 ↔ 点云 ↔ 夹爪目标**关系。

**456 的共同坐标系 `W` 采用现有 RAS 场景标定结果**，单位为米，竖直 `+Z`，重力 `-Z`。场景点云与桌面、椅面碰撞几何共享 `scene/calibration.json` 中的变换，支撑面高度和物体最低点均在 `W` 比较。当前回放已用 EgoFound3R 提供手部种子和分段，建图与最终手物包用同帧的 RAS 相机进入 `W`。EgoFound3R 原始世界系 `E` 到 `W` 的显式配准和误差报告，是这一轮统一方案要补的接口。

1. **手与点云共用同帧相机。** 按原片帧号匹配 EgoFound3R 和 RAS 的相机与静态场景观测。拟合一个整段共用的相似变换 `S_W_E`，用静态区域验证尺度、相机重投影、地面法向与桌椅高度。手与点云都使用这一个变换。把配准残差和无效帧保存在标定产物中，供后续判断哪些观测可用。
2. **点云与 Scene 共用场景标定。** 静态点云是观察层。碰撞几何从相同的 `W` 拟合，底盘的可通行区域和物体落座都以场景几何为准。测试时用同一视角叠加点云与碰撞面，检查桌沿、椅面和地面。当前 456 碰撞几何包含地面与桌椅支撑体。
3. **AGILE 的手和物体成对进入 `W`。** 对同一次 AGILE 导出的手关节和物体位姿，按同一源帧使用同一个相机变换和尺度。把物体网格尺度烘焙一次，保持姿态旋转为刚体旋转。在物体局部坐标系保存抓持关系，再按源时间轴重采样。`pair` 的组合校验是 `T_W_G @ T_G_O ≈ T_W_O`。`T_A_B` 表示从 `B` 到 `A`，`O` 为物体系，`G` 为明确标定的夹爪参考系。
4. **手与 R1 通过夹爪接触目标统一。** 从配对包取夹爪位置、接近轴、开合轴和开度。规划和执行验收都使用 R1 的指垫中心 `P` 作为 FK 参考。将 `G` 变到 `P` 时，同步换算物体相对指垫的位姿，保持世界系物体不动。对底盘位姿 `b=(x,y,yaw)` 和躯干、手臂关节 `q`，全位姿目标写成 `T_W_B(b) @ FK_B_P(q) ≈ T_W_P`，同时度量位置和旋转误差。

坐标配准、抓持几何和机器人可达性各有一个可独立测量的结果。先核对 `scene` 的配准，再核对 `pair` 的双指贴合、物体对支撑面的距离和穿透，最后才用 IK 判断机器人能否在这些位置实现接触。已有的变换组合检查和物理验收可作为前后对照。

## Python 文件调用图

下列 `scene_agile/` 指本 README 所在目录。`scripts/` 指 Real2SimGripper 根目录下的脚本目录。方括号内标明已存在的入口或待接的接口。

```text
456483158.mp4（原片 F0–F299，30 fps）
│
├─ 场景支路
│  ├─ scene_agile/run_ras_map.py::main() [map]
│  │    → ReplicateAnyScene/src/vggt_omega_predict.py::vggt_omega_predict()
│  │    → ras_raw.npz（源帧号、相机内外参、深度和点云）
│  └─ scene_agile/build_paired_scene.py::calibrate_scene() [scene]
│       → scene/calibration.json（米制尺度、Z-up、桌椅几何、地图指纹）
│       → scene_static.ply、scene_supports.glb
│
├─ EgoFound3R 手与相机支路
│  ├─ 已有输出 hands/joint_xyz_world.npy、hands/valid.npy
│  │            camera/traj_c2w.npy、camera/K_full.npy、state_labels.json
│  ├─ scripts/ef3r_pointcloud.py::main() [同帧相机反投影，输出 EgoFound3R 点云]
│  └─ scripts/ef3r_to_targets.py::main() [已有 MANO→夹爪参考]
│       → _scratch/cb_svd_retarget.py::svd_gripper_pose()
│       → 使用腕、拇指尖、食指尖得到位置、朝向和开度
│       → 显式 EgoFound3R→RAS 世界系配准 [待接]
│       → 配准后重定向和按动作阶段平滑 [目标接口]
│
├─ 手物资产和当前可复用的中间产物
│  ├─ AGILE/tools/seq/ef3r_to_agile.py::main() [准备 EgoFound3R 手部观测]
│  │    → 与物体遮罩、SAM3D 纹理网格和 FoundationPose 初始位姿配对
│  ├─ scene_agile/refine_agile_in_scene.py::main() [复现历史 AGILE 导出]
│  │    → AGILE/optimization/pipelines/trainer.py::Runner.train()
│  │    → aligned/（同一次优化的 MANO、相机、物体位姿和网格）
│  └─ scene_agile/build_paired_scene.py::main() [seed / pair]
│       → 读同帧相机、场景标定与 aligned/，做物体系插值
│       → 通过 scripts/agile_to_targets.py 复用 svd_gripper_pose()
│       → paired_targets.npz、geometry.json、case_metric.obj、pair_evidence.csv
│       → 当前局部试验复用这个已对齐的重定向包
│
└─ R1 抓放执行链
   ├─ scene_agile/refine_contact_windows.py::main() [局部细化]
   │    → fit_pinch() 选相向网格接触，确定夹爪开度及抓持相对位姿
   │    → ramp() / blend_rotations() 平滑接近、落座和撤手的过渡
   │    → 新 paired_targets.npz（T_world_pad、T_pad_object、T_world_object、grip）
   ├─ scene_agile/replay_paired_scene.py::replay() --plan-only [ik]
   │    → scripts/large_range_track.py::solve_wbc_track()
   │    → scripts/bp14_dual_arm_sim.py::se2_pose() / _gripper_pad_fk()
   │    → ik_plan.npz、ik_frames.csv、ik_metrics.json
   ├─ scene_agile/replay_paired_scene.py::replay() --plan [physics]
   │    → build_scene() 调用 scripts/cb_large_range_sim.py::_build_scene() 加载 R1
   │    → make_rigid_body() 初始化带重力的自由刚体
   │    → scripts/robotwin_r1_duck_grasp.py::step_sim() 推进 PhysX
   │    → measure_contacts() 逐子步记录接触冲量
   │    → exec_trace.npz、verdict.json
   ├─ scene_agile/replay_paired_scene.py::render_trace() [render]
   │    → 回放实测位姿，输出 four_views.mp4、robot_fpv.mp4
   │    → scripts/render_source_and_sim.py::compose() 合成左原片右四视图
   └─ scene_agile/run_pipeline.sh::check_stage() [check]
        → 核验同一份 pair、执行轨迹与验收报告的指纹
        → 检查双指接触、移动、椅面承重和关节限位
```

### 各段交接检查

| 交接 | 传给下一段的数据 | 通过接口检查的条件 |
| --- | --- | --- |
| 建图 → 标定 | `ras_raw.npz` 的 `source_frames`、`w2c`、`K_mean`、`depth` 和 `points` | 32 个地图帧覆盖 20 个 AGILE 锚点，静态点云与桌椅共享场景标定 |
| EgoFound3R → 统一世界系 | 米制手、相机和静态点云，以及同一份显式配准 `S_W_E` | 按原片帧号关联手和相机，用静态锚点验证 `E→W` 的尺度和残差。旧 `ef3r_to_targets.py` 的独立仿真坐标系输出需要经过这项验证才能接入 RAS 场景 |
| 重定向 → 局部细化 | `paired_targets.npz`、同世界系 `geometry.json`、物体网格和纹理 | 整段保留源帧及手部观测。局部细化读取同一物体几何，按抓取、携带、落座和释放窗口处理 |
| 局部细化 → IK | `T_world_pad`、`T_pad_object`、`T_world_object`、`grip` | `T_world_pad @ T_pad_object` 复原世界物体。候选站位共用一个 `package_sha256`，位置和姿态均在 R1 指垫参考系比较 |
| IK → PhysX | `ik_plan.npz` 的源帧、底盘位姿、关节指令及配对包指纹 | 计划覆盖这份配对包的全部 F0–F285。F124–140 或 F216–233 的定站位计划用于诊断，完整物理阶段会检查帧序列是否和整包一致 |
| PhysX → 渲染与验收 | `exec_trace.npz` 的真实位姿、子步、双指/桌面/椅面冲量，和 `verdict.json` | 视频与轨迹同帧。渲染读取已有执行轨迹。样本通过需要实际抓持、搬运和落座证据 |

### 先把局部细化版串到整段物理回放

`contact-full` 从已对齐的输入生成局部细化包，自动修正 F0 桌面支撑，再用同一份冻结包生成完整 IK 计划、物理回放、视频和验收。它默认读取 `paired_refined/`，可用 `CONTACT_INPUT` 指向另一个同源已对齐的输入包。运行目录使用新目录，抓取和落座窗口沿用 456 的原片标注。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile

out=$(mktemp -d "$PWD/local-pair-full.XXXXXX")
bash run_pipeline.sh "$out" contact-full
```

`refine_contact_windows.py::support_pose()` 用同一网格计算桌面和椅面的支撑姿态，检查物体投影是否落在台面轮廓内。F0 将盒子底面平放，预留 0.5 mm 初始间隙，再平滑过渡回后续参考。修正前后数值写入 `refined/contact_refinement.json`。物理场景直接用冻结包的 F0 位姿生成刚体，此后由接触和重力推进。

`ik` 输出整段计划到 `refined_ik/`，`physics` 写到 `refined_replay/`，其中 `physics_frames.csv` 包含每帧双指子步数、离桌双指、桌面和椅面冲量、实测盒底高度以及指垫跟踪误差。`render` 输出 `source_and_sim.mp4` 和 `robot_fpv.mp4`，`check` 核对指纹与验收结论。若视频和执行记录齐全且 `check` 返回 1，说明数据链已完成且样本物理验收未通过。只需复跑某段时可用 `contact`、`ik`、`physics`、`render` 或 `check` 独立执行。

已验证的整段运行位于 `luna-contact-full.NAPNPl/`。F0 参考盒底从低于桌面 17.15 mm 修到高于桌面 0.50 mm，首帧求解后盒底与桌面的偏差约 0.20 mm，已产生桌面支撑。两份视频均为 286 帧、30 fps。物理记录全程为桌面支撑，双指受力、离桌和椅面承重均为零。`check` 返回 1。F75 夹爪参考已经抬到 1.109 m，而盒子仍在起始桌面，后续接触调试应先验证桌上接近和闭爪，再进入抬起段。

## 底盘选位、全位姿 IK 与多解

**现有实现。** `replay_paired_scene.py` 从桌椅旁生成底盘参考，以 `BASE_LEAD_S` 提前跟随，然后复用 `scripts/large_range_track.py::solve_wbc_track` 联合优化底盘 `x, y, yaw`、4 个躯干关节和右臂 6 个关节。它已支持全位置与姿态残差、关节与步长边界、三段躯干俯仰边界、接近限位惩罚、直立偏好和上一帧热启动。本例三段计划限位为 `9° / 11° / 13°`，执行验收限位为 `12° / 16° / 18°`。场景候选站位与整段分支选择按以下顺序接入。

1. **先选能完成一段动作的站位。** 按接近、抓稳、搬运、落座、撤手分段。在桌边和椅边用底盘占地、工作距离与朝向生成少量 `(x,y,yaw)` 候选。每个候选同时检查预抓、抓取、抬起、放置和撤离附近的关键帧，剔除底盘侵入家具、关节贴限位或夹爪不可达的候选。把目标站位变成带时间的底盘参考，给手臂留出到位时间。
2. **再求整段全位姿。** 在站位参考附近让 WBC 联合调整底盘、躯干和手臂。抓取、搬运、落座优先保持接近轴、夹持开合轴和物体相对夹爪关系。把关节范围、躯干俯仰、底盘/关节步长和非预期碰撞作为可行条件。预期的指垫–物体接触和落座支撑按阶段检查。现有求解器有可选的末端/肘避障项，完整底盘、全臂与持物避碰仍需接入候选筛选和轨迹验收。
3. **多解时按整段选连续分支。** 在关键帧试少量可行底盘和肘腕构型，段内用上一帧解热启动。先淘汰超限、碰撞和接触误差超容差的解，再按整段位置/角度误差、最小关节余量、躯干直立程度、底盘行程和关节连续性排序。优先保持同一肘腕分支，确需换支时检查过渡帧和夹持状态。
4. **全姿态无解时按顺序定位。** 先看目标手物几何是否通过 `pair`，再换底盘站位或肘腕分支，必要时给底盘提前量和过渡时间。接近、撤手阶段可在任务容差内放宽姿态。抓持和落座阶段仅允许由物体对称性、夹爪接触几何和避碰共同验证的等价姿态。仍不可行时记录首个失败源帧、阶段、位置/旋转误差、最小关节余量和触发的约束，用于下一次调试。

**逐步测试。** 先冻结 `pair` 输入，用同一手物包比较底盘参考与 IK 候选。`ik_metrics.json` 继续记录整段误差和限位，同时补关键阶段的最大误差、候选淘汰原因和选中分支。选定后把 `ik_plan.npz` 交给 `physics`，用实际双指受力、离桌搬运、释放后椅面承重验证。当前 456 改后数据的 IK p95 为 105.2 mm / 45.9°，物理记录为 0 帧双指接触，仍是检验流程用的失败样例。

## 输入和阶段产物

下面保留原有分阶段命令，用来复现整段 AGILE 优化的历史配对输入。局部接触试验从已对齐的重定向包起跑，命令见后文。

| 阶段 | 读取 | 写入运行目录 | 单步检查 |
| --- | --- | --- | --- |
| `preflight` | 原片、项目副本、AGILE 种子与遮罩、分段标签 | 打印源视频 SHA-256 | 两份视频逐字节相同，预处理入口存在 |
| `map` | 原片、ReplicateAnyScene、VGGT-Omega 权重 | `ras_raw.npz`、`ras_raw.ply` | 32 个采样源帧，包含当前 AGILE 的 20 个观测帧。深度和相机以同一帧号索引 |
| `scene` | `ras_raw.npz`、手与物体遮罩 | `scene/calibration.json`、`scene_static.ply`、`scene_static.npz`、`scene_supports.glb` | 支撑面高度满足地面 < 椅面 < 桌面，检查法向与拟合残差。0.78 m 桌高为本例尺度锚点 |
| `seed` | 生成场景、原始 AGILE `opt_ef3r/aligned`、动作分段 | `baseline/geometry.json`、`paired_targets.npz`、`pair_evidence.csv`、带纹理物体 | 记录原始手物距离和支撑偏差，并给联合细化提供同一米制初始化 |
| `agile` | 地图、初始手物包、预处理观测、DINO 权重 | `agile_ras/scene_input.json` 和 `agile_ras/aligned/` | 源帧、建图内参和深度可核对。静止段校准支撑，接触段查看 AGILE 遮挡接触与相对位姿损失 |
| `pair` | 场景、AGILE 最终同一次导出的 MANO、物体位姿和纹理 | `refined/` 内的 `paired_targets.npz`、`geometry.json`、`pair_evidence.csv`、`case_metric.obj`、MTL、PNG | 在物体系重采样到 F0–F285。检查 `T_world_gripper @ T_gripper_object == T_world_object`，同时检查指尖距离与支撑偏差 |
| `ik` | `baseline/` 或 `refined/` | `<版本>_ik/ik_plan.npz`、`ik_metrics.json` | 单独看位置/姿态 p95、三段躯干计划峰值和底盘提前量。计划保存源帧号、关节索引和配对包指纹 |
| `physics` | 同一配对包和保存的 IK 计划 | `<版本>_replay/exec_trace.npz`、`verdict.json` | 从 AGILE 位姿初始化物体一次。核对 4 ms 子步、真实双指受力、移动、释放前椅面接触及释放后承重 |
| `render` | 原片、配对包和实测执行轨迹 | `source_and_sim.mp4`、`four_views.mp4`、`robot_fpv.mp4` | 渲染只回放已记录位姿。左原片右仿真，独立右腕相机。当前两版为 286 帧、30 fps |
| `check` | 配对包、`exec_trace.npz`、`verdict.json` | 打印验收及退出码 | 核验配对包和执行轨迹指纹。通过返回 0，样本未通过返回 1 |

原片位于 `/cto_studio/linzhengan/3d_ws/456483158.mp4`。项目视频副本在 `examples/456483158.mp4`。当前 AGILE 预处理来自 `/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/seq_ef3r/`，种子是同目录的 `runs/opt_ef3r/aligned/`。动作分段使用 `/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158/state_labels.json`。`preflight` 从这些已完成产物开始。重新从原片生成遮罩、MANO 和 SAM3D 资产仍由上游 AGILE 工具负责。

上游资产的调用关系也要一起保留。

- 手部由 EgoFound3R 提供。AGILE 的 `tools/seq/ef3r_to_agile.py` 取右手槽 `1`，将 30 fps 原片按 3 倍步长采样到 100 帧，导出 `seq_ef3r/wilor/`、`hand_processed/` 和手部遮罩。
- 物体通过 SAM3 遮罩、SAM3D 纹理网格和 FoundationPose 初始位姿进入 `seq/object_pose/`，由 `seq_ef3r/` 引用。上游资产生成入口为 AGILE 的 `run_sequence.sh`，使用该采集的内参、物体提示点和抽帧配置。
- 当前 456 分段来自上述 EgoFound3R 输出。原始 AGILE 优化读取预处理观测，输出 `opt_ef3r/aligned/` 供 `seed` 使用。

碰撞场景包含从原片拟合的桌面和椅面、仿真地面和小盒凸包。静态点云是环境核对层。当前观察的是右手，AGILE 观测止于 F285，剩余源帧不计入手物回放。

## 在 dgx56 一步步跑

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile

out="$PWD/stage_run_456"
export RAS_ROOT=/tmp/ee17-ras.DMqO0l/ReplicateAnyScene
# 执行 map 和 agile 时，按 dgx56 的当前资源指定 CUDA_VISIBLE_DEVICES。
bash run_pipeline.sh "$out" preflight
bash run_pipeline.sh "$out" map
bash run_pipeline.sh "$out" scene
bash run_pipeline.sh "$out" seed
bash run_pipeline.sh "$out" agile
bash run_pipeline.sh "$out" pair
bash run_pipeline.sh "$out" ik refined
bash run_pipeline.sh "$out" physics refined
bash run_pipeline.sh "$out" render refined
bash run_pipeline.sh "$out" check refined
```

ReplicateAnyScene 来自 Ego-centric-Video-to-Simulation 提交 `88405f964e1ae89b81b8a79977dcb16c623a5f14`。临时检出目录失效时，将 `RAS_ROOT` 指向该提交的 `ReplicateAnyScene` 目录。权重和 Conda 环境默认路径写在入口中，可用 `VGGT_CHECKPOINT`、`DINO_MODEL_PATH`、`AGILE_ROOT` 和 `CONDA_ENVS` 覆盖。

### 用现有结果起跑

下面从同一原片已完成的建图和 AGILE 导出开始，适合第一次核对阶段接口。每条命令只执行当前阶段。

```bash
out="$PWD/stage_reuse_456"
mkdir -p "$out"
ln -s "$PWD/ras_raw.npz" "$out/ras_raw.npz"

bash run_pipeline.sh "$out" scene
AGILE_ALIGNED="$PWD/agile_ras_pair_final/aligned" bash run_pipeline.sh "$out" pair
bash run_pipeline.sh "$out" ik refined
bash run_pipeline.sh "$out" physics refined
bash run_pipeline.sh "$out" render refined
bash run_pipeline.sh "$out" check refined
```

对照组先跑 `seed`，随后把最后四条命令的 `refined` 换成 `baseline`。底盘提前量可在 `ik` 阶段用 `BASE_LEAD_S=.35` 设置，单位为秒。只改相机可重跑 `render`，只改底盘或 IK 参数从 `ik` 重跑。重跑建图后，从 `scene` 向后更新，旧场景的地图指纹会被拒绝。

## 验收顺序

1. 先看 `scene/calibration.json` 的高度、法向和残差，并用点云及支撑 GLB 核对真实桌椅位置。
2. 再看 `refined/pair_evidence.csv` 的拇指和食指距离，以及原始抓取/放置参考高度。变换可重组只证明坐标链一致，接触是否成立要看距离和穿透。
3. 对照 `ik_metrics.json` 和实际末端误差，将目标几何偏差与控制跟踪偏差区分开。看 `exec_trace.npz` 的双指、桌面、椅面、地面冲量及实际位姿。
4. 最后确认搬运时离桌且双指受力、释放前接触椅面、末尾连续 15 帧只有椅面承重，并检查末尾漂移、躯干限位和落座误差。`check` 读取同一次物理执行的验收。

历史 456 成对细化版在 `paired_refined/` 和 `paired_refined_replay/`。搬运段只有 3/66 帧的两个指尖同时距物体表面不超过 10 mm，物理回放没有双指受力或椅面承重，预期 `check` 返回 1。用这一已知结果检查阶段之间的数据传递，再逐项改进抓持和落座。

## F133 局部接触试验与桌面参考

同一原片的桌面抓放参考仍在 `../final300_stowed/`。它以场景支撑面和少量任务空间关键姿态构造接近、夹稳、抬起、转运、落座和撤手，段间平滑。`events.json` 记录 F83 双指受力、F108 离桌、F220 首次椅面承重、F231 开爪、F238 起仅椅面承重约 2.07 s。这个顺序可以用作新管线的验收参考。

Luna 在历史 `paired_refined` 的逐帧几何中找到 F121–126 的双指接近，首次掉出 10 mm 范围为 F127。F133 为 31.5 / 39.6 mm，F135 原始 AGILE 锚点已达 39.9 / 53.4 mm。原始观测保存在新包的 `input_pair_evidence.csv`。

`refine_contact_windows.py` 在重定向之后使用 AGILE 已导出的手物对与 SAM3D 网格。F124 取近接触观测，在网格上选一对相向接触面并换算 R1 开度。抓持相对位姿在搬运期间随物体传播。局部平滑过渡从 F108 开始。放置段从 F210 调整参考物体朝向和底面高度，F220 达到椅面参考，F230 后开爪并撤手。原始 MANO 关节完整保存，优化后供 IK 使用的指垫目标单列为 `T_world_pad`。这次接触试验从已对齐的 `paired_refined` 起跑，采用 AGILE 输出的局部几何微调，未调用整段优化器。显式的 EgoFound3R 到 RAS 配准仍在上游待接。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/embodiedgen/bin/python"
run=$(mktemp -d "$PWD/contact-check.XXXXXX")
"$py" refine_contact_windows.py paired_refined "$run/pair" \
    --grasp 108 124 --seat 210 220 225 --release 230 242
"$py" replay_paired_scene.py "$run/pair" "$run/ik_west" --plan-only \
    --source-window 124 140 --base-station -0.52 0.91 -90
"$py" replay_paired_scene.py "$run/pair" "$run/ik_east" --plan-only \
    --source-window 124 140 --base-station 0.57 0.95 90
"$py" replay_paired_scene.py "$run/pair" "$run/ik_southeast" --plan-only \
    --source-window 124 140 --base-station 0.56 0.69 47
"$py" replay_paired_scene.py "$run/pair" "$run/ik_seat_west" --plan-only \
    --source-window 216 233 --base-station -0.48 1.21 -90
```

`ik_frames.csv` 每行包含原片帧号、末端位置和姿态误差、底盘位姿、三段躯干俯仰、全部求解关节角与限位余量。本次结果保存在 `luna-contact.oMk2yQ/`。F133 的目标指垫面距网格约 0.25 mm，指垫中心较原重定向移动 66.1 mm。落座参考盒底贴合椅面，指垫碰撞盒预留 2 mm。三个抬起站位均无关节超限，东南站位在 F124–140 的整段位置和姿态 p95 最低，为 27.62 mm / 14.33°。这些数据用于几何与运动学比较，接触力和稳定落座仍以 PhysX 验收为准。

## 456 移动抓取的姿态验收

`../replay_mobile_grasp.py` 的 `verdict.json` 检查动态夹持、随底盘移动、椅面承重后开爪、释放后稳定和碰撞。`pass` 表示这次动作在仿真中完成。新增加的 `../grasp_pose_audit.py` 进一步核对夹取姿态，以 `grasp_pose_acceptance_pass` 作为这项联合验收的结果。

1. 原片 F75–95 有效右手观测通过场景标定旋转进入同一世界系。用腕到拇指/食指中点估计有向的接近轴，用双指连线估计无向的开合轴。记录源参考方向、方向离散度及测试容差。
2. 在夹住但尚未离桌的执行帧，取物理回放记录的指垫旋转，逐帧比较接近轴和开合轴。当前诊断采用参考离散度 p95 加 10° 的重建余量。10° 是这次测试设置，尚未通过传感器标定。
3. 按物体局部坐标记录两指接触点，检查同一物理子步是否压在盒子的相向两面。当前测试要求连续至少 3 帧双指夹持、至少 95% 的离桌前双指子步归到相向面，并检查躯干三段执行限位。
4. 从离桌到椅面首次承重，每帧都要有同子步双指受力，确认椅面承重后才开爪。姿态和接触证据与物理抓放结果同时合格才通过。若源参考姿态在 R1 上会与桌面相交，先用夹爪几何找保持源接近侧和可夹表面的最近可行姿态，显式报告改动量，再重跑同一场景。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
py="$HOME/miniconda3/envs/embodiedgen/bin/python"
out=$(mktemp -d "$PWD/examples/456483158-mobile-grasp/pose-check.XXXXXX")
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" \
  examples/456483158-mobile-grasp/replay_mobile_grasp.py "$out" --render
"$py" examples/456483158-mobile-grasp/grasp_pose_audit.py "$out" \
  --reference-window 75 95 --reference-margin-deg 10 --torso-limit-deg 20 20 20
```

逐帧读 `grasp_pose_frames.csv`，汇总读 `grasp_pose_verdict.json`。原片参考和物理结果来自同一 456 场景。本测试的相向面分类对应现有盒子碰撞代理。

本次实测目录 `../pose-audit.ZRfBAJ/`。原片 F75–95 有 21 个有效手部观测。原来的近垂直抓取，其实际接近轴和开合轴误差 p95 为 120.41° 和 29.94°。东侧水平接近的试验为 38.46° 和 29.35°，开合轴偏差仍然存在。两组都有相向面双指受力，姿态联合验收均未通过。侧向试验的躯干执行超出本轮 20° 限位，且 F240 才有椅面承重，晚于开爪。


## 456 盒子局部夹持与底盘站位复查

`../replay_mobile_grasp.py --object-grasp --render` 使用 EgoFound3R 右手、物体横向主轴和场景点云，桌椅使用碰撞代理，活动盒使用 SAM3D 纹理。它在盒子局部系选择相向侧面、进爪方向与指垫净空，分别筛桌边和椅边站位并探测关键帧的家具碰撞。底盘站位之后仍按预定路线执行，臂与三段躯干在固定底盘路径上求解。冻结 AGILE 配对包的执行入口仍是本目录的 `replay_paired_scene.py`。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
example=examples/456483158-mobile-grasp
out=$(mktemp -d "$example/object-grasp.XXXXXX")
py=$HOME/miniconda3/envs/embodiedgen/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" "$example/replay_mobile_grasp.py" "$out" --object-grasp --render
"$py" scripts/render_source_and_sim.py --source examples/456483158.mp4 --sim "$out/four_views.mp4" --out "$out/source_and_sim.mp4" --panels "Front | physics" "Side | physics" "R1 right wrist | physics" "Overhead | physics + point cloud"
"$py" "$example/grasp_pose_audit.py" "$out" --reference-window 75 95 --reference-margin-deg 10 --torso-limit-deg 20 20 20
```

`object-grasp.WMKGQN/` 的回放为 F0–F299、30 fps。F83 首次双指接触，F110 首次离桌双指接触，37 帧离桌双指随底盘移动，三段躯干峰值 18.01° / 19.24° / 19.34°，家具碰撞为零。F230 盒底仍高于椅面约 19.4 mm，椅面无冲量，释放门控保持闭爪。F110 后每帧都检测到双指接触，但盒子中心在指垫坐标系中的峰值漂移为 25.60 mm。抓取窗口实际进爪误差 p95 25.78°，开合轴误差 p95 17.90°，闭爪至离桌前选定相向侧面仅占双指子步的 34.67%。验收返回 1。

`scripts/scan_base.py` 的桌面固定抓取用整段物理回放比较基座。可沿用其基座候选的复测方式及 `robotwin_r1_duck_grasp.py::ik_closed_loop()` 的实测指垫误差回查。移动抓取已有 `scripts/large_range_track.py::solve_wbc_track()` 联合求解底盘 `x/y/yaw`、躯干与臂，并约束关节裕量和连续性。接入时应冻结同一份物体系夹持目标，先比较两端可达工作位，再把选中的工作位作为全身 IK 的参考。完整执行仍需测底盘和全臂对家具的净空，并独立验收双指保持和落座。

本次还在独立目录重跑了 `pickplace_7` 和 `pot_carry` 的现成目标。两者底盘分别移动 1.254 m、8.523 m，物体均未进入动态交接，抬升均为 0。原始输出位于 `examples/pickplace7-luna.U6eRjV/` 与 `examples/potcarry-luna.qt1ljB/`。

同目标 IK 对照位于 `wbc-yaw-verified.cwy2kvee/`。F65–109 抓取窗口的 p95 位置/角度误差为固定底盘 8.39 mm / 13.84°、宽范围 WBC 54.28 mm / 18.07°、站位邻域 WBC 7.63 mm / 6.97°。F195–229 落座窗口分别为 8.48 mm / 23.45°、84.73 mm / 20.20°、25.03 mm / 18.12°。邻域 WBC 两段均有贴近机械限位的关节。每段选三个姿态对桌面、椅面做静态 PhysX 探针，未测到碰撞。该对照只验证离线 IK 和抽样碰撞，未做持物与落座物理。


## 固定抓取实测后再规划移动与落座

`replay_mobile_grasp.py --fixed-pick X Y YAW JAW_YAW TILT PRELOAD_MM` 将底盘固定在候选工作位，运行 F0–F125 的 PhysX 接近、夹持和抬升。参数分别是相对桌边锚点的平移（米）、世界朝向（度）、开合轴相对选定面的偏角（度）、进爪倾角（度）以及单指预压距离（毫米）。用实际受力方向和盒子局部接触位置验证双指是否作用在同一对相向面，记录净空、滑移及躯干。选取 `verdict.json` 中固定抓取通过的候选。

`--pickup-trace` 读取通过试抓的实际盒子和指垫位姿，并反算不同候选落座姿态所需的椅边指垫位置。椅边候选通过相同机器人模型的 IK、关键帧 PhysX 碰撞检查和名义指尖净空排序。F126–F168 使用 `scripts/large_range_track.py::solve_wbc_track()`，从固定试抓的最后一帧接入并继续限制三段躯干、底盘速度和关节步长。物理执行以 PhysX 的平面 x/y/yaw 关节驱动底盘，支撑接触能感知机器人速度。盒子保持自由刚体。椅面连续三帧承重、双指仍抓住且无机器人家具碰撞时，释放门控才允许开爪。落座末段按实测盒底到椅面的间隙和全开指尖净空逐步下放。开爪以当前实测开度为起点，并小幅抬起指尖避免擦椅面。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
example=examples/456483158-mobile-grasp
py=$HOME/miniconda3/envs/embodiedgen/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pick=$(mktemp -d "$example/fixed-pick.XXXXXX")
"$py" "$example/replay_mobile_grasp.py" "$pick" --fixed-pick .32 -.155 -180 0 4 4
out=$(mktemp -d "$example/staged-grasp.XXXXXX")
"$py" "$example/replay_mobile_grasp.py" "$out" --pickup-trace "$pick" --render
"$py" scripts/render_source_and_sim.py --source examples/456483158.mp4 --sim "$out/four_views.mp4" --out "$out/source_and_sim.mp4" --panels "Front | physics" "Side | physics" "R1 right wrist | physics" "Overhead | physics + point cloud"
"$py" "$example/grasp_pose_audit.py" "$out" --reference-window 75 95 --reference-margin-deg 10 --torso-limit-deg 20 20 20
```

`grasp_pose_frames.csv` 按原片帧记录双指子步、盒子在指垫系内的平移和转动、实际底盘运动时的搬运、椅面竖直冲量和两指开度。`grasp_pose_verdict.json` 分别记录物理抓放验收和包含源姿态在内的验收。

`staged-grasp.TGl7L5/` 为当前完整验证。F87 双指接触，F112 离桌，65 帧随底盘搬运，夹内峰值平移 0.058 mm、转动 0.128°。F260–F262 双指保持、无家具碰撞且椅面竖直冲量连续超过阈值，F263 实测开爪，椅面独立承重 1.236 s。末 15 帧漂移低于 0.01 mm，落点 XY 误差 14.98 mm。整段仍有 37 帧机器人家具碰撞，原片进爪轴和开合轴 p95 误差 31.01°、21.45°，联合验收失败。两份输出视频经解码为 300 帧、30 fps。第二样本保留到联合验收通过后复测。


## 456 重定向轨迹进入实际回放

`contact-full` 从 `paired_refined/paired_targets.npz` 读取原有 MANO 三点 SVD 的夹爪位姿和开度。通过 R1 的 `PAD_FWD` 换算到指垫 FK 参考系。未做接触修正的帧在写包和读包时逐元素检查位置、旋转及开度，均与重定向一致。物理回放将原始重定向、修正后的指垫目标和实测指垫一起写入 `retarget_frames.csv`。

原片 F70 已夹住小盒，F85 已离桌。F124 的 AGILE 相向面观测只用于确定盒子局部接触几何。F42–70 平滑接入抓取姿态，盒子在初始桌面支撑到 F78。搬运的中间位置和旋转来自 SVD 指垫轨迹，端点以桌面抓持和椅面落座标定，并用同一物体系夹持变换生成物体参考。靠椅面的局部姿态和开爪过渡保留。真实盒子在 PhysX 中只初始化一次。WBC 的底盘参考限速与其逐轴步长边界一致，手部目标仍保留原时间轴。

`paired_refined` 的 AGILE 观测覆盖 F0–F285，因此当前回放和视频范围是这 286 帧。前 F0–F42 是没有接触修正的对照窗口。F70 使用的是从后续可靠帧转入盒子局部系的接触几何，坐标由校准桌面定锚。

`retarget-full.XmPsVi/` 用原有的位姿清理内核处理搬运段的 SVD 跳变。F128 的原始单帧旋转约 104°，F118–F130 段处理后最大步长为 4°。F0–F42 实测 p95 20.89 mm / 1.03° / 0.562 mm，三项分别为位置、姿态、单指开度误差。F71–F216 连续双指，F80 首次双指离桌，122 帧离开支撑面并随底盘搬运。F217 先失夹、F218 后出现椅面承重，静置 1.868 s，目标 XY 偏差 96.86 mm，机器人家具接触 56 帧，联合验收失败。


## 456 原片场景、单段底盘运动和承重释放

本轮从 `retarget-full.XmPsVi` 冻结 F0–F149 的手部目标及 F0–F90 的底盘/关节指令。实测指垫复跑到 F90 的最大差为 0。F91–F180 采用同一条五次曲线同步规划底盘平移和朝向，到位后保持椅边站位。用 F195–F209 的实测夹持变换推算落座指垫，静态筛选可达与净空，并按实测盒底距离下放。椅面连续三帧承重、双指仍夹住且机器人无家具碰撞时才开爪。

`video-scene.n8MLeh/video_scene.glb` 是 456 原片同源的 RAS/VGGT-Omega RGB-D 表面网格，移除动态遮罩区域并保留原片纹理。它用于场景渲染，桌椅碰撞继续使用同一标定里的支撑体以保留前段可复现性。该资产不是 ReplicateAnyScene 完整物体级 Stage 3 `final_scene.glb`。视觉网格有缺面。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
out=$(mktemp -d "$PWD/finish-full.XXXXXX")
VIDEO_SCENE_ASSET="$PWD/video-scene.n8MLeh" bash run_pipeline.sh "$out" finish
```

Luna 的完整复跑位于 `finish-full.qHL9Je/`。F217 双指仍有 8 个接触子步。F241–F243 实测椅面竖直承重，F244 实测开爪，F244–F299 独立椅面承重 1.868 秒，末 15 帧位置无漂移、落点 XY 误差 4.91 mm。到位后的最大跟踪偏差 1.46 mm / 0.055°，底盘转向 36.55°。F286–F299 从 EgoFound3R 同帧相机坐标补接到标定后的 RAS，F285 定锚，14 个源帧指令均实际执行。两份视频 F0–F299、30 fps，原有 `robotwin_r1_duck_dataset.write_hdf5()` 输出含 4 路相机、实测关节、物体、接触及时间轴的 300 帧 HDF5。因保留前段的 10 帧家具接触和躯干超限，数据标为 `episode_diagnostic.hdf5`。

## 456 完整 RAS 场景接入和冻结目标的 IK 修复

在 ReplicateAnyScene 输出目录保留原始 `final_scene.glb`、`extrinsics/<i>.txt` 和 `source_manifest.json`。清单包含 `source_sha256`、`final_scene_sha256`、与外参编号一一对应的 `extrinsic_source_frames`、`support_nodes`（`table`、`chair` 对应 GLB 节点名列表）和 `dynamic_nodes`。动态抓取盒仍使用冻结 AGILE 对应的物体资产。完整场景的桌椅物理三角面与渲染使用同一套注册后的世界坐标。实际需要从物体表面验证落座，仿真接触验收失败时命令仍保留两段视频和逐帧证据。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
out=$(mktemp -d "$PWD/full-scene-run.XXXXXX")
bash run_full_scene.sh "$out" /absolute/path/to/ras-output
```

`run_full_scene.sh "$out" ik-diagnostic` 在上一轮的支撑体上独立验证同一 IK 修复，使用单独输出目录。脚本逐字节比较冻结的 `paired_targets.npz`，沿用底盘计划，只改局部全身 IK。旧场景诊断在 F249 开爪前，F246–F248 同时测到椅面承重和双指夹持，开爪后独立椅面支撑至 F299。10 帧机器人与家具碰撞降为 0，实测躯干峰值为 11.26° / 15.60° / 16.35°，落点平面误差 1.91 mm。两路视频 300 帧、30 fps，原 R1 数据导出写入 `episode_diagnostic.hdf5`，训练标记为假。验收表 `acceptance_frames.csv` 包括逐帧双指接触、椅面竖直冲量、指缝、躯干角度及底盘速度。

RAS 实跑使用原片标定地图和 SAM3/SAM3D。Stage 1 类别从原片标注，确认 table_0、chair_0 和 small black case_0，Stage 3 使用 RAS 的几何投票。原始 final_scene.glb 保留。原片的标定深度支撑面用于校正 GLB 家具位姿，桌面竖直修正 +17.20 mm、椅面 -206.16 mm。注册后的纹理和三角碰撞面共用一次刚体变换，腿部与房间细节受原片视野限制。

完整场景 `full-scene-final.Qx54gh` 先用同一场景的接触日志测量 F73–79 夹持变换，再用实际桌沿和持物外形规划净空。只改全身 IK 解，冻结手部与物体目标、底盘参考、开爪承重门槛保持原样。F242–F244 椅面承重，F245 开爪，F245–F299 持续独立支撑 1.800 s，末 15 帧漂移 0，落点平面误差 0.724 mm。机器人与桌椅碰撞为 0，躯干实测峰值 11.26° / 15.61° / 15.65°。原 R1 HDF5 导出记录四路相机与场景 GLB 哈希。独立的 SimFoundry Application 入口在 dgx56 因缺 `simfoundry` Conda 环境未启动。
