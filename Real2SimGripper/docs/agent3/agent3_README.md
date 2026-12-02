# Agent 3 README · Stage 0/1/2

[Agent 3 新 pair 与物理回放](r1_replay_setup.md)

**输入**：同源视频、冻结 Stage 0 轨迹、含 paired_targets.npz 与 geometry.json 的执行包。重新生成 Stage 1 时另需原始重定向包和已确认的接触窗。

在项目根目录执行：

[从项目根目录运行](../../README.md)。

check 核对五组输入；physics 1 串行回放冻结执行包；both 1 做运动学预检并核对批准证据，通过后生成新 Stage 1 和 Stage 2 执行包。每个样本的执行路径记录在本次 result.json。要重新合并 Stage 1，用[根 README 的 HOT3D 命令](../../README.md)。

**读取** 默认 outputs/regression/five.*/样本/preflight/、execution/physics/ 和 execution/report/，依次看无交互跟随、实际接触与承重、逐帧误差。[代码入口](../../pipeline/validate_mobile_suite.py) · [Stage 1 格式](stage1/README.md) · [逐轮实验记录](agent3_execution_history.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent3/test/REPORT.md)


## 从已登记的抓放事件运行物理

在项目根目录按根 README 的 HOT3D 示例设置 RUN、R1_PY，先执行 merge_pair。后续命令传入相同的源视频、Stage 0、原包、窗口和事件文件，共用同一输出目录。

~~~bash
export PINK_PYTHON="$(conda run -n pink which python)"
"$R1_PY" pipeline/video_to_r1.py \
  --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package inputs/agent3/hot3d-002078/original \
  --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json \
  --execution-events inputs/agent3/hot3d-002078/windows/execution_events.json \
  --out "$RUN" --runner-args "--contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config $PWD/configs/mobile/mobile_physics_gates.json" \
  --stages physics audit compose report
~~~

execution_events.json 登记原片哈希、物体 ID、抓放各自的源帧和窗口 ID，以及证据来源。当前这条构建路径支持一次已确认的右手抓放。执行初值来自当前轨迹的全身 IK，接触段以碰撞网格选相向夹持面，按登记过渡权重从原 R1 朝向接入。physics/grasp_selection.json 记录试抬候选，physics/verdict.json 和 post_release_object_contacts.json 分别记录承重开爪、独立放稳和撤腕期间的再次触碰。历史冻结包仍可用根 README 的五样本命令直接运行。

## 相机与全身 IK 怎么一起验

从仓库根目录运行。五样本的冻结包用既有路线走物理，同时记录已配准相机与机器人头部实测姿态。Chairbottle 有 37 个同源相机观测帧。公开入口优先使用 `--registered-cameras` 的世界坐标，原始 RAS 外参只提供相对转向。手腕跟踪、相机跟踪和抓放分别验收。

```bash
source pipeline/portable_env.sh
export R1_PY="$(conda run -n r1-physics which python)"
export PINK_PYTHON="$(conda run -n pink which python)"
mkdir -p outputs/experiments
MANIFEST="${MANIFEST:-configs/mobile/mobile_suite.json}"
RUN=$(mktemp -d outputs/experiments/camera-review.XXXXXXXX)
# MANIFEST 可用 configs/mobile/mobile_suite.json，也可用同一格式筛选样本。
"$R1_PY" pipeline/validate_mobile_suite.py "$MANIFEST" --out "$RUN/default" --phase both --jobs 1
# 单独评估新的相机侧站位，只跑运动学。
"$R1_PY" pipeline/validate_mobile_suite.py "$MANIFEST" --out "$RUN/stance" --phase preflight --plan-camera-stance
# 以同一冻结 pair 测试主动相机 IK，使用新目录保留对照。
"$R1_PY" pipeline/validate_mobile_suite.py "$MANIFEST" --out "$RUN/follow" --phase physics --regression-replay --follow-camera
"$R1_PY" pipeline/agent3/test/checks/check_camera_replay.py "$RUN/default/chairbottle/execution/physics"
```

`camera_follow.mp4` 的三栏依次是同一源帧的原片、原片相机位姿下的仿真、机器人头部实测位姿下的仿真。只收录有同帧外参的行。整段机身与右腕分别看 `robot_head.mp4`、`robot_wrist.mp4`。`camera_heading.csv` 的世界偏航差按实际光轴计算。检查脚本还报告瓶心落在画幅内的观测帧数，这一项未计算遮挡。渲染器使用原片标定的焦距及主点，并保存实际头部与右腕相机的世界位姿。

`--plan-camera-stance` 根据复核接触窗和支撑 ID 选择工位，检查约束下的转场净空；详见下方工位预检。先看无交互预检的手部误差和机身净空，再决定能否用于物理执行。相机与头部间的绝对位置比较还依赖场景配准质量。当前 Chairbottle 冻结包包含一条独立规划的底盘路线。实测结果（归档内路径 `outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/REPORT.md`）

### 按接触工位检查站位与头部视野

带有同源世界外参、已复核接触窗和逐帧支撑 ID 的样本，可以用公共入口的 `--phase preflight --plan-camera-stance` 比较站位。每个工位保留冻结站位并生成来自相机一侧和周边方向的候选，结合 R1 指垫 FK、机身对支撑碰撞代理的距离、瓶子视线及源相机朝向评分。连续属于同一支撑的交互共用站位。两个工位之间先检查直连，再按相同净空搜索绕行；最后按源帧逐行重算关节和机身距离。所有接触窗来自输入证据。
 
在仓库根目录加载 `pipeline/portable_env.sh`，使用安装了 SAPIEN 的 Python 执行。将 `$manifest` 指向包含该样本和冻结文件哈希的 suite JSON，将 `$run` 指向本次新目录。

```bash
python pipeline/validate_mobile_suite.py "$manifest" --out "$run" --phase preflight --plan-camera-stance --jobs 1
python pipeline/agent3/test/checks/check_contact_stations.py "$run/chairbottle/preflight"
```

`contact_stations.json` 列出工位、接触窗、候选锚点 FK 和转场路径。`stage0_0_frame_errors.csv` 记录全路径实算的指垫误差、保守净空、底盘位姿、头部画幅内标记及物体可见像素。物体中心落在画幅内仍可能被手或家具挡住。第一视角与 Stage 2 使用相同的头部光轴、分辨率及视场。黑线为冻结输入指垫中心，Stage 0 红线为 FK；物理执行需另看实测与承重。站位预检生成在运行目录中，物理入口仍从明确指定的执行包读取路线。

### 标注输入验收与 Stage 1 两种模式（2026-12-01）

HOT3D 002078 的目标是番茄酱罐。使用官方原片帧 F0–149、RGB 流 214-1 的 FISHEYE624 相机和同 UID 物姿，直接回投冻结包的罐网格。150 帧投影框对官方 amodal 框的 IoU 中位数 0.942、P05 0.921，框中心误差 P95 2.69 原始像素（1408×1408）。首帧求一个固定世界变换后，冻结物姿与官方轨迹逐帧一致至浮点精度。此项验证物体和相机；支撑面为本地代理。视频及逐帧证据（归档内路径 `outputs/experiments/station-search-20261201.ZffjAC/REPORT.md#标注输入复核`）

根 README 的 HOT3D `merge_pair` 命令默认启用公共接近与撤出过渡。要隔离 AGILE 窗口，沿用同一条命令，使用新的输出目录并加入 `--contact-windows-only`。两次运行的输入、场景及所读窗口相同。

| 模式 | 相对冻结 Stage 0 的窗外结果（128 帧） | 已核到的执行证据 |
|---|---|---|
| 只合并原片确认的窗 | 腕目标、物姿、夹爪开口逐元素一致；pair `47debf60…` | 复现冻结清单里的 native pair，需对此 SHA 单独验物理 |
| 默认接近／撤出过渡 | 窗外 7 帧腕目标和开口发生变化，物姿保持；pair `eac9cb2b…` | 精确复现 H 版的输入，历史 verdict 确认加载此 SHA，F131 开爪并独立放稳 1 秒 |
 
另一个冻结物理回归包的 SHA 是 `54ac6b0b…`。比较执行效果时要核实实际加载的 SHA，并单列源窗、扩展过渡区和其余行。逐版本核验（归档内路径 `outputs/experiments/station-search-20261201.ZffjAC/stage1-identity.json`）

## 物理片尾的独立放稳观测

物体已经释放并撤腕而原片提前结束时，可以在本次运行的物理配置中设置 `verification.observe_released_tail=true`，同时设置正数 `verification.terminal_seat_budget_s` 并启用 `--settled-release`。执行器沿用同一 PhysX 场景、接触与速度，继续观测最多约 1 秒（按回放帧取整）。默认关闭。原片、延长仿真分别计时，原片帧数以 pair 为准。开爪看 `measured_open`，实际连续支撑时长看 `contact_replay_audit.json → placements[].independent_seconds`，正式一秒门控看 `verdict.json → released_rest_verified`。[执行实现](../../pipeline/agent3/stage2/replay_multicontact.py) · 同一输入的对照和命令（归档内路径 `outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md`）

## 搬运路径与腕部误差怎样对照

在同一条已注册的 pair 上，`--carry-path source` 会把原路接到实测起抓姿和末端悬停位。`--carry-path reference` 逐点检查冻结物姿，若扫过支撑的净空低于门槛就保持最后的安全位置。在启用 `verification.screen_registered_grasps` 的已注册流程里，两种模式先运行相同的物理试抬。比较时同时核对 `grasp_selection.json` 和首次搬运前的实测关节、物姿、夹爪与底盘。

`contact_replay_frames.csv` 按源帧记录四个层次：原 pair 指垫 → 任务空间目标（`right_pair_to_task_mm`）→ 实际下发关节与底盘的 FK（`right_task_to_command_mm`）→ 物理实测指垫（`right_command_position_mm`）。前两项还提供以度为单位的姿态差。旧 trace 可继续审计，只有记录了 `right_task_pad` 的回放才有新增两层。遇到片尾续跑，源轨迹误差只看原片帧。允许局部减速时，再按 trace 的 `carry_reference_source_frames` 比较物姿与同进度源轨迹。

HOT3D 同一抓姿的物理对照与复现命令（归档内路径 `outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md#hot3d-搬运路径复测`）

在 `--carry-path source` 下打开 `--scene-geometry-correction` 可按物体下方的局部支撑面计算搬运与末端悬停高度。运行时仍先按起始支撑实测离台，到站后按剩余对齐与下降距离分配时长。支撑几何来自同一 `geometry.json`；场景代理有误时，需结合原片回投验收。每个样本单独读落点、碰撞、再抓和独立支撑时间。
