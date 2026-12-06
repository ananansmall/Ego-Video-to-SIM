# Agent 3 README · Stage 0/1/2

先按 Stage 0、1、2 核对重定向、接触交接和物理回放。 [运行命令](#从已登记的抓放事件运行物理) · [阶段职责与交接](r1_replay_setup.md)

## 调用效果与验收

### 通过示例 · HOT3D 物理回放

本轮 HOT3D 圆柱回归保留了承重后开爪、1.004 秒独立支撑和 44 个撤腕点。GIF 左侧是实测机头渲染，右侧是第三视角。[判定](../../outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/hot3d/physics/verdict.json) · [历史 Chairbottle 两次放稳](../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

![Agent 3 通过示例 · HOT3D 物理回放](../../outputs/showcase/agents/agent3/success.gif)

### 失败或拒收示例 · Chairbottle 木椅开爪失败

旧的 F156 实测抓姿在固定木椅工位虽能承重，卸力后瓶底真实法向仍偏离竖直 5.98°，超过原约 1.97° 的落座要求。该握姿没有得到开爪授权。[单测判定](../../outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/measured-bottom-normal/lower.json) · [逐帧根因与复现](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅真实底面与夹持姿态对照)

![Agent 3 失败或拒收示例 · Chairbottle 木椅开爪失败](../../outputs/showcase/agents/agent3/failure.gif)

### 局部通过 · Chairbottle 带夹爪下放

从首次真实离台提取握姿后，在同一工位筛得六点连续 IK。单测动作从已夹持的高位开始，测到承重后开爪与独立支撑 1 秒，位置跨度 0.135 mm。整段搬运和两次放稳看同批报告。[实测法向、HDF5 和 CSV](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#首次离台握姿的单测放行)

![Chairbottle 木椅带夹爪下放通过](../../outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/first-pickup-lower/lower.gif)

### 隔离对照 · 木椅是否能独立承重

左侧保留木椅碰撞体，最终 1 秒连续承重 250/250 个子步。右侧移开碰撞体，瓶子下落。这个对照验证椅面和瓶底的几何，也为上面的整段失败提供参照。[站位、承重与回放报告](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅下放前的站位构型与独立承重)

![保留和移开木椅碰撞体的物理对照](../../outputs/experiments/observed-hand-object-20261204/wood-station-20261205/isolated-support.gif)

### 地面与碰撞怎么核对

同一姿态下观察两把椅子碰撞网格和 R1 轮底，再看瓶底与目标支撑的实测冲量。第三视角的重建地板和默认地板如果同处 z=0，渲染器将默认视觉地板放在下方一毫米。PhysX 的地面碰撞仍在 z=0。R1 当前执行使用平面底盘。Chairbottle 固定工位的轮碰撞形状实测距地约 9.22 mm，因此当前复现仅用于平面移动和抓放接触验收。[同相机渲染 A/B](../../outputs/experiments/observed-hand-object-20261204/wood-normal-20261205/floor-validated/floor-render-ab.png) · [物理边界和复现](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#地面渲染与-physx-碰撞分开验证)

工位回执与 `--continuous-seat-ik` 一起使用时，到站后以同一物体和指垫的实测相对位姿重算下放，保留原搬运锚供滑移对照。回执的 `transfer_before_upright` 开启承重后提前卸力的对照，夹爪实际开爪仍以原稳定门控为准。当前 Chairbottle 整段未过，示范资格只依据对应回合的实测释放和独立支撑。[下放与卸力的复现命令](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#连续承重后先卸力的整段对照)

### 抓姿从试抬到落座的复验

工位回执可登记已筛的首抓 `pickup_grasp`。物体 ID、对象局部指垫位姿和筛选回执哈希随试验保存。Stage 2 仍以实际接触和真实离台决定能否进入搬运。用 `audit_carry_pickup` 带逐子步下发与实测 trace 重算握姿变化，再用 `screen_supported_station --arrival-grasp` 对该回放的到站姿态做下放检查。台架从实测握姿初始化，整段结果另查实际开爪、撤腕和重抓事件。

`verify_signed_release_support` 是工位回执中的显式验证开关。开爪授权和机械门使用原规则，开爪后用目标支撑作用在物体上的有符号竖直冲量核对同一承重门，并要求该行连续由目标支撑独立接触。`rebase_all_arrivals` 复用到站下放逻辑检查其余支撑，原底盘路线和站位不随该选项改写。[原报告与复现](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06--试抬到站握姿与连续下放联合验收)

工位回执可启用 `defer_registered_regrasp`，并同时开启 `--rest-before-source-rejoin`、抓取净空和有符号承重复核。原片窗只登记下一次取物的意图。底盘停在原工位，实测撤腕净空和独立支撑满一秒后，才执行已登记的同物同支撑重抓。逐帧 CSV 分开记录源支撑和执行支撑。`terminal_load_feedback` 在片尾续跑时用实际支撑冲量逐步调整下放目标。底盘停稳，承重、姿态和开爪条件继续使用原门控。两项的复现命令和物理判定见[原报告](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-按实测时序重抓与片尾承重闭环)。


[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

## 到哪里看验收结果

[成功](../../pipeline/agent3/test/success/README.md) · [失败与拒收](../../pipeline/agent3/test/failure/README.md)。同一回放按具体指标分别登记。原视频、HDF5 和逐帧证据保留在原批次。

[Agent 3 新 pair 与物理回放](r1_replay_setup.md)

**输入**：同源视频、冻结 Stage 0 轨迹、含 paired_targets.npz 与 geometry.json 的执行包。重新生成 Stage 1 时另需原始重定向包和已确认的接触窗。

### 图示中的三个环节

1. **接触窗确认。** 接收上游提供的手、物体及源帧观测，按手侧和物体 ID 复核接触区间。遮挡或缺测保留标记。
2. **夹爪抓姿生成。** 由手部关键点给出指垫中心、进爪轴、闭合轴和开口初值。用同帧物体网格复核相向夹持面，只在已确认窗口修正交互目标，窗外沿用原重定向。
3. **移动抓放执行与验证。** 全身 IK 连续求解底盘、躯干和手臂，到站后停稳接近并闭爪。双指夹稳、物体实际离台后搬运；到目标支撑面停稳下放，连续承重后开爪撤腕，检查滑移和独立放稳。多次取放在同一回合接续。

图中的三个环节跨上游与执行模块。Agent 3 内部先做运动学预检，Stage 0 检查无交互跟随，Stage 1 将接触窗转为机器人可执行的夹爪交互目标，Stage 2 在仿真中连续回放并读回结果。关节机械限位、碰撞、实测接触、放置结果分别记录；失败时用源观测、执行目标、下发 FK、实测夹爪及物体轨迹定位首个偏离。第三栏可使用同一段 Chairbottle 回放的 [F42 离台、F110 搬运、F178 木椅释放](../../outputs/regression/five-intake-20261202/chairbottle/mobile-execution-three-frames.jpg)，黑色为 Stage 0 参考，红色为仿真指垫实测。三张图示意该次动作，承重与滑移读同批 trace。

在项目根目录执行：

[从项目根目录运行](../../README.md)。

check 核对五组输入；physics 1 串行回放冻结执行包；both 1 做运动学预检并核对批准证据，通过后生成新 Stage 1 和 Stage 2 执行包。每个样本的执行路径记录在本次 result.json。要重新合并 Stage 1，用[根 README 的 HOT3D 命令](../../README.md)。

**读取** 默认 outputs/regression/five.*/样本/preflight/、execution/physics/ 和 execution/report/，依次看无交互跟随、实际接触与承重、逐帧误差。[代码入口](../../pipeline/validate_mobile_suite.py) · [Stage 1 格式](stage1/README.md) · [逐轮实验记录](agent3_execution_history.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent3/test/REPORT.md)


## Stage 0 相机与夹爪的同帧检查

运动学预检用同一条视频和 pair。仅给 `--source-cameras` 时记录相机偏差。向 `stage0_render.py --ik-preflight --whole-body` 或 `pipeline/validate_mobile_suite.py --phase preflight` 加 `--follow-camera`，才将朝向和已注册的相对 XY 位移加入常规全身 IK。源相机的绝对高度不参与位置残差。机身相机固定在躯干上，读回其 FK 高度和光轴。起始站位会影响绝对观察位置；另用 `--plan-camera-stance` 检查相机所在侧的接触站位。

逐帧表与 `stage0_0_pose_readback.npz` 共用源帧号。后者保留双侧夹爪的参考位姿、有效掩膜、由运动学关节解得到的 FK、机头安装链位姿、相机参考、底盘、关节名和输入哈希。缺测手的 FK 列不参加手部对齐评价。物理实测、载荷和开爪读 Stage 2 的 trace。

双腕连续 IK 对照可给 `stage0_render.py --ik-preflight --whole-body` 传 `--precomputed-ik PLAN.npz`。渲染器校验 pair、Stage 0 trace、源帧和 R1 关节名，按保存的底盘和关节播放，独立重算双腕指垫 FK。合格的目标与运动学计划衔接到后续接触和物理验收。物理 A/B 从同一 pair 和配置开始。B 额外给 Stage 2 的公共入口传 `--follow-base-route --preflight-ik-seed PLAN.npz`，用校验过的底盘路线和双腕作为名义初值，继续按到站、实际离台和承重门控执行。用逐帧表把源目标、活动目标、下发 FK 和实测区分开。[HOT3D 同输入对照](../../outputs/experiments/observed-hand-object-20261204/REPORT.md)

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

### 按支撑几何选择搬运求解

在冻结物理对照中，可给 Stage 2 现有回放命令加 `--mesh-backed-geometry`。执行器读取 pair 实际命名的全部任务支撑；每个都有碰撞网格时，启用沿途局部净空与落座修正，有盒状近似支撑时沿用默认执行。空载接触探针使用默认处理。顶层 `verdict.json` 的 `scene_geometry_correction_applied` 记录实际选择。原有 `--scene-geometry-correction` 可单独用于无条件修正对照。新策略目前需要显式选择；五条冻结回放的证据和批量命令见[同输入对照](../../outputs/experiments/mobile-iteration-20261203/REPORT.md)。

## 发布检查与下一次交接

~~~bash
"${R1_PY:-python3}" -m unittest discover -s test/pipeline -p test_validate_mobile_suite_handoff.py
"${R1_PY:-python3}" -m unittest discover -s test/pipeline -p test_published_mobile_replays.py
~~~

第二条从归档中的实测 trace 重算三种配置 × 五条样本的比较，核对本仓冻结 pair 的内容哈希及 14 组下发和回读数组。五条都有实测离台与独立支撑，合计六次放置。对新 pair 的整段示范验收仍须重新执行。[五条视频、首次偏差和实跑命令](../../outputs/experiments/mobile-iteration-20261203/REPORT.md)

> 给 Agent 3：先锁同份场景和冻结参考。在 Chairbottle 同帧画出底盘前向、躯干前向、真实头相机光轴和瓶子投影，在 HOT3D 用官方双手拆开进爪轴、闭合轴比较源手、目标与 FK。确认朝向、可达站位和关节余量后，才提交新的运动学初值。Stage 0 做连续空载跟随；Stage 1 只改经确认的接触窗并逐帧验证窗外一致；Stage 2 校核实际加载的新 pair SHA，再用同一入口跑五条连续物理。记录碰撞、实测离台、重抓、承重授权和实际开爪、撤腕及一秒独立支撑。保存同进度逐帧误差和机头真实入画率，向 Agent 4、5 交带身份的 trace、视频及工位判定。

**夹持反馈对照。** 用同一注册抓姿与物理配置重复回放，可选 `--carry-slip-feedback`。右手有执行种子、物体已离台、双指持续接触且支撑没有承重时，测物体在指垫坐标系中沿重力方向新增的下滑量。超过已有稳定容差时，用剩余夹紧行程补偿；落座和卸力继续使用原控制。默认关闭。锁站期间同时记录被拦截的计划移动和实测底盘相对入锁点的累计 XY 漂移。[批次与复现](../agent4/a4_1/README.md)

**持物下放时的连续 IK。** `--continuous-seat-ik` 在底盘已停稳、右手仍持物、进入下放且尚未授权开爪时，沿前一帧实测关节解继续求解。它沿用原目标、关节步长和机械边界。可在相同夹持反馈设置下独立开关，重点核对第一次进入放置时的腕部目标、下发 FK、实测指垫及物体横移。

## 测试到站姿态与机头覆盖

使用同一 pair，`off` 复现原控制，`fixed-base` 单独检验锁底盘。`whole` 全程给物体方向代价，`carry` 仅在确认离台并进入搬运后给同一代价，`carry-frustum` 仅在搬运目标位于已标定视野之外时纠偏。三种机头实验都可使用套件登记的冻结包或 A4.1 派生包，并传入原始基准 trace。第五个参数可选，用于沿用对照的物理配置。[测试入口](../../pipeline/agent3/test/checks/replay_object_gaze.sh) · [实验计划与分工](../plan/camera_mobile_sim.md) · [两条原片的命令和结果](../../outputs/experiments/agent4-1-20261203/REPORT.md#station-view)

**到站前预选释放朝向（实验）。** 搬运获准后，保持原片物体路径、实测瓶系或盒系抓姿和底盘 XY 参考，在目标站位比较原航向及允许航向范围一半的左右两个偏移。用相同的初始关节做终点 IK，仅在支撑净空为正或零、夹爪位姿残差不增且机头视锥残差下降时切换。公共搬运求解器随后沿原时钟完成连续运动。静态终点检查无法判定遮挡、途中碰撞或真实承重，须以物理回放验收。在原视野对照命令末尾显式给出物理配置和第六个参数 `release-station`；原命令默认使用原站位。每次选位的源帧和三个候选代价在 `physics/verdict.json` 的 `release_station_trials` 中。

**已有回放的第二遍站位试验。** 给原回放添加 `--record-lower-ik` 可在物理目录得到按下放起始执行行命名的 `lower_ik_*.npz`。它记录连续解的世界系底盘、关节及顺序、源帧和加载的 pair SHA；片尾续跑没有重新求解时保留缺测。

离线评分器 `pipeline/agent3/test/checks/score_release_station_xy.py RUN PACKAGE OUT.json` 读取 Agent 5 的同源 HDF5 和执行 trace，用实际授权释放行的头姿、物体中心和内参评分。此路径适用于已经有基线回放的任务。在原站全部可见时保留原站；可见行数没有改善的非零候选只作诊断。候选的实际效果由独立物理运行确认。运行原视野脚本时在相同物理配置后追加 `xy-offset DX DY`，单位为世界系米；执行器在持物搬运期间逐渐引入偏移。测试完成后查实际底盘、视野和承重释放。[原批次与复现](../../outputs/experiments/agent3-station-20261203/REPORT.md)

### 双腕执行和搬运高度对照

已有一版同轨迹连续物理时，先用 `compare_carry_layers.py` 比较同动作进度的物体路径，再用 `audit_bimanual_physics.py` 比较双腕对源、活动目标、下发和实测。固定站位的活动右腕重解改变共用躯干时，可以试 `--refit-passive-wrist` 在新下发配置下补解有目标且未持物的左腕。若搬运参考一直沿用取物台高度，以 `--scene-geometry-correction` 对比沿途碰撞支撑上的净空。每个变体分别保留取、搬、放、撤证据，再验证两项是否能一起使用。[同一 HOT3D 输入对照](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#物理执行的两项独立重跑)

手到 R1 的局部尺寸适配在 Stage 0/1。接触窗按物体碰撞几何计算抓姿和开口，已配准源相机的 XY 与光轴用于底盘和躯干求解，机头高度从 R1 FK 获得。[尺度与相机 A/B](../plan/camera_mobile_sim.md#尺度与相机联合对齐)

### 撤腕和机头方向的单开关对照

从现有相同 pair、场景和配置的真实抓放回合开始。在已启用 `--settled-release --rest-before-source-rejoin` 的命令上加 `--continuous-release-rejoin`，对比开爪后的任务位姿、下发 FK、实测步长与安全回接。然后单独加 `--ik-object-gaze release-frustum`，在稳定到站的下放规划中给已安装机头的视锥软代价，按实测相机的物体分割像素计可见率。从 [HOT3D 原报告](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#撤腕连续性与机头-ab) 运行完整复现命令。

### 下放前的联合站位预筛

`pipeline.agent3.test.checks.plan_release_station` 使用同一 pair 已验证的物理基线、机头标定和双腕目标。以 Pinocchio 的 R1 FK 复核基线坐标，联合筛选 XY 和世界航向，为同一工位预选共用躯干姿态。筛选结果索引物体投影、双腕误差、机械余量和实际来源 SHA。将通过预筛的 JSON 传给 `--release-station-plan`，在冻结源路线上的持物搬运期间平滑接续，躯干参考作为软代价。开爪和撤腕以物理接触与净空为准。配置文件、场景、URDF 和 pair 随站位收据校验。按 [HOT3D 复现与逐帧证据](../../outputs/experiments/observed-hand-object-20261204/REPORT.md) 从仓根运行。

有释放遮挡时运行同一个候选筛选器加 `--screen-occlusion`。它使用 R1 右臂、夹爪和腕相机的 URDF 视觉网格及已校验的机头光学变换，向物体碰撞网格采样像素射线。收据中保留候选遮挡和关节余量，回放仍用 `--release-station-plan`。在 B 的连续回接与被动腕补解开启时追加 `--reserve-passive-release-joints`，为承重释放后的未持物左臂保留跟随余量。最终用仿真原始子步关节和机头分割验收。[HOT3D 阶段对照](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#遮挡选位和撤腕关节余量--dd-reserve-与-e)

### 放稳后续走源撤腕

在已启用连续撤腕的回放中，加 `--replay-release-source-tail` 对比片尾回接。仿真先完成承重、开爪、净空和一秒独立承重。最后一次释放之后，从原 pair 的首个有物体净空的撤腕目标开始。上一目标达到实测容差并继续独立承重后，才推进一个源控制点。每步仍检查物体和支撑净空。原视频帧和冻结 pair 保持原样，仿真续跑另外记录当前参考控制点和实际达到标记。查看双腕 CSV 的 `release_reference_pair_row` 和 `release_reference_reached`，以及 HDF5 中的同名时序及事件字段。[回放与复现](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#放稳后按源控制点续走撤腕)

### 搬运按原物体轨迹推进

在 `--carry-path source --scene-geometry-correction` 基础上可加 `--preserve-source-carry-geometry`。从实测物体系抓姿求每拍夹爪目标，用源物体路径弧长收窄首末接缝修正，再做局部支撑净空校核。跟随滞后时只增加相应控制行的物理子步。查看 `compare_carry_layers.py` 的 `active_transport_phase`、`carry_reference_source_frame` 和分层物体误差，不同的物理时间可比较同一个源动作进度。[同一 HOT3D pair 的复现和视频](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运按源物体进度对齐)

`--local-source-carry-height` 可与源物体搬运几何模式同时开启。它按相邻扫掠缺口安排安全抬升，保留末端悬停。诊断脚本 `compare_carry_layers.py` 加 `--geometry` 和 `--physics-gates` 可逐行区分保守几何非穿透、50 mm 规划净空和多余抬升。物理持物门槛保持 40 mm。[同一配对输入的高度 A/B](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运高度按相邻扫掠安排)

`plan_release_station.py --fixed-station 已验证工位.json` 可保留原工位及搬运躯干参考，用同一物理回合的实测左右腕对释放后的躯干候选做筛选。筛选覆盖下放、承重、开爪和撤腕；机器人使用现有全身限步求解，拟合躯干只在实测开爪后有限时段参与软姿态代价。再对照实际机头分割、双腕误差、关节余量及整段放稳结果。[HOT3D 同源筛选与复跑](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#固定工位释放构型与右臂遮挡)

### 承重授权、开爪执行与底盘门控

逐帧 CSV 的 `release_authorized` 表示支撑承重授权。开启 `--settled-release` 时，执行器还使用连续稳定检测，`release_jaw_request_m` 记录该次放置的源开口要求，`release_execute_authorized` 记录执行门，`release_jaw_targets_*_m` 和 `release_jaw_measured_*_m` 对应实际下发与双指回读。用 `measured_opening` 和独立支撑子步核对放置完成。

`unreleased_plan_motion` 记录底盘锁定时被拦住的规划位移，`unreleased_issued_motion` 和 `unreleased_measured_motion` 分别记录锁定期间下发与实测超过同一单行容差的次数。完整离台、搬运和放稳仍以物理回读核验。[实验复现与证据](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅开爪执行与底盘门控回读)

白椅工位单测可用 `pipeline/agent3/test/checks/replay_arrival_seat.py`。输入冻结包和原 trace／verdict。先按原 250 Hz 指令精确重发至记录的到站状态，再在同一场景分支，只改变下放卸力策略。该入口输出两个独立相机、HDF5 和逐子步 CSV。首帧联合站位／躯干和现有尺度审计使用同目录的 `screen_chair_scale_and_start.py`。[使用命令与通过边界](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-白椅到站卸力尺寸运动学与首帧联合验收)

使用注册相机参与控制时，在原片公共入口开启 `--follow-camera` 并提供该片的注册相机包。标准 R1 物理入口直接用 `--head-camera-track`，复现命令见报告。源轴和 XY 是软参考，头部高度由 FK 决定。以安装机头分割像素检查物体是否真的处于视野中。对延后重抓的动作，搬运时按源动作进度同步相机。回执可显式保护先前已验证的交互，该模式在实测重抓后启用搬运相机目标，整段开相机的对照仍可单跑。[相机开关、保护模式与视频](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-vggt-相机轨迹手到夹爪尺度与公共入口整段对照)

### 双桌杯后半链与双腕示例

[双桌杯报告与复现](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md#2026-12-06-躯干撤腕-ab-和远高桌联合变体)记录独立输入、接触和执行 pair、机头相机光轴、逐帧物理、HDF5 交接及直接复跑。双桌杯用于单臂持物与底盘协同。 [HOT3D 双腕跟随 GIF](../../outputs/experiments/observed-hand-object-20261204/bimanual-prepared-preview.gif)展示另一条有独立左右腕输入的运行。

[双桌杯到站前联合选机头与底盘](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md#2026-12-06-到站取景与双夹爪接触)含同一手部和场景输入的对照、逐帧机头像素、实际物理门控和 HDF5 重发。
