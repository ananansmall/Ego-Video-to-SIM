# HOT3D 002078 · 从源手轨迹生成交互刚体

## 输入和生成方式

本例输入为同一真实片段的 150 行官方右手 3D 关键点和两个已标记的交互时刻 F31、F118。张开、伸手、搬运、下放和撤手期间，夹爪位置参考均取实际拇食指尖中点。沿源世界 Z 轴保留重力方向，对整段做同一个刚体注册。夹爪姿态保留腕到指尖中点的水平朝向，由水平相向指垫夹持。原手俯仰和开合轴完整保存在观测文件里，供后续对照。

根据接触中心前后五行的横向指间距离中位数，建立直径 31.56 mm 的闭合圆柱三角网格。高度 85 mm 和质量 100 g 是仿真先验。生成器不读官方物体网格、物体轨迹或已有机器人目标。F31 与 F118 的手位姿给出圆柱的初始和落置参考位置；两块简化支撑平面的顶面高约 1.018 m 与 0.862 m。接触期间的物体参考由源手推导，真正的位姿只从动态刚体的物理回读取得。

正向输入检查逐行核实了 150 个世界系指尖中点、原点与尺度、网格尺寸和 watertight 性、执行包与初始化种子的哈希。夹持中原手的参考起升约 106 mm、两端 XY 相差 719 mm。

[原手关键点](../../../inputs/agent3/hot3d-002078/original/mano_landmarks.npz) · [生成后的手观测](package/observed_hand.npz) · [新网格](package/generated_cylinder.obj) · [场景及运动假设](package/geometry.json) · [执行包](package/agile_pair_manifest.json)

## 原轨迹与进爪对照

生成器的手部输入敏感性也做了独立检查：保持拇食指中点固定，将两指沿闭合轴的距离增加 10 mm，生成圆柱直径恰好增加 10 mm，原手轨迹的夹持中心逐行一致。

- **A · 直接跟随。** 主物理回放 150 行、2,500 个子步。F20 首次单指碰偏圆柱，到 F31 闭爪时已横移 59.01 mm。双指接触 0 行，最大离台 2.57 mm，未触发搬运或释放。规划 FK 位置 P95 为 2.20 mm，实测指垫对原手中点 P95 为 73.48 mm。夹紧窗内实测位置 P95 为 9.80 mm。片尾 F140–149 右指碰取物支撑。[主回放](physics/source_and_sim.mp4) · [判定](physics/verdict.json) · [手部跟随审计](direct-audit.json)
- **B · 接触前先对准。** 只改 F15–30 的夹爪参考，先在圆柱外对齐，再沿进爪轴进入。物体、开合时序、底盘和其余夹爪行均逐元素相同。独立物理探针首次非零指力推迟至 F28，F34 两侧约为 0.105 N 和 0.292 N，低于 0.545 N/指的持物门槛。主回放另在重新采样后的携带规划因单步偏航达 5.130° 停止。B 的视频展示物理探针，主执行没有完成。[探针原片与仿真](conditioned-physics/contact_probe/source_and_sim.mp4) · [探针判定](conditioned-physics/contact_probe/verdict.json) · [探针回读](conditioned-probe-audit.json)

- **C · 给搬运重采样留出转向余量。** 将 B 的底盘参考转向步长收至 1.5°，取放站位、物体、夹爪参考和开合状态逐元素一致。主回放完成 150 行、3,133 个物理子步。首次双指接触 F31，当时圆柱只横移 3.86 mm。全段 107 行记录双指接触，其中 52 行确认持物搬运。最大抬升 265.33 mm，相对于 106 mm 源手起升已有明显高度改写。按实际搬运进度比对，持物段实测夹爪对原手指尖中点的位置 P95 为 269.21 mm。F135 目标支撑承重并获开爪授权，F137 实测开爪；F139 运行时手目标跨行跳变 581.04 mm，右指在该行碰到放置支撑，圆柱横移 367.56 mm，随后落地。无净空撤手和独立放稳记录，物理抓放的完整验收失败。[主判定](retimed-physics/verdict.json) · [分层误差和首次碰撞](retimed-audit.json)

这组测试已证明真实手点能驱动新的独立刚体，并定位了直接照搬的首抓碰偏和释放回接问题。下一轮保持原手观测及新圆柱不变，优先在实测放置状态完成安全撤离，取得已脱手、物体仍承重和独立放稳证据后再回接剩余源手轨迹。IK 或实测与源手的偏差仍单独验收。

[C 主回放 GIF](retimed-physics/source_and_sim_preview.gif) · [原片与仿真](retimed-physics/source_and_sim.mp4) · [头部](retimed-physics/robot_head.mp4) · [右腕](retimed-physics/robot_wrist.mp4) · [主物理 trace](retimed-physics/multicontact_trace.npz)

## 复现

从仓库根运行，按[单卡手册](../../../docs/agent3/SINGLE_GPU.md)设置 R1_PY 和 PINK_PYTHON。选一个新目录保存每次运行。

```bash
out=outputs/experiments/observed-hand-object/rerun-01
source=inputs/agent3/hot3d-002078/original/mano_landmarks.npz
upright=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_two_hands_upright.mp4
"$R1_PY" pipeline/agent4/test/make_object_from_observed_hand.py "$source" "$out/package" \
  --grasp-frame 31 --release-frame 118
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --record-issued-drives --config configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics" --source "$upright"
```

B 在生成器命令后加 `--condition-grasp`，C 再加 `--base-yaw-step-deg 1.5`。每次使用独立包和回放目录。画进爪修正前的源手参考时，渲染器可加 `--stage0 "$out/package/source_hand_reference.npz"`。

最初两次启动分别因执行种子缺失和手随动底盘每行位移过大停止。补上根据机器人模型生成的种子后，底盘参考单轴步长限制到 17 mm、偏航步长限制到 2.9°；该改动保持所有 150 行手部、物体和夹爪参考逐元素一致。

## 双手与时间细分

这轮先验两个上游条件，再进入完整物理。左手使用同一片段的官方 20 点，原片 F0–11 左手遮挡。右手 150 行和左手 138 行各自保留世界系坐标、进爪轴、闭合轴和开口。圆柱、支撑及物体世界轨迹继承 C 的米制注册。右手经验证的局部进爪和夹持窗作为接触约束，左右手其他姿态由各自观测计算。

将每对原始帧之间增加一个控制点。两手、开口、底盘和圆柱共用源时间表。保留原始行和接触锚点，新增行单独标明，遮挡期不作为左手观测。验收用原计划的双腕位置 P95 / 峰值 30 / 60 mm、姿态 P95 / 峰值 12 / 25°，同时检查关节与保守机身净空。

### 双手输入与运动学证据

右、左手都用腕部、四个掌指关节及拇食指尖建掌框架和夹持轴，保留二十点与开口读数。右手用短接触窗对齐工具安装并保留已验证进爪，窗外用完整姿态。左手先核对连杆原点到指垫中心的 36.9 mm 偏移。修正后，左侧 138 个可见帧的指垫目标到源指尖中点最大误差为 0.0101 mm。F129–149 指尖闭合轴退化，使用连续的掌侧方向并另记质量标签。左手在本测试中跟随源手，圆柱的实测载荷仍由物理接触判定。

149 个新控制点用平移插值和 SO(3) 旋转插值生成。150 个原始点对应偶数控制行，原始双腕、开口、底盘和圆柱位姿均逐元素保留。在相同 15 Hz 播放时，控制区间从 9.93 s 扩至 19.87 s。左右腕目标相邻点的最大步长分别从 40.65、21.75 mm 降到 20.32、10.88 mm。抓取和释放仍对应原 F31、F118，控制行变为 62、236。左手有 138 个原始观测目标和 137 个插值目标，前 12 个源帧仍标遮挡。

[原始帧映射与哈希](bimanual-native-package/mapping_audit.json) · [共享时间表与步长](bimanual-dense-package-v2/timeline_expansion_report.json) · [原始帧运动学视频](preflight-bimanual-native-pad/stage0_0_replay.mp4) · [插帧运动学视频](preflight-bimanual-dense-embodied/stage0_0_replay.mp4)

| 同一 SAPIEN / SciPy 环境下的运动学对照 | 右手位置 P95 / 峰值 mm | 右手姿态 P95 / 峰值 ° | 左手位置 P95 / 峰值 mm | 左手姿态 P95 / 峰值 ° |
|---|---:|---:|---:|---:|
| 原始时序，直接跟随 | 29.83 / 95.69 | 29.47 / 36.03 | 28.09 / 227.45 | 37.95 / 65.15 |
| 2× 控制行，直接跟随 | 15.66 / 129.72 | 26.08 / 36.03 | 12.56 / 182.94 | 20.72 / 72.58 |
| 原始时序，左手遮挡期加入规划预备 | 8.51 / 16.99 | 55.12 / 58.47 | 2.50 / 8.51 | 12.39 / 18.16 |
| 2× 控制行，左手遮挡期加入规划预备 | 7.89 / 16.38 | 53.80 / 58.47 | 4.28 / 8.96 | 13.02 / 14.93 |
| 2× 控制行，预备并平衡位置和姿态代价 | 238.96 / 344.95 | 13.51 / 36.35 | 107.33 / 132.25 | 79.64 / 86.38 |

提前规划使原始时序的 F12 左手位置误差从 227.45 mm 降至 8.51 mm。插帧加预备后 F12 为 0.38 mm，全部双腕有效行的位置均在 30 mm 内，右侧姿态 P95 仍达 53.80°。平衡目标残差的变体未改善全段，保留为失败候选。单独对同站位上 F12、F52、F74、F86 重解，当前两手目标的最差旋转误差分别降至 0°、5.1°、1.7°、7.6°。因此先改善连续解分支的选择和两个工具姿态的共同误差。全段证据仍未达到前置门槛，保留当前所有物理判定，暂无这轮的新抓放结论。[插帧前阶段误差 CSV](native-bimanual-audit.csv) · [插帧和预备后的阶段误差 CSV](dense-preposition-audit.csv) · [插帧和预备后视频](preflight-bimanual-dense-preposition/stage0_0_replay.mp4) · [同站位静态诊断](bimanual-static-ik-audit.json)

### C 版搬运增高的来源

对 52 个确认搬运行按内部搬运时间轴重新对齐，运行时腕目标 Z 偏差中位数为 +162.6 mm，绝对误差 P95 为 274.8 mm。同一批行的下发 FK 中位数为 +162.4 mm。运行记录的附加抬升保护触发次数为 0。[高度逐帧表](retimed-carry-height.csv) · [统计摘要](retimed-carry-height.json)

主要偏差在搬运参考构造。源路径接到实测起抓状态时，默认悬停目标使圆柱底面维持实测起点底面高度，等到目的工位再下降。由于落台比取台低约 156 mm，末端高度补偿明显放大。从同一个 F45 实测锚离线重算，改用两处支撑的扫掠局部净空后，圆柱参考的峰值从 1.321 m 降至 1.224 m，降了 97.6 mm，计划搬运段离支撑的最小净空为 50 mm。这是候选参考的几何检查，真实搬运效果还需物理验收。[高度参考对照](carry-height-reference-ab.json)[悬停目标构造](../../../pipeline/agent3/stage2/replay_multicontact.py#L2117) · [源路径接缝补偿](../../../pipeline/agent3/stage2/contact_replay_policy.py#L112)

### 开爪后的保护回接

`--rest-before-source-rejoin` 先按实测夹爪状态退出，停住底盘。指爪脱离且有净空后，要求至少 250 个连续物理子步只有目标支撑承载，再逐步回接目标位姿。回接每步受位置和转角上限并检查近段净空，不放宽关节和原有承重门控。通过物理前仅签收已完成的单元检查。


### 双腕运动学复现命令

从仓库根执行。与上面的物理实验使用同一 R1 环境，所有输出写新目录。

```bash
out=outputs/experiments/observed-hand-object/bimanual-rerun
upright=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_two_hands_upright.mp4
"$R1_PY" pipeline/agent4/test/map_observed_cylinder_bimanual.py --out "$out/native"
"$R1_PY" pipeline/agent4/test/subdivide_observed_cylinder_timeline.py \
  --package "$out/native" --source-video "$upright" --out "$out/dense"
"$R1_PY" pipeline/agent3/stage0/stage0_render.py --ik-preflight --whole-body --speed .5 \
  --trace "$out/native/stage0_trace.npz" --package "$out/native" --video "$upright" --out "$out/native-check"
"$R1_PY" pipeline/agent3/stage0/stage0_render.py --ik-preflight --whole-body --speed .5 \
  --trace "$out/dense/stage0_trace.npz" --package "$out/dense" --video "$out/dense/source_2x.mp4" --out "$out/dense-check"
"$R1_PY" pipeline/agent3/stage0/stage0_render.py --ik-preflight --whole-body --speed .5 \
  --prepare-first-visible-left --trace "$out/dense/stage0_trace.npz" --package "$out/dense" \
  --video "$out/dense/source_2x.mp4" --out "$out/dense-prepared-check"
"$R1_PY" pipeline/agent4/test/audit_bimanual_cylinder_preflight.py \
  "$out/dense" "$out/dense-prepared-check" "$out/dense-prepared-audit.json"
```

两手原始关节及插帧均有逐行索引。Stage 0 光学头相机是机器人自身视角，源头视频按控制行放慢展示。当前没有新的动态物理视频。开爪后的保护只做了单元检查，等待双腕姿态门槛通过后再执行撤腕和放稳。

## 双腕连续性复验与 Agent 3–6 交接

连续性对照锁定 `bimanual-dense-package-v2`。299 个控制点、两手目标和有效位、圆柱 6DoF、支撑、开合及接触锚点保持同一输入，pair SHA-256 为 `ba98dec655ed6c3e8c95752b8fb0b3e126c2c2a7ed14ef77f8fd6a8cba88b266`。圆柱是按右手实测开口生成的动态刚体代理。左手独立跟随自己的官方 3D 观测，当前事件只为右手安排操作载荷。

Agent 3 先用实际机器人 FK 检查左右指垫的目标误差。只有两个腕部的位置和朝向均过门，才进入物理交互验收。持续承重触发实测开爪，撤腕须有净空，随后仍需独立放稳满一秒。Agent 4 在物理合格的父示范上派生变体，继承来源身份，每次执行产生独立 trace。Agent 5 将执行行观测和逐物理子步的实际驱动按回合交付。Agent 6 用相同场景、初态、指令及时钟做独立回放。已验证的 [双桌杯 HDF5](../cup-waypoint-motion-20261204/a5a6/issued_drive_episode.hdf5) 用同一指令复跑了 13,257 个子步，74 项读回通过，这个结果独立于 HOT3D 双腕圆柱。LeRobot v3 用于后续训练导出，详见[执行与训练数据说明](../../../docs/agent5/agent5_README.md#hdf5-回放与-lerobot-训练导出)及 [Agent 3–6 交付计划](../../../docs/plan/delivery.md#双腕移动回合的交付与回放)。

### 同一输入的双腕 IK 前后对照

A 沿用同一密集包的上一帧预备解。B 先逆向遍历，再把正向上一步与逆向同一控制点作为候选初值，在相邻关节和底盘可达区间内同时求解两只夹爪的平移与 SO(3) 姿态。B 的最大关节步长 7.60°，底盘 XY 步长 21.24 mm，偏航步长 3.00°。冻结的手部目标仍保留 299 行右腕和 275 行左腕，首 24 个控制点的左手只做预备。

| Stage 0 同帧 FK | 右位置 P95 / 峰值 mm | 右姿态 P95 / 峰值 ° | 左位置 P95 / 峰值 mm | 左姿态 P95 / 峰值 ° |
|---|---:|---:|---:|---:|
| A | 7.89 / 16.38 | 53.80 / 58.47 | 4.28 / 8.96 | 13.02 / 14.93 |
| B 实际送入物理的计划 | 0.099 / 0.483 | 0.028 / 0.221 | 0.104 / 0.494 | 0.042 / 0.393 |

两腕位姿及步长通过前置数值门。B 的样本点自碰为 0，双臂最小间隔约 25.42 mm，直接按原轨迹回接时，末段控制行 282–298 有 17 行指爪碰取物台。这段只做运动学净空诊断。Luna 极高的独立构型复算同样达到两腕小于 1.1 mm、0.66° 的峰值误差，也复现了尾段碰台。两份计划有独立身份，物理 B 的收据绑定下方保存的 `continuous_plan.npz`。

[Stage 0 前后 MP4](neighbor-ik-ab/stage0-ab.mp4) · [B 逐行误差](neighbor-ik-ab/crosscheck.csv) · [采样净空](neighbor-ik-ab/collision_summary.json) · [Luna 独立复算](neighbor-ik/continuous_ik.json)

### 连续物理抓放

A/B 使用同一当前代码和同样的门控，B 额外读取已验证计划作为名义底盘路线和双臂求解初值。承重、实际开爪、撤腕由 SAPIEN 读回。修复了回接腕姿与底盘到站目标的混用。源时间重采样要求超过底盘步长时，底盘在后续控制点追上路线。50 mm 离台、40 mm 搬运和关节步长限制沿用原值。

| 物理验收（控制行） | A | B |
|---|---:|---:|
| 最大测得离台 / 已确认搬运 | 188.03 mm / 111 行 | 191.43 mm / 111 行 |
| 承重授权 → 实测开爪 → 撤腕确认 | 243 → 245 → 262 | 246 → 252 → 283 |
| 撤腕后独立承重 | 251 子步，1.004 s | 251 子步，1.004 s |
| 机器人碰支撑 / 去除同爪指对触碰后的自碰 | 6 / 3 行 | 0 / 0 行 |
| 躯干各段实测峰值 | 19.72° / 20.31° / 40.01° | 11.12° / 13.02° / 14.17° |
| 机械关节最小余量 | −0.00397° | −0.00826° |

B 的 31 行提前搬运统计来自被门控拦下的计划请求。该段底盘下发 XY 无位移，实测相对首行最大位移 0.67 mm，首次确认搬运是控制行 87。B 物体完成放稳，完整轨迹保真和机械限位质量门仍未全过。

右腕的活动目标到下发 FK 和下发 FK 到实测误差 P95 分别为 **1.21 mm / 0.29°**、**14.37 mm / 1.04°**。右腕与同索引源点比较为 **598.51 mm / 93.88°**，偏差主要在搬运参考和撤腕目标改写源轨迹后出现。搬运区间控制行 91–205 的右腕同索引源误差 P95 为 198.2 mm，撤腕区间控制行 247–282 大幅增加。左腕物理 P95 为 **102.89 mm / 18.97°**，比 A 的 220.62 mm / 39.44° 小，仍超过前置门槛。固定站位、撤腕期间的右腕重解会改变两臂共用的躯干，左腕当时沿用了名义计划。下一轮按共享动作进度重采样双手、物体和底盘，并比较实际站位上的局部双腕重解。保留 B 的承重、撤腕与独立放稳，再将下发关节余量与实测过冲分开查。

[物理 A 全段](neighbor-ik-ab/physics-a/source_and_sim.mp4) · [A 逐行证据](neighbor-ik-ab/physics-a/bilateral-errors.csv) · [物理 B 全段](neighbor-ik-ab/physics-b/source_and_sim.mp4) · [B 机头](neighbor-ik-ab/physics-b/robot_head.mp4) · [B 右腕](neighbor-ik-ab/physics-b/robot_wrist.mp4) · [B 逐行证据](neighbor-ik-ab/physics-b/bilateral-errors.csv) · [底盘门控读回](neighbor-ik-ab/physics-b/transport-lock.json)

### 同一物理 B 的 Episode 与回放

Agent 5 的移动观测 HDF5 读回 **94/94**，344 个执行行包含 299 个视频控制点和 45 个续跑行。相机挂载检查通过，头及右腕视频与执行行对齐。该合成圆柱场景暂无专门注册的同源相机外参。指令 HDF5 读回 **74/74**，Agent 6 用它直接恢复初态并重发 **6,715** 个 250 Hz 子步，关节、物体位姿、支撑冲量及碰撞和双指事件匹配原物理记录。这个回合可用于回放验收与故障分析。Agent 4 的正式增强和 LeRobot 训练发布等完整双腕执行保真达标后再放行。

[移动观测 HDF5](neighbor-ik-ab/physics-b/episode.hdf5) · [读回](neighbor-ik-ab/physics-b/readback.json) · [相机挂载](neighbor-ik-ab/physics-b/mounts.json) · [指令 HDF5](neighbor-ik-ab/a5a6/issued_drive_episode.hdf5) · [独立复跑比对](neighbor-ik-ab/a5a6/comparison.json)

### 同一冻结输入的复现命令

从仓根运行。R1 和 Pink 环境见 [单卡手册](../../../docs/agent3/SINGLE_GPU.md)。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
saved="$b/neighbor-ik-ab"
run=$(mktemp -d)
"$R1_PY" pipeline/agent4/test/solve_bimanual_continuity.py --mode normalized --out "$run/luna-ik"
"$R1_PY" pipeline/agent3/stage0/stage0_render.py --ik-preflight --whole-body --speed .5 \
  --prepare-first-visible-left --precomputed-ik "$saved/continuous_plan.npz" \
  --trace "$p/stage0_trace.npz" --package "$p" --video "$p/source_2x.mp4" --out "$run/preflight"
"$R1_PY" pipeline/agent4/test/audit_bimanual_cylinder_preflight.py "$p" "$run/preflight" "$run/ik.json"

for v in a b; do
  seed=()
  if [ "$v" = b ]; then seed=(--preflight-ik-seed "$saved/continuous_plan.npz"); fi
  "$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$p" "$run/physics-$v" \
    --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
    --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
    --rest-before-source-rejoin --record-issued-drives --config configs/mobile/mobile_physics_gates.json "${seed[@]}"
  "$R1_PY" pipeline/agent3/test/checks/audit_bimanual_physics.py \
    "$p/paired_targets.npz" "$run/physics-$v/multicontact_trace.npz" "$run/physics-$v/bilateral-errors.json"
  "$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$p" "$run/physics-$v" --source "$p/source_2x.mp4"
done

"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$saved/physics-b/episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$saved/physics-b/episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$p" "$saved/a5a6/issued_drive_episode.hdf5" "$run/replay"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build \
  "$p" "$saved/physics-b/evidence/multicontact_trace.npz" "$run/replay/issued_drive_replay.npz" "$run/issued.hdf5"
"$R1_PY" pipeline/agent6/test/checks/compare_issued_drive_replay.py "$run/issued.hdf5" "$run/replay-comparison.json"
~~~

## 整段合成视频与单文件回合

[整段 A/B 合成 MP4](neighbor-ik-ab/hot3d-full-ab.mp4) 全长 42.87 秒。先播放 299 行 Stage 0，再播放 344 行连续物理和片尾续跑。每一行左侧是 A、右侧是 B，两边各展示原片与仿真四视图、机头和右腕。画面按控制行比较，各自的物理时钟保存在 HDF5。

[单文件 Episode HDF5](neighbor-ik-ab/physics-b/episode-unified.hdf5) 对应同一 B 回合。现有观测结构继续保存双臂、底盘、物体、时间轴、机头和右腕观测。新增 `/issued_drives` 保存初态、6,715 条子步下发和独立复跑结果。导出核对 pair、原物理 trace 及 8 项公共信号。合并后的观测 HDF5 读回 94/94，直接重放的 13 组状态、接触和时钟数组与原独立回放逐元素一致。混入另一个回合的驱动包时导出器拒绝生成文件。恢复物理仍需要同版场景和物体资产。[身份和验证证据](neighbor-ik-ab/physics-b/unified-episode-check.json)

按 B 的搬运动作进度重算，有 150 个可比较控制行。物体误差 P95 为 206.30 mm，到对应原片路径的最短距离 P95 为 168.62 mm。右腕活动目标到下发 FK 在同一集合的 P95 为 0.27 mm。下一轮先验证搬运目标的高度补偿和固定站位时双腕的局部求解；验收同时看同索引误差、同动作进度误差、实际离台和独立放稳。[搬运分层证据](neighbor-ik-ab/physics-b/carry-progress.csv)

### 重新合成与读回

~~~bash
b=outputs/experiments/observed-hand-object-20261204
saved="$b/neighbor-ik-ab"
run=$(mktemp -d)
"$R1_PY" pipeline/agent3/test/checks/compose_bilateral_ab.py \
 "$b/preflight-bimanual-dense-preposition" "$saved/after" \
 "$saved/physics-a" "$saved/physics-b" "$run/hot3d-full-ab.mp4"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py attach \
 "$saved/physics-b/episode.hdf5" "$saved/a5a6/issued_drive_episode.hdf5" "$run/episode.hdf5"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$saved/physics-b/episode-unified.hdf5"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py \
 "$b/bimanual-dense-package-v2" "$run/episode.hdf5" "$run/issued-replay"
~~~

## 物理执行的两项独立重跑

三版共用被冻结的 299 点、两手与圆柱目标、同一连续 IK 计划和 50/40 mm 门槛。B 是已放稳的物理基准。C 只加 `--refit-passive-wrist`。当活动右腕的局部重解改写躯干时，用新下发的底盘、躯干和左腕上一实测状态补解未持物的左手。沿用左臂机械限位及相邻步长。D 只加已有的 `--scene-geometry-correction`，以沿途支撑的真实碰撞几何计算持物净空，并按支撑面验落座参考。

| 指标 | B 基准 | C 左腕局部补解 | D 局部支撑净空 |
|---|---:|---:|---:|
| 实测左腕对源轨迹 P95 | 102.89 mm / 18.97° | **16.80 mm / 7.89°** | 100.25 mm / 21.05° |
| 圆柱同搬运进度位置误差 P95 | 206.30 mm | 见逐帧表 | **50.19 mm** |
| 圆柱到原片同窗路径的距离 P95 | 168.62 mm | 见逐帧表 | **46.42 mm** |
| 承重授权 → 实测开爪 → 撤腕确认 | 246 → 252 → 283 | 242 → 245 → 299 | 252 → 254 → 270 |
| 撤腕后独立支撑 | 1.004 s | 1.000 s | 1.064 s |
| 支撑碰撞 / 非同爪指对自碰 | 0 / 0 | 0 / 0 | 0 / 0 |
| 机械关节最小余量 | −0.00826° | +0.00015° | +0.60432° |

C 采纳了 90 行左腕补解。左腕最大误差 57.40 mm / 15.67°，通过本样本预先使用的双腕误差标准中的左腕部分。撤腕延后到第一个续跑控制行。首个 C 尝试的左指接触数组引用名错误，修正后在新运行目录重跑。D 同阶段搬运比较各有 150 行，最大起始支撑离台距离从 191.43 mm 降至 104.40 mm，并保持 138 行确认搬运和放稳。D 的左腕偏差仍需处理。B 的时间记录确认搬运相位比全局回放时钟提前结束，动作进度的比较要用独立的搬运相位列。

B 与 D 的机身和右腕相机安装读回合格。机头实际看到圆柱的行数，B 搬运 111/111、释放 0/38，D 搬运 107/138、释放 0/19。下一次取景测试要从实际落点、机身光轴与双腕净空一起选择下放站位，保住承重开爪。D 的单文件 Episode 读回 96/96、指令 74/74，Agent 6 从它直接重发 6,499 个物理子步，13 组状态、接触、时钟数组和独立复跑逐元素相同。D 的 HDF5 另存搬运参考源帧及其有效位，源视频时钟和物理时间仍各自保留。

Agent 4 的现有位置增强回归重新通过，两段来源、零偏移对照、四个派生目标和错配拒收均有检查。此 HOT3D 回合的 C、D 是执行对照。正式改变物体初态或落点的增强样本，继续用通过完整门控的父回合生成，并单独验证一秒放稳和来源。

[B/D 整段对照 MP4](neighbor-ik-followup/hot3d-full-bd.mp4) · [综合数字](neighbor-ik-followup/geometry-comparison.json) · [C 逐帧双腕](neighbor-ik-followup/passive-wrist/bilateral-errors.csv) · [D 搬运进度](neighbor-ik-followup/geometry/carry-progress.csv) · [D 相机覆盖](neighbor-ik-followup/geometry/head-coverage.json) · [D 合并 Episode](neighbor-ik-followup/geometry/episode.hdf5) · [D 重放](neighbor-ik-followup/geometry/drive-comparison.json)

复用上一节的物理 B 命令，并分别追加 `--refit-passive-wrist` 或 `--scene-geometry-correction`，输出写两处空目录。用 [公共搬运对照脚本](../../../pipeline/agent3/test/checks/compare_carry_layers.py) 在同一 pair 的每个 trace 上重算动作进度误差。Agent 4 的位置变体烟测使用 `"$R1_PY" pipeline/agent4/a4_1/test/test_placement_variant.py`。

### 两项改善合跑 E

E 在同一冻结输入中同时开启自由左腕补解与局部支撑净空。圆柱与原片同搬运进度的误差 P95 为 **48.90 mm**（151 行），到同阶段原片路径的距离 P95 为 **45.48 mm**。左腕同索引实测误差 P95 为 **15.99 mm / 9.39°**，最大位置误差 35.29 mm。机械关节最小实测余量为 +0.00795°，未出现支撑碰撞或影响门控的自碰。控制行 249 承重授权、251 实测开爪、299 完成撤腕，之后独立承重 250 个子步，持续 **1.000 秒**。

右腕活动目标到下发 FK 的 P95 为 **0.39 mm / 0.26°**。右腕对原片同索引的整段误差 P95 仍为 608.93 mm，开爪、撤腕及等待区间是最大来源。左腕在原 F149 的姿态峰值为 33.58°，仍超过 25° 门槛。E 机头在搬运看到圆柱 127/139 行，释放 0/51 行。当前 E 用于回归和回放。下一轮在已确认的承重与避碰撤腕前提下，共用动作进度渐进回接双腕，单独 A/B 检查机头能否在椅面或台面下放时看清物体。只有物理、轨迹和取景验收明确后再扩大增强。

E 单文件 HDF5 保存 344 个执行行及 6,965 个物理子步，另有搬运参考帧与有效位。观测读回 **96/96**，指令 **74/74**。从合并 HDF5 直接恢复场景并重放，与同次原始指令复跑在 13 组状态、接触和时钟数组上逐元素一致。两套状态观测上的机头和腕部相机安装检查均通过。

[E 整段合成 B/E MP4](neighbor-ik-followup/hot3d-full-be.mp4) · [E 单文件 HDF5](neighbor-ik-followup/combined/episode.hdf5) · [E 分层双腕逐帧](neighbor-ik-followup/combined/bilateral-errors.csv) · [E 圆柱进度逐帧](neighbor-ik-followup/combined/carry-progress.csv) · [E 发布指标](neighbor-ik-followup/combined-comparison.json) · [E 机头覆盖](neighbor-ik-followup/combined/head-coverage.json) · [E 直接回放证据](neighbor-ik-followup/combined/attach.json)

复用本报告的物理 B 命令，在新的输出目录同时加上 `--refit-passive-wrist --scene-geometry-correction` 即可重跑 E。要读交付结果，在仓根执行以下命令。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
e="$b/neighbor-ik-followup/combined"
run=$(mktemp -d)
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$e/episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$e/episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$b/bimanual-dense-package-v2" "$e/episode.hdf5" "$run/replay"
"$R1_PY" pipeline/agent3/test/checks/compose_bilateral_ab.py \
 "$b/neighbor-ik-ab/after" "$b/neighbor-ik-ab/after" "$b/neighbor-ik-ab/physics-b" "$e" \
 "$run/hot3d-full-be.mp4" --label-a B --label-b E
~~~

## Agent 2–6 单卡复验 · 2026-12-04

以提交 8ff5a6f 的冻结双腕回合 E 为对照。场景、圆柱、双手输入、站位、机械参数和门控沿用 E。本次只重放这一个移动回合，发布结果供仿真与数据接口回归。

### Agent 2 和 Agent 3

从 150 个 HOT3D 002078 官方源帧重新运行双手映射和时间细分，生成 299 个控制点。最初 12 个源帧的左手保留遮挡标志，物理交互由右夹爪完成，左腕独立跟随。重新生成的 pair、Stage 0、初始化种子、场景几何、圆柱网格、双手参考和时间表均与冻结输入逐字节一致。物体使用源手开口生成的圆柱代理。重编码 299 帧原片的像素平均绝对差为 0.73/255，渲染与导出继续使用冻结视频及其 SHA。本轮验证的是官方坐标和冻结接触锚进入执行的路径。源视频模型和接触窗优化的全新推理留待原片链验收。[源输入与哈希复算](recheck-agent2-6-8ff5a6f/source-rebuild.json)

Stage 2 实际加载同一 pair 和双腕连续 IK 计划。SAPIEN 执行 344 行、6,965 个子步。最大实测离台净空 105.53 mm，190 行右夹爪双指接触，139 行物理搬运确认。控制行 249 承重授权、251 实测开爪、299 撤腕净空，随后 250 个子步独立支撑，满 1.000 秒。机器人碰支撑、物体碰地和计入门控的自碰均为 0，关节最小余量 +0.00795°。躯干规划使用软代价，硬投影调用 0 次，记录仍包含躯干实测验收值。30 个过早的计划搬运请求继续由实时门控处理。最终 trace SHA 与历史 E 完全相同，复查的 14 组实测、事件与时钟数组也逐元素一致。控制行与原片的对应见冻结时间表。[实际物理判定](recheck-agent2-6-8ff5a6f/physics-b/verdict.json) · [逐项对照](recheck-agent2-6-8ff5a6f/physics-comparison.json) · [时间映射](bimanual-dense-package-v2/timeline_map.npz)

右腕对原片的同索引误差在本次控制行 253（原片进度 F126.5）首次超过 100 mm。当行源目标到执行目标差 105.01 mm，执行目标到下发 FK 仅 0.18 mm，下发 FK 到实测为 12.16 mm。开爪授权后的同索引误差 P95 为 688.81 mm，主要在安全撤腕改写目标之后。左腕实测位置／姿态 P95 为 15.99 mm／9.39°，姿态峰值 33.58° 仍未过原标准。物理取放通过，原片保真和第一视角仍需要单列验收。[双腕逐行](recheck-agent2-6-8ff5a6f/bilateral-errors.csv) · [分阶段定位](recheck-agent2-6-8ff5a6f/phase-tracking.json)

### Agent 4 · 释放支撑扰动

用与本次复跑 trace SHA 一致的 E 收据，从控制行 251 的实际开爪位姿做 0 mm 与 +20 mm 竖直扰动。保留目标支撑时，两组最后一秒均有 250/250 个承重子步；移走支撑后，两组 25 步均下落 51.01 mm，拟合重力加速度约 −9.810 m/s²。A4.1 构包烟测覆盖两条原片，零偏移对照一致，四个派生目标有独立身份。错配 trace 被拒。此例验证了落座支撑与构包接口。整个 HOT3D 变体的重规划、抓放及训练准入留待后续。[落体实测与收据](recheck-agent2-6-8ff5a6f/a4-release-support.json)

首次屏蔽 GPU 的尝试在 SAPIEN RenderSystem 初始化报 invalid PCI string，未执行任何物理子步。启用同一张 Vulkan 设备后得到上述结果。

### Agent 5 · 新 Episode 与视角

从本次渲染和实测 trace 生成新的 HDF5 观测文件。96/96 项读回通过。独立 URDF FK 核验 344 个机头和右腕外参，最大位置差分别为 0.00120 mm 与 0.00097 mm。四份 MP4 各 344 帧、15 fps，均完整解码。机头和右腕是 R1 的安装机位。这个样本的注册原片相机还缺外参，左侧保留人类原片。用轨迹、投影及相机矩阵完全一致的 E 分割表重查，新 Episode 机头在搬运可见圆柱 127/139 行，释放时为 0/51 行。[HDF5 读回](recheck-agent2-6-8ff5a6f/a5-unified-readback.json) · [相机挂载](recheck-agent2-6-8ff5a6f/a6-mounts.json) · [机头覆盖](recheck-agent2-6-8ff5a6f/a6-head-coverage.json)

[左原片右黑红四视图](recheck-agent2-6-8ff5a6f/a5-compose/source_and_sim.mp4) · [机头 MP4](recheck-agent2-6-8ff5a6f/a5-compose/robot_head.mp4) · [右腕 MP4](recheck-agent2-6-8ff5a6f/a5-compose/robot_wrist.mp4) · [视频验收](recheck-agent2-6-8ff5a6f/media-validation.json)

### Agent 6 · 从合并回合恢复初态

先用新 trace 的实际下发执行独立物理回放，再合并实测观测和 250 Hz 下发。驱动包通过 74/74，单文件 Episode 通过 96/96。用这个新 HDF5 恢复初始关节、圆柱位姿和速度并重发 6,965 个子步。对比 trace 与 HDF5 两次复跑的 13 组状态、接触和时钟数组，全部逐元素相同，圆柱位姿差为 0。初次核对把合并 HDF5 单独放在上一级目录，检查器拒绝了三个缺少同目录视频的观测项。HDF5 与三个视频在同目录发布。[合并回合 HDF5](recheck-agent2-6-8ff5a6f/a5-compose/episode-unified.hdf5) · [观测读回](recheck-agent2-6-8ff5a6f/a5-unified-readback.json) · [驱动读回](recheck-agent2-6-8ff5a6f/a5-drive-readback.json) · [同驱动结果](recheck-agent2-6-8ff5a6f/a6-drive-comparison.json) · [HDF5 独立重放](recheck-agent2-6-8ff5a6f/a6-from-hdf5.json)

本轮签收冻包物理复现与仿真 Episode 交接。视野、原片保真仍未达到完整训练准入。RoboTwin 官方策略分数和真机执行留待各自的评测环境。

### 复现输入与真实物理

从仓库根运行。按照[单卡手册](../../../docs/agent3/SINGLE_GPU.md)设置 R1_PY 和 PINK_PYTHON。GPU 上的仿真、渲染及复跑串行运行。

~~~bash
set -eu
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHON="${R1_PY:?}" PINK_PYTHON="${PINK_PYTHON:?}"
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
parent="$b/neighbor-ik-followup/combined/evidence"
v=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_two_hands_upright.mp4
run=$(mktemp -d "$b/recheck.XXXXXXXX")
"$R1_PY" pipeline/agent4/test/map_observed_cylinder_bimanual.py --out "$run/native"
"$R1_PY" pipeline/agent4/test/subdivide_observed_cylinder_timeline.py \
  --package "$run/native" --source-video "$v" --out "$run/dense"
cmp "$run/dense/paired_targets.npz" "$p/paired_targets.npz"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$p" "$run/physics-b" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --rest-before-source-rejoin --record-issued-drives --config configs/mobile/mobile_physics_gates.json \
  --preflight-ik-seed "$b/neighbor-ik-ab/continuous_plan.npz" --refit-passive-wrist --scene-geometry-correction
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$p" "$run/physics-b"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$p" "$run/physics-b" \
  --source "$p/source_2x.mp4" --stage0 "$p/stage0_trace.npz"
~~~

接上面环境运行。A4 使用冻结 E 的收据，其 trace 与本次实测完全一致。Agent 5 的媒体、证据与 HDF5 放在同一回合目录。

~~~bash
"$R1_PY" -m pipeline.agent4.test.check_release_support_perturbation "$p" "$parent" \
  configs/mobile/mobile_physics_gates.json --drop-mm 20 > "$run/support.json"
"$R1_PY" pipeline/agent4/a4_1/test/test_placement_variant.py
s="$run/a5-compose"
"$R1_PY" pipeline/agent5/prepare_derived_episode.py --frozen-parent --parent-package "$p" \
  --parent-trace "$parent/multicontact_trace.npz" --stage0-trace "$p/stage0_trace.npz" \
  --source-video "$p/source_2x.mp4" --physics-dir "$run/physics-b" --output "$s"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$s" "$s/frozen" "$p/source_2x.mp4"
trace="$run/physics-b/multicontact_trace.npz"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$p" "$trace" "$run/npz-replay"
replay="$run/npz-replay/issued_drive_replay.npz"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build "$p" "$trace" "$replay" "$run/drives.hdf5"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py check "$p" "$trace" "$replay" \
  "$run/drives.hdf5" "$run/drive-readback.json"
episode="$s/episode-unified.hdf5"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py attach "$s/episode.hdf5" "$run/drives.hdf5" "$episode"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$episode"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$episode"
"$R1_PY" pipeline/agent6/test/checks/check_task_view.py "$episode" \
  "$parent/../head-visibility-e.csv" "$run/head-coverage.json"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$p" "$episode" "$run/hdf5-replay"
"$R1_PY" pipeline/agent6/test/checks/compare_issued_drive_replay.py "$episode" "$run/drive-comparison.json"
~~~

## 撤腕连续性与机头 A/B

锁定同一 HOT3D 002078 执行 pair（SHA-256 ba98dec6…88b266）、IK 种子、合成圆柱、场景、50／40 mm 门控及物理配置。A 为上一次在同机位重放且和 E 字节一致的基线。B 只打开连续撤腕与回接。C 在 B 上只打开下放阶段的机头视锥软代价。源片相机外参在此回合缺失，C 的目标来自已注册的圆柱位置和 R1 的 ZED 安装外参。

### A 与 B · 同一开爪动作下的腕部

基线控制行 253 对应原片 F126.5。当时仍在安全撤腕，第一秒独立支撑尚未完成，A 整段没有安全回接。腕点当行相对原片偏差约 105 mm，其中相邻控制点的实际命令跳变应单独量。B 从上一周期下发的腕部任务位姿做平移和旋转限步。撤腕段把原一步的平移预算拆为两步。满 1 秒独立支撑后才沿同一源参考回接。若直接线段会进入物体的留空范围，先尝试抬高绕行并检查支撑净空。

| 实测指标 | A 冻结基线 | B 连续撤腕与回接 |
| --- | ---: | ---: |
| 252→253 行活动目标／下发 FK／实测腕点步长 | 17.50／17.32／8.90 mm | 8.84／8.75／3.67 mm |
| 第 253 行原片至活动目标／实测腕点距离 | 105.01／111.48 mm | 105.57／108.47 mm |
| 承重授权 → 实测开爪 → 撤腕净空 | 249 → 251 → 299 | 249 → 251 → 298 |
| 独立承重 | 1.000 s | 1.004 s |
| 独立放稳后确认的安全回接控制行 | 0 | 32，从 312 开始 |
| 片末右腕实测到最后源目标 | 699.55 mm | 157.48 mm |
| 机器人碰支撑／物体碰地次数（按控制行） | 0／0 | 0／0 |
| 授权释放行中机头分割到物体 | 0／51 | 0／50 |

开爪前两版关节、物体、底盘和右腕的实际数组完全相同。B 回接开始后圆柱的实测平移跨度为 0，未检测到撤离后的再次触物。B 在 337 行开始有 7 行躯干实测超过原验收包络，峰值为 16.02／16.82／19.49°，机械关节仍在限位内。B 通过物理抓放并改善回接连续性，完整轨迹及躯干验收仍有缺口。

| 对照 | 左原片右黑红四视图 | 独立机头 | 独立右腕 | 双腕逐行 |
| --- | --- | --- | --- | --- |
| A 基线 | [MP4](recheck-agent2-6-8ff5a6f/a5-compose/source_and_sim.mp4) | [MP4](recheck-agent2-6-8ff5a6f/a5-compose/robot_head.mp4) | [MP4](recheck-agent2-6-8ff5a6f/a5-compose/robot_wrist.mp4) | [CSV](release-rejoin-gaze-20261204/A/bilateral-errors.csv) |
| B 连续撤腕 | [MP4](release-rejoin-gaze-20261204/B/physics/source_and_sim.mp4) | [MP4](release-rejoin-gaze-20261204/B/physics/robot_head.mp4) | [MP4](release-rejoin-gaze-20261204/B/physics/robot_wrist.mp4) | [CSV](release-rejoin-gaze-20261204/B/bilateral-errors.csv) |

[同一 pair 的逐项对照](release-rejoin-gaze-20261204/comparison.json) · [B 物理判定](release-rejoin-gaze-20261204/B/physics/verdict.json) · [B 分割可见率逐行](release-rejoin-gaze-20261204/B/head-visibility.csv)

### B 与 C · 只切换机头视锥代价

C 只在到站停稳后的连续全身下放求解中，用计划中的圆柱位置和 R1 固定安装的 ZED 光轴计算视锥软代价。机头的方向通过可用躯干与全身关节调整。B 与 C 的实测关节和物姿首次在下放的 225 行出现差异，之前逐行一致。

| 实测指标 | B 关闭机头视锥代价 | C 开启机头视锥代价 |
| --- | ---: | ---: |
| 授权释放行中机头分割到圆柱 | 0／50 | 65／65 |
| 实测开爪时圆柱可见像素 | 0 | 84 |
| 授权释放行圆柱中心的竖向像素中位数（画面高 270） | 306.40 | 280.36 |
| 承重授权 → 实测开爪 → 撤腕净空 | 249 → 251 → 298 | 238 → 243 → 302 |
| 独立承重／撤离后重新触物 | 1.004 s／0 | 1.000 s／0 |
| 计入门控的自碰／机器人碰支撑／物体碰地 | 0／0／0 | 0／0／0 |
| 机械关节最小实测余量 | +0.000194° | −0.000759°（317 行） |

C 的画面已经能看到圆柱一部分，投影中心仍在画面下沿外。C 放稳保留，但全段有 12 行躯干实测超过原包络，最小关节余量也未通过。两项改动继续作为独立开关。下一轮优先在到站候选中一起验视野、双腕净空和关节余量，再按同动作进度核对安全撤腕与源轨迹的末段，不依据单条原片调整阈值。

[C 左原片右黑红四视图](release-rejoin-gaze-20261204/C/physics/source_and_sim.mp4) · [C 独立机头](release-rejoin-gaze-20261204/C/physics/robot_head.mp4) · [C 独立右腕](release-rejoin-gaze-20261204/C/physics/robot_wrist.mp4) · [C 双腕逐行](release-rejoin-gaze-20261204/C/bilateral-errors.csv) · [C 分割可见率逐行](release-rejoin-gaze-20261204/C/head-visibility.csv) · [C 物理判定](release-rejoin-gaze-20261204/C/physics/verdict.json)

### 复现与验收

在仓库根目录根据[单卡手册](../../../docs/agent3/SINGLE_GPU.md)设置 R1_PY 和 PINK_PYTHON。两版物理和渲染串行运行。基线 A 使用上节已核对的 E 冻结初态和复现命令。

~~~bash
set -eu
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
run=$(mktemp -d "$b/release-ab.XXXXXXXX")
mkdir "$run/B" "$run/C"
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/B"
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/C" --ik-object-gaze release-frustum
"$R1_PY" pipeline/agent3/test/checks/stage2_contact_smoke.py
"$R1_PY" pipeline/agent3/test/checks/test_object_view.py "$run/C/physics/camera_poses.npz"
~~~

逐行误差表同时包含源目标到活动目标、活动目标到下发 FK、下发 FK 到实测，以及以上四层各自的相邻帧步长。释放可见率统计物理 `authorized_release` 行的实际机头分割像素，并用 trace SHA 和执行帧号对齐。

B、C 的合成四视图、独立机头和右腕均解码 344 帧，无全黑帧。[视频哈希与逐路解码](release-rejoin-gaze-20261204/media-validation.json)

## 到站前联合选位对照 · B 与 D

从 a65405f 的 B 版开始，沿用连续撤腕和同一 HOT3D 002078 pair、预检 IK 种子、抓姿及 50／40 mm 物理门控。D 只增加提前选站位的收据及其持物路线接续，源相机跟随代价和下放视锥代价均关闭。在持物搬运接续之前，B 与 D 的实际关节、底盘、物体和右腕数组逐元素相同。

### 联合预筛

先用 Pinocchio 复核两个指垫及机头外参，与 B 的记录矩阵误差在 1e-5 容差内。用同一站位比较 B 的下放起点、承重授权、实测开爪三种状态。完全保持 B 各状态的躯干时，125 个底盘 XY／航向候选中 0 个同时满足双腕与物体完整投影。预先为三个状态选定一个共用躯干姿态后，56 个通过筛选。按最小机械余量排序选出平移 **−87.5／+87.5 mm**、航向 **−15°** 的候选。静态最小机械余量 **9.60°**，目标站位世界坐标约 **[−0.0954 m, 0.1666 m, 79.98°]**。

D 从控制行 86 开始沿原持物路线平滑接入该站位，控制行 224 为计划到站点，225 行实测停稳才下放。共同躯干参考在持物阶段逐步接入全身 IK，实际关节限位仍使用机器人机械边界。

[固定躯干的第一次筛选](joint-release-station-20261204/fixed-torso-screen.json) · [采用的站位收据与双腕解](joint-release-station-20261204/station-plan.json) · [物理执行时间与站位回执](joint-release-station-20261204/D/physics/verdict.json)

### 整段物理

| 实测指标 | B 平滑撤腕，原站位 | D 联合新站位，沿用 B 撤腕 |
| --- | ---: | ---: |
| 到站停稳后的 XY／航向偏差 | 2.05 mm／0.077° | 2.08 mm／0.075° |
| 下放至开爪，右腕实测对活动目标 P95 | 12.11 mm／0.54° | 11.34 mm／0.54° |
| 下放至开爪，左腕实测对活动目标 P95 | 11.22 mm／2.92° | 8.76 mm／1.83° |
| 同阶段实测最小机械关节余量 | 6.10° | 7.41° |
| 承重授权 → 实测开爪 → 撤腕净空 | 249 → 251 → 298 | 259 → 263 → 300 |
| 从开爪起的前十个下发腕步峰值 | 8.84 mm | 8.84 mm |
| 撤离后独立承重 | 1.004 s | 1.064 s |
| 机器人碰支撑／物体碰地控制行 | 0／0 | 0／0 |
| 释放授权行有圆柱分割像素 | 0／50 | 12／42 |
| 实测开爪时圆柱像素／中心纵坐标 | 0 px／294.37 px | 131 px／253.86 px |
| 躯干三段实测绝对峰值 | 16.02／16.82／19.49° | 11.36／13.02／14.79° |

机头画面高 270 px。D 开爪时圆柱的投影中心进画面。其余释放行中有 9 行中心仍在画面内但圆柱分割为 0，中心像素被右腕、右夹爪或右臂遮挡。预筛的视锥只证明投影范围，实测分割另验光线上的遮挡。D 在撤腕的控制行 279，左臂第 2 关节下发贴机械上限，实测超出 **0.000011°**。全段严格机械限位因此仍未通过，片末右腕对源目标还有 **192.22 mm** 偏差。下一轮优先给回接末段的关节留可验证余量，并在到站评分中加入自遮挡。

| 对照 | 左原片右黑红四视图 | 独立机头 | 独立右腕 | 双腕逐帧 |
| --- | --- | --- | --- | --- |
| B 原站位 | [MP4](release-rejoin-gaze-20261204/B/physics/source_and_sim.mp4) | [MP4](release-rejoin-gaze-20261204/B/physics/robot_head.mp4) | [MP4](release-rejoin-gaze-20261204/B/physics/robot_wrist.mp4) | [CSV](release-rejoin-gaze-20261204/B/bilateral-errors.csv) |
| D 联合选位 | [MP4](joint-release-station-20261204/D/physics/source_and_sim.mp4) | [MP4](joint-release-station-20261204/D/physics/robot_head.mp4) | [MP4](joint-release-station-20261204/D/physics/robot_wrist.mp4) | [CSV](joint-release-station-20261204/D/bilateral-errors.csv) |

[逐项对照及遮挡统计](joint-release-station-20261204/comparison.json) · [D 物理逐行](joint-release-station-20261204/D/physics/contact_replay_frames.csv) · [D 机头分割逐行](joint-release-station-20261204/D/head-visibility.csv) · [两组视频解码与哈希](joint-release-station-20261204/media-validation.json)

### 复现

仓根执行。PIN_PY 指向可导入 Pinocchio、SciPy 和 trimesh 的解释器，R1_PY 和 PINK_PYTHON 按上节设置。测试中 B 和 D 的视频三路均解码 344 帧，无全黑帧。

~~~bash
set -eu
b=outputs/experiments/observed-hand-object-20261204
p="$b/bimanual-dense-package-v2"
run=$(mktemp -d "$b/joint-release-ab.XXXXXXXX")
"${PIN_PY:?}" -m pipeline.agent3.test.checks.plan_release_station \
  "$p" "$b/release-rejoin-gaze-20261204/B/physics" configs/mobile/mobile_physics_gates.json \
  > "$run/station-plan.json"
mkdir "$run/D"
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/D" --release-station-plan "$run/station-plan.json"
"$R1_PY" pipeline/agent3/test/checks/stage2_contact_smoke.py
"$R1_PY" pipeline/agent3/test/checks/test_object_view.py "$run/D/physics/camera_poses.npz"
~~~

## 遮挡选位和撤腕关节余量 · D、D-reserve 与 E

从 65590cd 的 D 版继续，三组使用同一份 HOT3D 002078 运动 pair、支撑与圆柱。D-reserve 复用 D 已定的站位，只对承重开爪后的未持物左臂加向内的控制余量，并沿上一拍解连续追踪片尾的最后有效左腕目标。E 从 D-reserve 只换成加入遮挡评分的站位。R1 的机械上下限、50／40 mm 门控和承重后才开爪的规则沿用原口径。

### 右臂遮挡与站位选择

从固定安装的机头向圆柱碰撞网格投射像素采样，沿每根命中圆柱的射线检查右臂、夹爪和腕相机的 URDF 视觉网格。D 的实测状态下，射线检测与 SAPIEN 圆柱分割在 42 个授权释放行的有无判定一致，两者均有 12 行可见。候选工位仍要通过双腕、躯干和机械余量检查。125 个候选中 56 个通过原筛选，22 个保有至少半个控制行的关节步长余量（5°）。用候选最差时刻的右臂遮挡比例排序。若只按遮挡选站，第一候选的最小预测机械余量不足 0.000001°。加入关节余量后，E 选出的世界偏移为 **−175／+87.5 mm、−15°**，预测最小余量 **5.38°**。三个站位采样时刻，E 的预测遮挡比例为 50.0%、46.8%、46.7%，原 D 站位为 54.8%、51.6%、51.1%。

[实际 D 射线与分割逐行验证](release-occlusion-margin-20261204/D-occlusion-verification.json) · [筛选收据](release-occlusion-margin-20261204/station-plan.json) · [机械余量与遮挡的选位对照](release-occlusion-margin-20261204/screen-floor-evidence.json)

### 同一 D 站位，只加撤腕余量

第 279 控制行左臂第 2 关节的 250 Hz 实测上限余量，从 −0.000011° 提升到 **+0.293°**。授权释放期该关节的最小实测余量 **+0.286°**。全段逐子步重新按 URDF 复核机械边界，D 的 43 个越限子步在 D-reserve 降到 0，最小余量 +0.001297°。第 298→299 行左腕实测步长从 66.77 mm 降到 1.35 mm。对齐各自实测开爪到撤腕净空，两个版本右腕峰值分别是 9.00 与 8.99 mm，左腕峰值从 66.77 降至 10.86 mm。D-reserve 仍在第 225 行停稳后下放，第 259 行承重授权、第 263 行实测开爪，独立放稳 **1.004 秒**。

[D-reserve 逐帧双腕](release-occlusion-margin-20261204/D-reserve/bilateral-errors.csv) · [D-reserve 物理判定](release-occlusion-margin-20261204/D-reserve/physics/verdict.json)

### 整段物理对照

| 实测指标 | D | D-reserve | E |
| --- | ---: | ---: | ---: |
| 下放开始的控制行 | 225 | 225 | 225 |
| 承重授权 → 实测开爪 → 撤腕净空 | 259 → 263 → 300 | 259 → 263 → 295 | 259 → 262 → 299 |
| 第 279 行左臂第 2 关节上限余量 | −0.000011° | +0.293° | +0.293° |
| 全段 250 Hz 机械越限子步 | 43 | 0 | 0 |
| 左腕第 298→299 行实测步长 | 66.77 mm | 1.35 mm | 0.093 mm |
| 同控制行 259–299 的机头圆柱分割 | 12／41 | 13／41 | 41／41 |
| 实测开爪至撤腕净空的机头圆柱分割 | 8／38 | 9／33 | 38／38 |
| 撤腕后独立承重 | 1.064 s | 1.004 s | 1.000 s |

E 在第 224 行的计划站位为 [−0.18290 m, 0.16657 m, 79.985°]，第 225 行实测停稳时距目标 **2.11 mm／0.087°**。实测抬升 106.78 mm，机器人碰支撑 0 行，放稳期间没有再次碰物体或闭爪。在 250 个独立承重子步内，圆柱位置漂移为 0 mm。E 全段实测机械最小余量 **+0.207°**，在第 262 行左臂第二关节。躯干三段峰值为 11.12°／13.02°／14.17°，使用原验收包络。

E 在开爪时有 150 个圆柱像素，D 为 131。圆柱仍贴近机头画面的下缘。E 的 41 个授权行里有 33 行圆柱投影中心被遮住，遮挡最多的是右臂第 5 连杆（24 行），其后是右夹爪（6 行）和腕相机（3 行）。观察到的是连续可见的部分轮廓。按 E 实测姿态再做射线检查，41／41 行与实际分割的有无一致。

**原片跟随仍有明显偏差。** 黑线是冻结的源重定向指垫目标，红线是仿真实测指垫，跨越交互窗时两者可能明显分离。E 的右腕位置 P95 在源目标→活动任务目标已有 599.53 mm，活动目标→下发 FK 为 0.47 mm，下发 FK→实测为 12.72 mm。D 的这三项是 592.74／0.43／12.62 mm。E 通过本轮的回放、放稳和限位验收，源动作保真仍需单独验。

| 实测回放 | 左原片右黑红四视图 | 独立机头 | 独立右腕 | 逐行证据 |
| --- | --- | --- | --- | --- |
| D | [MP4](joint-release-station-20261204/D/physics/source_and_sim.mp4) | [MP4](joint-release-station-20261204/D/physics/robot_head.mp4) | [MP4](joint-release-station-20261204/D/physics/robot_wrist.mp4) | [双腕](joint-release-station-20261204/D/bilateral-errors.csv) · [物理](joint-release-station-20261204/D/physics/contact_replay_frames.csv) · [分割](joint-release-station-20261204/D/head-visibility.csv) |
| D-reserve | [MP4](release-occlusion-margin-20261204/D-reserve/physics/source_and_sim.mp4) | [MP4](release-occlusion-margin-20261204/D-reserve/physics/robot_head.mp4) | [MP4](release-occlusion-margin-20261204/D-reserve/physics/robot_wrist.mp4) | [双腕](release-occlusion-margin-20261204/D-reserve/bilateral-errors.csv) · [物理](release-occlusion-margin-20261204/D-reserve/physics/contact_replay_frames.csv) · [分割](release-occlusion-margin-20261204/D-reserve/head-visibility.csv) |
| E | [MP4](release-occlusion-margin-20261204/E/physics/source_and_sim.mp4) | [MP4](release-occlusion-margin-20261204/E/physics/robot_head.mp4) | [MP4](release-occlusion-margin-20261204/E/physics/robot_wrist.mp4) | [双腕](release-occlusion-margin-20261204/E/bilateral-errors.csv) · [物理](release-occlusion-margin-20261204/E/physics/contact_replay_frames.csv) · [分割](release-occlusion-margin-20261204/E/head-visibility.csv) · [Trace](release-occlusion-margin-20261204/E/physics/multicontact_trace.npz) |

[同源控制行对照 MP4](release-occlusion-margin-20261204/media/D-vs-new-four-views.mp4) · [按实测开爪对齐的机头／右腕 GIF](release-occlusion-margin-20261204/media/D-vs-new-release-cameras.gif) · [三组同 pair SHA、各自 trace SHA 及实测指标](release-occlusion-margin-20261204/comparison.json)

### 本轮复现

仓根执行。PIN_PY 指向已安装 Pinocchio、SciPy、trimesh 和射线索引依赖的 Python。R1_PY 和 PINK_PYTHON 仍按原批次设置，运行前可先执行原报告 B／D 段恢复基线。

~~~bash
set -eu
b=outputs/experiments/observed-hand-object-20261204
pair="$b/bimanual-dense-package-v2"
run=$(mktemp -d "$b/release-occlusion-ab.XXXXXXXX")
"${PIN_PY:?}" -m pipeline.agent3.test.checks.plan_release_station \
  "$pair" "$b/release-rejoin-gaze-20261204/B/physics" configs/mobile/mobile_physics_gates.json \
  --screen-occlusion > "$run/station-plan.json"
mkdir "$run/D-reserve" "$run/E"
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/D-reserve" \
  --release-station-plan "$b/joint-release-station-20261204/station-plan.json" --reserve-passive-release-joints
bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/E" \
  --release-station-plan "$run/station-plan.json" --reserve-passive-release-joints
"$R1_PY" pipeline/agent3/test/checks/stage2_contact_smoke.py
"$R1_PY" pipeline/agent3/test/checks/test_object_view.py "$run/E/physics/camera_poses.npz"
~~~

Luna 在 dgx59 另行核对了站位收据、物理子步、独立支撑、相机外参和五路视频解码。E 的五路视频均为 344 帧，未发现全黑帧。

## 放稳后按源控制点续走撤腕

### 599 mm 从哪里开始

A 沿用 5404915 的 E 站位及场景、IK、机械边界和物理门控。B 只打开 `--replay-release-source-tail`。两组都读同一份 299 行 pair，SHA256 为 `ba98dec655ed6c3e8c95752b8fb0b3e126c2c2a7ed14ef77f8fd6a8cba88b266`。物体沿用该冻结样例的仿真圆柱。

- 官标双手与右手观察的 `T_world_from_source` 相同，线性部分奇异值为 [1, 1, 1]。Stage 0 右腕、执行 pair 和仿真读入的源腕位姿逐元素相同。早期手点映射与活动抓姿的差异另有记录，冻结 pair 相对源手直接映射的位置差 P95 为 64.66 mm。没有证据指向 Stage 2 重复缩放或世界坐标错配。
- 第 0–85 控制行，源到活动目标位置差为 0。第 86 控制行（原视频 F43）执行器锁住实测瓶系抓姿，并在原持物路径上重接物体和底盘，活动目标首次偏 **24.44 mm**。该段源到活动目标位置 P95 为 **88.23 mm**。
- 第 253 控制行（原视频 F126.5）首次超过 100 mm。实测下放和承重还在继续，源视频手已开始离开物体。第 262–298 行由开爪、撤离和独立承重门控控制，同一源行的偏差 P95 为 **683.21 mm**，全有效源行 P95 为 **599.53 mm**。A 完成一秒承重后从第 313 行回接，但片尾只剩重复的源末姿，逐步朝该末姿走，未走到便结束。
- B 保留一秒承重门控。最后释放后，从第一个位于物体安全距离之外的源撤腕点接回。上一点由实测位置、姿态、净空和持续独立支撑确认后才递增源索引。中间姿态沿用受限步长和扫掠检查。HDF5、CSV 明确记录该参考点来自 pair 的哪一行，两版均保留原同源行误差。

首轮 B 已保存物理 trace，源索引停在 255。回读显示尾段的自碰记录只有闲置左夹爪两指之间的机械接触，属于原执行验收已单列的接触。统一使用既有自碰口径，保留机器人连杆、支撑和物体的接触检查。续跑长度转为原生整数，修复首轮写 verdict 的序列化错误。复跑给每个剩余源点预留命令及实测跟随时间。

第二次 B 通过放稳门控后，按顺序实测达到源点 255–280，停在 281。用该帧实测关节、机身与物体位姿重算，第 281 点的物体球包络净空成立，夹爪和腕相机的取物桌净空仍需 **30.69 mm** 的竖直调整。最后的 B 保持源 XY 和旋转，按现有工具包络计算最低抬升量。若候选步中间扫到桌边，先原地抬升，再按同一步长限值跨过。原地抬升和修正后的候选仍接受物体和支撑检查，CSV 分开保存冻结目标误差和净空目标误差。

[首轮失败读数](release-source-phase-20261204/initial-attempt-summary.json) · [第 281 点碰撞净空复核](release-source-phase-20261204/preclearance-281.json)

### 最终 A/B 物理结果

A 完整重跑与 5404915 的 E 在共同的物理数组上逐元素相同，三路主要 MP4 的 SHA 也与 E 一致。B 在第 0–312 行的实测关节、底盘、双腕、物体和接触事件与 A 逐元素相同。B 在第 313 行才进入按源点续走的路径。

| 实测指标 | A，片尾终姿回接 | B，安全源点顺序回接 |
| --- | ---: | ---: |
| 下放 ／ 承重授权 ／ 实测开爪 ／ 撤腕净空 | 225 ／ 259 ／ 262 ／ 299 | 225 ／ 259 ／ 262 ／ 299 |
| 开爪至撤腕净空右腕最大单行步长 | 8.98 mm | 8.98 mm |
| 撤腕后独立承重和位置漂移 | 1.000 s／0 mm | 1.000 s／0 mm |
| 250 Hz 机械越限子步 ／ 支撑碰撞行 ／ 非手指对自碰行 | 0／0／0 | 0／0／0 |
| 撤腕第 279 行左臂第 2 关节实测上限余量 | +0.293° | +0.293° |
| 同源行源腕到活动目标位置 P95 | 599.53 mm | 599.53 mm |
| 从冻结 pair 实测逐点到达 | 片尾终姿未到 | 44／44，相同 pair 第 255–298 行 |
| 达到时对原位姿 P95 | — | 20.66 mm／1.58° |
| 达到时对净空目标 P95 | — | 16.12 mm／1.58° |
| 各版片末到原目标 | 163.57 mm／0.137° | 15.68 mm／0.085° |
| 各版物理时长 | 27.852 s | 37.452 s |

在 A 结束的同一物理时刻，B 正在逐点续走，离冻结源末姿还有 643.68 mm。B 的改善发生在放稳后追加的物理时间里，同源行 P95 原值保留。终态几何要求抬高 15.56 mm，B 右腕对修正目标的终态误差为 1.43 mm／0.085°。这轮确认的是安全完成源撤腕尾段。搬运期间仍有抓姿锁定、净空和底盘到站造成的轨迹偏差。净空复跑覆盖两张箱形支撑，网格支撑另需回归。

### 视频与数据

A 的机头、右腕和四视图在复跑中与 E 文件哈希一致，可使用原视频。对比视频保持相同执行行，A 播完后对照画面停在 A 的末帧。黑线为冻结 Stage 0，红线为实测指垫。主要展示机头第一视角和机器人第三视角。

| 产物 | A | B |
| --- | --- | --- |
| 左原片右黑红四视图 | [MP4](release-occlusion-margin-20261204/E/physics/source_and_sim.mp4) | [MP4](release-source-phase-20261204/B/physics/source_and_sim.mp4) |
| 独立机头 | [MP4](release-occlusion-margin-20261204/E/physics/robot_head.mp4) | [MP4](release-source-phase-20261204/B/physics/robot_head.mp4) |
| 独立右腕 | [MP4](release-occlusion-margin-20261204/E/physics/robot_wrist.mp4) | [MP4](release-source-phase-20261204/B/physics/robot_wrist.mp4) |
| 回合 HDF5 | [A](release-source-phase-20261204/A/episode/episode.hdf5) | [B](release-source-phase-20261204/B/episode/episode.hdf5) |
| 按行误差和阶段 | [CSV](release-source-phase-20261204/A/bilateral-errors.csv) | [CSV](release-source-phase-20261204/B/bilateral-errors.csv) |
| PhysX 逐行与关节子步 | [CSV](release-source-phase-20261204/A/physics/contact_replay_frames.csv) · [NPZ](release-source-phase-20261204/A/physics/multicontact_trace.npz) | [CSV](release-source-phase-20261204/B/physics/contact_replay_frames.csv) · [NPZ](release-source-phase-20261204/B/physics/multicontact_trace.npz) |
| 机头分割 | [CSV](release-source-phase-20261204/A/head-visibility.csv) | [CSV](release-source-phase-20261204/B/head-visibility.csv) |

[第一与第三视角 GIF](release-source-phase-20261204/media/head-third-person-ab.gif) · [第三视角整段 A/B MP4](release-source-phase-20261204/media/third-person-ab.mp4) · [黑红四视图整段 A/B MP4](release-source-phase-20261204/media/four-view-ab.mp4) · [对照证据](release-source-phase-20261204/comparison.json)

A、B 各有 **96 项 HDF5 读回通过，0 项失败**。主视角与右腕外参检查通过。A 三路视频各解码 344 帧，B 各 488 帧，均无全黑帧；两版在 41／41 个承重授权行可见部分圆柱。B HDF5 的源参考行和净空修正逐行与物理 trace 一致。[A 读回](release-source-phase-20261204/A/readback.json) · [B 读回](release-source-phase-20261204/B/readback.json) · [视频核验](release-source-phase-20261204/media/media-validation.json)

### 复现

从仓根运行。R1_PY、PINK_PYTHON 和原物理环境使用上述复现说明。脚本运行两个独立回放，接着将实际状态、相机、动作命令及回接时间轴写入 HDF5。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/ordered-release-ab.XXXXXXXX")
bash "$b/release-source-phase-20261204/reproduce.sh" "$run/replay"
~~~

## 搬运按源物体进度对齐

使用与 831b303 的 B 完全相同的 HOT3D pair、圆柱、支撑、R1 机械边界及 50／40 mm 物理门控。A 是 831b303 B 的完整复跑。B 开启 `--preserve-source-carry-geometry`。两组仍使用冻结的联合站位、承重开爪、实测净空和放稳后的源撤腕续跑。源视频、关节种子、场景和取放窗都沿用原输入。

### 第 86 行的偏差来源

诊断按 `carry_reference_source_frames` 采样冻结物体 6DoF。用同一个实测物体系抓姿，把活动右腕目标、最终下发 FK 和实测右腕分别还原为三个物体姿态，并与动态刚体位姿分开比较。第 86 控制行接到约第 85.11 源控制点时，A 的物体目标偏源 **15.57 mm**，其中主要是起步接实测抓姿造成的 12.88 mm 水平和 −8.74 mm 高度偏置。活动目标到下发仅 **0.074 mm**，下发到实测刚性预测约 **3.45 mm**，物体在夹爪中的相对位置差约 **0.044 mm**。上一轮同控制行右腕的 24.44 mm 是另一层量，包含持物抓姿与源手腕的差别。

A 把起步偏差和落点预悬停高度作为接缝修正逐渐混入整个源路径。139 个搬运行中，同进度源物体到活动目标位置 P95 为 50.35 mm，其中高度项约 50 mm。实际物体位置 P95 为 50.55 mm，夹持物体系滑移 P95 为 0.026 mm。B 使用源路径累计长度给两个接缝分别设平滑过渡，通过场景包络重新计算需要抬高的局部。物体系抓姿在整个搬运窗冻结。执行以同一源点序列前进，仅当上一拍的实测跟随滞后超过下一步预算时增加该行物理子步。底盘到达与下放授权仍由实测停稳决定。

### 撤腕回归检查

首个 B 验证了搬运改善和独立承重，但只走到 43 个安全源撤腕点。第 255 源点与实测物体的净空余量为 17.624 mm，仅差约 0.054 mm 就达到入口额外一步的筛选余量，尽管该姿态已经通过实际安全距离。最终用冻结落点选定具有预留余量的入段源点，再用实测物体检查强制净空。后续每次推进仍过原来的实测球包络、工具扫掠、自碰和承重检查。[首个 B 的逐阶段对照](source-carry-fidelity-20261204/first-candidate-comparison.json)

### 同动作进度的搬运结果

搬运比较取第 86–224 行共 139 对完全相同的源进度。刚性实测预测是实测腕 FK 乘以搬运起点锁定的物体系抓姿的逆。滑移为该预测与实际动态物体之差。分层 P95 单位为 mm，旋转列另列。

| 指标 | A | B |
| --- | ---: | ---: |
| 源物体到任务目标位置 P95 | 50.35 | 50.33 |
| 源物体到任务目标 XY P95 | 12.88 | <0.01 |
| 任务目标到实际下发物体位姿的位置 P95 | 0.30 | 0.35 |
| 下发到实测刚性预测的位置 P95 | 13.08 | 12.58 |
| 真实物体相对夹爪的滑移 P95 | 0.026 | 0.028 |
| 源物体到实测物体的 XY P95 | 16.04 | 9.69 |
| 源物体到实测物体的 3D P95，全搬运 | 50.55 | 49.22 |
| 源物体到实测物体的 3D P95，25%–75% 进度 | 51.72 | 33.76 |
| 源物体到实测物体的旋转 P95 | 4.50° | 0.98° |
| 实测滞后触发的减速控制行及额外物理时间 | 0／0 s | 61／2.696 s |

B 在 117／139 个配对进度点改善了实测 3D 位置误差，配对中位改善为 7.33 mm。水平和旋转目标回到了源中段几何。全搬运 3D 的高位误差主要留在当前的桌面净空和必须提前到位的悬停衔接。B 的搬运区间用时 12.012 s，A 为 9.320 s，源进度序列相同。

### 站位、放稳和撤腕验收

在最终公共逻辑上另跑的 A-check 和保留的 A 的物理 trace SHA 完全一致，也等于 831b303 的基线 B。B 的第 0–85 行实测关节、底盘、右腕、物体和实际下发与 A 一致。两组都在第 225 行实测停稳后才下放，工位误差分别为 **2.11 mm／0.087°** 和 **2.38 mm／0.081°**。机械边界在 250 Hz 回读下通过，支撑碰撞、物体碰地以及排除正常两指接触后的自碰都是 0。

| 实测物理事件 | A | B |
| --- | ---: | ---: |
| 承重授权 → 实测开爪 → 撤腕净空 | 259 → 262 → 299 | 258 → 261 → 297 |
| 独立承重窗口时长／物体位移 | 1.000 s／0 mm | 1.064 s／0 mm |
| 实测达到的源撤腕范围 | 255–298，44／44 | 255–298，44／44 |
| 片末腕点到原源目标 | 15.68 mm／0.085° | 15.58 mm／0.017° |
| 全回合物理时长 | 37.452 s | 40.008 s |

[共同逻辑上的 A-check](source-carry-fidelity-20261204/A-runtime-regression.json) · [整段验收和同进度误差](source-carry-fidelity-20261204/comparison.json)

### 视频和逐帧证据

聊天 GIF 按同一源动作进度比对搬运。整段 MP4 以共同的 PhysX 时间（15 Hz 采样，取最近一次已得到的实测状态）对比，包含局部减速以及不同结束时刻。A 在自身结束后只在并排展示中保持末帧，独立回放及 HDF5 保持各自的时钟。

[同进度第一与第三视角 GIF](source-carry-fidelity-20261204/media/carry-first-third-ab.gif) · [第一视角整段 A/B MP4](source-carry-fidelity-20261204/media/head-ab.mp4) · [第三视角整段 A/B MP4](source-carry-fidelity-20261204/media/third-person-ab.mp4)

| 证据 | A | B |
| --- | --- | --- |
| 同进度物体轨迹、姿态、滑移和减速控制行 | [CSV](source-carry-fidelity-20261204/A/carry-progress.csv) | [CSV](source-carry-fidelity-20261204/B/carry-progress.csv) |
| 双腕包含源撤腕时钟 | [CSV](source-carry-fidelity-20261204/A/bilateral-errors.csv) | [CSV](source-carry-fidelity-20261204/B/bilateral-errors.csv) |
| 控制行物理与逐子步命令、位置 | [CSV](source-carry-fidelity-20261204/A/physics/contact_replay_frames.csv) · [NPZ](source-carry-fidelity-20261204/A/physics/multicontact_trace.npz) | [CSV](source-carry-fidelity-20261204/B/physics/contact_replay_frames.csv) · [NPZ](source-carry-fidelity-20261204/B/physics/multicontact_trace.npz) |
| 回合及相机读回 | [HDF5](source-carry-fidelity-20261204/A/episode/episode.hdf5) · [检查](source-carry-fidelity-20261204/A/readback.json) | [HDF5](source-carry-fidelity-20261204/B/episode/episode.hdf5) · [检查](source-carry-fidelity-20261204/B/readback.json) |

两版 HDF5 各通过 96 项读回检查且无失败，记录的源时钟、物体系抓姿、减速子步、撤腕参考行和到达标记均与物理 trace 逐元素一致。机头和腕部相机外参检查通过，两版机头在承重授权区间分别有 41／41 与 40／40 行可见圆柱。[视频核验](source-carry-fidelity-20261204/media/media-validation.json)

### 复现

在仓根按已有方式设置 R1_PY 和 PINK_PYTHON。脚本串行完成两次独立物理回放、渲染、CSV 诊断和回合 HDF5。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/source-carry-ab.XXXXXXXX")
bash "$b/source-carry-fidelity-20261204/reproduce.sh" "$run/replay"
~~~

## 搬运高度按相邻扫掠安排

A 是从 aadf864 用原参数重跑的对照。两组使用相同 HOT3D pair、物体碰撞网格、实测锁定抓姿、工位和物理门槛。B 加 `--local-source-carry-height`，去掉落点预悬停高度沿源路径摊开的 Z 插值。保留已验证的水平和姿态接缝。按相邻两段扫掠的净空缺口计算抬升，沿用单行步长预算和最终的悬停位姿。

在 139 个搬运控制行，分别记录原轨迹入段扫掠最低净空、保证不穿透的最小抬升、达到 **50 mm 规划净空**的保守抬升，以及实际任务比该抬升多出的高度。判定每个控制点时要同时看前后相邻扫掠。第 180 行入段原轨迹净空 **54.10 mm**，当拍可保持原高，但下一段到桌边的扫掠需要在本点预留 **5.37 mm**。第 224 行的原轨迹净空约 **−0.02 mm**，最终悬停需 **50.02 mm**。全搬运中，原轨迹几何非穿透所需抬升最大为 **0.44 mm**，**45/139 行**的相邻扫掠需要给 50 mm 规划净空补高度。两项的差值来自当前安全余量。

A 有 **22 行**比相邻扫掠需求多抬 0.1 mm 以上，最多 **2.57 mm**。B 消除了这些超量，最大值低于 0.001 mm，保留了落座前的必要悬停和 **40 mm** 物理持物门槛。两组的同进度实测高度 P95 仍接近 49 mm。组间改善应看撤掉的超量，不能把悬停余量记成可去掉的路径误差。

第一个 B 能安全放稳，但实测腕离物体在撤腕判据边界之前逐渐趋近，迟到第 343 行才确认净空，导致尾段只完成 29／44 个源点。修复后，撤腕守卫在未达到净空时用原速度预算多下发一个物理子步的距离，之后仍按原实测净空、撤腕再放稳及源点复核判定。[首次 B 物理证据](local-carry-height-20261205/initial-b-comparison.json)

### 整段 A/B 验收

| 指标 | A | B |
| --- | ---: | ---: |
| 同动作进度实测 XY P95 | 9.69 mm | 9.69 mm |
| 同动作进度实测 Z P95 | 49.22 mm | 49.17 mm |
| 计划扫掠最小净空 | 50.00 mm | 50.00 mm |
| 实测扫掠最小净空 | 46.70 mm | 45.40 mm |
| 按实测到站停稳后开始下放 | 225 行 | 225 行 |
| 授权 → 实测开爪 → 撤腕净空 | 258 → 261 → 297 | 260 → 263 → 286 |
| 撤腕后独立承重／物体位移 | 1.064 s／0 mm | 1.004 s／0 mm |
| 原源撤腕点实测达到 | 44／44 | 44／44 |
| 250 Hz 机械越限子步／支撑碰撞行／门控自碰行 | 0／0／0 | 0／0／0 |
| 250 Hz 最小实测关节余量 | 0.288° | 0.026° |
| 公共释放区间 260–286 行机头见圆柱 | 27／27 | 17／27 |

两版都在第 225 行停稳下放，第 225–236 行底盘目标的平移和航向跨度为零，B 底盘实测 XY 漂移约 0.44 mm。B 圆柱开爪时有 150 个机头像素，A 为 153。B 在同区间有 10 行完全被右臂第五连杆遮挡，机头释放连续可见性退化。下一轮在其他样本上推广前，应将这个机头指标与机械余量一起回归，检查放置构型与撤腕解对视线的影响。现有门槛配置文件与冻结 pair 未修改。

[按行高度归因](local-carry-height-20261205/height-comparison.json) · [相同进度物理对照](local-carry-height-20261205/comparison.json)

### 第一视角、第三视角和数据

[同进度 GIF](local-carry-height-20261205/media/carry-first-third-ab.gif) · [第一视角整段](local-carry-height-20261205/media/head-ab.mp4) · [第三视角整段](local-carry-height-20261205/media/third-person-ab.mp4)。GIF 对齐源物体进度，整段视频按共同仿真时钟采样。A、B 的 HDF5 各 **96 项通过、零失败**，记录相机安装、源进度、抓姿、实测和撤腕时标。两组各自的控制行共 488，按原物理时间比对。

| 证据 | A | B |
| --- | --- | --- |
| HDF5 | [回合](local-carry-height-20261205/A/episode/episode.hdf5) | [回合](local-carry-height-20261205/B/episode/episode.hdf5) |
| 逐帧高度、局部净空、实测姿态 | [CSV](local-carry-height-20261205/A/carry-progress.csv) | [CSV](local-carry-height-20261205/B/carry-progress.csv) |
| 关节命令、实测接触和承重 | [Trace](local-carry-height-20261205/A/physics/multicontact_trace.npz) | [Trace](local-carry-height-20261205/B/physics/multicontact_trace.npz) |
| 机头逐行像素 | [CSV](local-carry-height-20261205/A/head-visibility.csv) | [CSV](local-carry-height-20261205/B/head-visibility.csv) |

### 复现

用 aadf864 的参数运行 A，B 使用本次代码的局部 Z 净空与实测撤腕余量。设置已有环境中的 R1_PY、PINK_PYTHON 后从仓根运行。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/local-source-height-ab.XXXXXXXX")
bash "$b/local-carry-height-20261205/reproduce.sh" "$run/replay"
~~~

完整 shell 脚本在当前源码下跑两个版本；当前公共撤腕余量修复也会应用到 A，严格复核已发布 A 的原始撤腕行为时，使用 aadf864 和该脚本的原 A 参数跑一次。上表 A 使用本轮改动前已执行的完整 trace。

需要逐项重跑表中的原始 A 时，在同一台机器使用只读输入的旧提交工作树和新输出目录。工作树仅用于保留 A 的旧撤腕控制。

~~~bash
run=$(mktemp -d "$PWD/outputs/experiments/local-height-control.XXXXXXXX")
git worktree add --detach "$run/input-code" aadf8643f40264c6c6c0626db9336fac4b62d226
mkdir "$run/A"
(
  cd "$run/input-code"
  b=outputs/experiments/observed-hand-object-20261204
  bash "$b/release-rejoin-gaze-20261204/reproduce.sh" "$run/A" \
    --release-station-plan "$b/release-occlusion-margin-20261204/station-plan.json" \
    --reserve-passive-release-joints --replay-release-source-tail --preserve-source-carry-geometry
)
~~~

## 固定工位释放构型与右臂遮挡

本次 A 的冻结 HOT3D 物理基线为 74e017c 的局部搬运高度 B。机头外参逐行与 R1 安装位姿的实测关节 FK 对齐。圆柱中心在靠近底边的区域，释放后 10 个控制行的中心射线在约 0.579 m 先命中右臂第 5 连杆，圆柱中心距机头约 0.725 m。保持光心只转相机仍会沿同一物体方向遇到连杆。

离线固定同一底盘工位，复用实际下放和释放姿态。以开爪时实测躯干为中心采样，左右臂分别拟合在同一躯干上的双腕目标。选位包含开爪后到撤腕净空的实测采样。最初按名义腕点筛选无可行候选，随后使用同一物理通过回合实际达到的两腕姿态。81 个候选中 34 个通过腕点、全轮廓与机械包络筛选，7 个满足原 5° 额外静态余量。选中候选最小预测机械余量 5.24°，两腕最大拟合残差 0.009 mm／0.036°，每个采样至少 14 条圆柱网格射线没有被右臂遮住。

执行仍以冻结 pair 和已有接触控制为准。carry 的原工位和躯干参考照旧，候选躯干参考只在实测开爪后、独立放稳确认前的撤腕区间以软代价接入。机械边界、碰撞判据及 50／40 mm 保持同一配置。

[名义双腕筛选](release-posture-20261205/commanded-wrist-rejected.json) · [拟合筛选回执](release-posture-20261205/fitted-station.json)

第一版从下放开始使用拟合躯干，实际承重授权延迟到第 305 行，开爪第 308 行，撤腕后没有完整独立支撑窗。左臂还呈微量实测越限（−0.000038°），未执行源撤腕尾段。将新构型推迟到实测开爪之后，保留基线的下放和承重求解，再复跑全段。

### HOT3D 物理 A/B

两版加载同一个冻结 pair（SHA-256 `ba98dec655ed6c3e8c95752b8fb0b3e126c2c2a7ed14ef77f8fd6a8cba88b266`）。摄像机与底盘、双腕及控制指令沿同一时钟记录。开爪前的机器人实测轨迹逐元素相同。

| 实测量 | A（74e017c） | B（开爪后调整构型） |
| --- | ---: | ---: |
| 搬运同进度 XY P95 | 9.69 mm | 9.69 mm |
| 到站停稳后开始下放 | 第 225 行 | 第 225 行 |
| 承重授权 → 实测开爪 → 撤腕净空 | 260 → 263 → 286 | 260 → 263 → 289 |
| 共同区间 260–286 行机头见圆柱 | 17/27 | 27/27 |
| 实测开爪至撤腕净空见圆柱 | 14/24 | 27/27 |
| 独立支撑、物体位移 | 1.004 s、0 mm | 1.004 s、0 mm |
| 原源撤腕点实测达到 | 44/44 | 44/44 |
| 机械越限子步、支撑碰撞行、门控自碰行 | 0、0、0 | 0、0、0 |

此前完全遮挡的 10 个控制行均可看到圆柱的一部分。按相同行号对照，第五连杆仍遮住其中 4 行的圆柱中心射线，视野离画面下缘也仍偏近。第 286 行左腕实际相对目标偏约 72 mm，活动右腕偏约 9 mm。这一结果验证了落座后调整构型与保留放稳可以同时做到，居中和撤腕时的双腕误差仍需继续联合求解。

![开爪时刻对齐的第一、第三视角 A/B](release-posture-20261205/media/release-first-third-ab.gif)

[整段第一视角](release-posture-20261205/media/head-ab.mp4) · [整段第三视角](release-posture-20261205/media/third-person-ab.mp4) · [媒体核验](release-posture-20261205/media/media-validation.json)

| 证据 | A | B |
| --- | --- | --- |
| 控制周期 HDF5 | [回合](local-carry-height-20261205/B/episode/episode.hdf5) | [回合](release-posture-20261205/B/episode/episode.hdf5) |
| 物理事件与接触 | [Trace](local-carry-height-20261205/B/physics/multicontact_trace.npz) | [Trace](release-posture-20261205/B/physics/multicontact_trace.npz) · [CSV](release-posture-20261205/B/physics/contact_replay_frames.csv) |
| 按进度搬运轨迹 | [CSV](local-carry-height-20261205/B/carry-progress.csv) | [CSV](release-posture-20261205/B/carry-progress.csv) |
| 双腕与头相机 | [机头 CSV](local-carry-height-20261205/B/head-visibility.csv) | [双腕 CSV](release-posture-20261205/B/bilateral-errors.csv) · [机头 CSV](release-posture-20261205/B/head-visibility.csv) |
| 遮挡对照 | [两版逐行 CSV](release-posture-20261205/visibility-comparison.csv) | [实测汇总](release-posture-20261205/visibility-comparison.json) |

B 的 HDF5 通过 96 项读取检查、零失败。复现时将 `PIN_PY` 指向有 Pinocchio 和 trimesh 的 Python，`R1_PY` 和 `PINK_PYTHON` 指向现有 SAPIEN 与 Pink 环境，再从仓库根目录执行。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/hot3d-release-verify.XXXXXXXX")
bash "$b/release-posture-20261205/reproduce.sh" "$run/replay"
~~~

### 跨样本回归

复用同一固定工位、检查实测腕点和机头射线的筛选。HOI4D +25 和 Chairbottle 白椅的冻结 pair 没有可用左手目标，筛选保留其非活动侧的既有位姿，只拟合有对应的右腕。两条都没有合格构型，因此保持原执行分支。历史 Chairbottle 的机头外参是光学坐标，转到 SAPIEN 相机 convention 后才进入筛选，并用同一台头相机的内参。转换后的外参逐行对回实测关节 FK。

| 固定工位筛选 | 进入腕点与视野评估 | 合格／可下发 | 最小的最坏位置／角度残差 | 目标可见射线 |
| --- | ---: | ---: | ---: | ---: |
| HOI4D +25 桌面 | 39/81 | 0/0 | 44.83 mm／40.81° | 0 |
| Chairbottle 白椅 | 12/81 | 0/0 | 201.06 mm／24.25° | 0 |

两个残差分别对各候选的全段最坏行取最小值。现有筛选要求腕点残差至多 30 mm、12°，并检查完整轮廓、机械界和角度余量。两条都无法直接复用 HOT3D 的固定工位调整。需要先在下放前扩大站位和构型的联合搜索范围，保证腕点与头相机视线的可行覆盖。

[HOI4D 筛选](release-posture-20261205/hoi4d/screen.json) · [Chairbottle 筛选](release-posture-20261205/chairbottle/screen-final.json)

Chairbottle 用原历史 A 命令在当前执行器回放 637 行。机器人实际夹起并进入搬运，第一站木椅在 F167 获得承重授权，之后没有一行实测开爪，也没有木椅重抓或白椅放稳。实测躯干仍有超原包络的时段，机械关节未越限。另一次打开既有局部场景净空修正的诊断把木椅授权推到 F176，仍然没有实测开爪。当前首个执行失败发生在木椅，白椅遮挡筛选使用有完整白椅释放的历史实测作离线参照。[同输入逐帧 CSV](release-posture-20261205/chairbottle/current-matched/physics/contact_replay_frames.csv) · [授权和输出现象](release-posture-20261205/chairbottle/current-matched/physics/contact_replay_audit.json)

重新执行当前两条对照基线时，在仓库根目录运行以下命令。两条均未下发筛选不合格的构型。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/cross-release-verify.XXXXXXXX")
cfg=configs/mobile/mobile_physics_gates.json
mapfile -t common < <(python3 -c 'import json; print(*json.load(open("configs/mobile/mobile_suite.json"))["runner_args"], sep="\n")')
ho=outputs/experiments/agent4-1-20261203/placement/hoi4d/plus25/package
ch=inputs/frozen/chairbottle/package
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$ho" "$run/hoi4d" "${common[@]}" --config "$cfg" --carry-slip-feedback --continuous-seat-ik
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$ho" "$run/hoi4d"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$ch" "$run/chairbottle" "${common[@]}" --config "$cfg"
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$ch" "$run/chairbottle"
~~~

HOI4D +25 用和筛选相同的冻结 pair，沿用已发布 C 的防滑反馈和连续下放选项，在当前公共入口完成 269 行。实测 **F181 承重授权，F184 开爪**。首次独立支撑窗 F186–191 为 0.468 秒，F193 之后另有完整的 1.000 秒独立支撑（250 个物理子步，位置跨度约 0.003 mm）。零机械关节越限、零碰撞。该次公共入口仍有 16 行抬升达标前搬运行和躯干包络超限，整体回归未通过。[逐帧 CSV](release-posture-20261205/hoi4d/current-plus25-final/physics/contact_replay_frames.csv) · [开爪审计](release-posture-20261205/hoi4d/current-plus25-final/physics/contact_replay_audit.json) · [1 秒复核与物理门槛](release-posture-20261205/hoi4d/current-plus25-final/physics/verdict.json)

## 木椅开爪执行与底盘门控回读

本轮从 00357d6 开始。冻结 pair、50／40 mm、机械关节范围和各样本原躯干包络配置沿用。旧 Chairbottle trace 中 F167 承重授权为真，瓶子相对目标竖轴倾斜 16.76°，后续 F168–189 的连续稳定计数始终为零。夹爪两侧下发均保持 4.12 mm。F167 两侧实测为 17.06／39.06 mm，仍为夹持的非对称开度。开爪前的实际稳定条件没有满足，机器没有收到张爪目标。

原姿态修正把每行实测的物体－夹爪关系与位置重新当作下一行的落座参考，实测瓶心在 F167–222 向侧面漂移约 59 mm。修正尝试在进入恢复时固定实测物体系抓姿和落座 XY，持续求解承重姿态。只有原 250 Hz 稳定和承重条件达标后才准下发开爪。逐帧表增加原片开口请求、实际允许下发、左右指驱动目标和实测回读。

HOI4D 同一冻结 +25 trace 中，F50–54 和 F59–69 的 16 行是锁定期间产生的规划平移意图。逐行已核对，这 16 行的下发 XY 步长均为 0 mm，实测单行峰值 3.344 mm，在已有 5 mm 容差内。F69 实测离台 51.86 mm；夹爪仍保持物体系抓姿，底盘等待离台状态被确认。新增按同一锁定掩码分别验收下发和实测底盘步长，硬门槛记录物理超阈值，旧的规划请求字段继续用于诊断。

[木椅旧版开爪逐帧对照](release-transport-gates-20261205/chairbottle/baseline-opening.csv) · [HOI4D 16 行底盘逐行回读](release-transport-gates-20261205/hoi4d/blocked-transport.csv)

HOI4D 同环境复跑的实测关节、物姿、底盘下发、承重和开爪事件对旧 trace 逐元素一致。16 行规划请求继续被拦，锁定期实际下发和实测超过原容差均为 0。F181 承重授权，F184 实测开爪，F193 起独立支撑 1.000 秒。原躯干包络超限仍存在，最大段角 39.55° 对应 18° 验收线。

HOT3D 002078 与 00357d6 的 B 使用相同 pair 和工位回执，488 行源时标、实际关节、物姿、底盘指令、开爪及撤腕索引逐元素一致。第 260 行承重、第 263 行实测开爪、第 289 行撤腕净空，独立支撑 1.004 秒，位置跨度为 0 mm。源撤腕行 255–298 共 44 个全部实测到达。共同释放区间 260–286 的机头仍看到圆柱 27/27 行。

[HOT3D HDF5](release-transport-gates-20261205/hot3d/candidate/episode/episode.hdf5) · [逐帧 CSV](release-transport-gates-20261205/hot3d/candidate/physics/contact_replay_frames.csv) · [机头可见性 CSV](release-transport-gates-20261205/hot3d/candidate/head-visibility.csv) · [第一视角](release-transport-gates-20261205/hot3d/candidate/media/first-person.mp4) · [第三视角](release-transport-gates-20261205/hot3d/candidate/media/third-person.mp4)

#### 木椅两次恢复诊断

旧 pair 在 F156 请求 45 mm 开口，F167 承重授权。实际下发仍为 4.12 mm。第一次固定物体系抓姿后，F168 起执行器已记录 45 mm 请求，执行准许仍为假。实测瓶子高度为 145.46 mm，当前落座姿态条件由 `atan(5 mm / 碰撞体高度)` 得到约 1.97°。在木椅授权后、重抓前，固定抓姿 A1 的最小实测倾角为 4.33°。A2 把恢复姿态的连续性参考从旧全身轨迹移到上一行下发，最小倾角降至 3.84°。两版的稳定子步仍为零，均无开爪。A2 目标到下发 FK 中位数为约 8.22 mm／4.40°；误差已在下发之前形成。第三次在同样的固定工位和物体系抓姿上，用已有末端步长限制补偿上一行实测落座位姿残差。

[固定抓姿 A1 逐帧表](release-transport-gates-20261205/chairbottle/candidate/physics/contact_replay_frames.csv)

[HOI4D HDF5](release-transport-gates-20261205/hoi4d/candidate/episode/episode.hdf5) · [逐帧 CSV](release-transport-gates-20261205/hoi4d/candidate/physics/contact_replay_frames.csv) · [第一视角](release-transport-gates-20261205/hoi4d/candidate/media/first-person.mp4) · [第三视角](release-transport-gates-20261205/hoi4d/candidate/media/third-person.mp4)

从仓根设置 `R1_PY` 和 `PINK_PYTHON` 后复跑三条。设备按可用显存选择，若单卡则串行运行。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
runner="$b/release-transport-gates-20261205/reproduce.sh"
out=$(mktemp -d "$b/release-and-transport.XXXXXXXX")
for sample in chairbottle hoi4d hot3d; do
    bash "$runner" "$sample" "$out/$sample"
done
~~~

第三次闭环补偿在 F170 获得 1.55° 倾角和 0.561 N·s 支撑冲量。当时线速度仍为 0.221 m/s，下一行倾角又升到 4.34°、支撑消失。此前的座面锚点逻辑仅凭载荷和角度即可固定实际腕点，稳定计数中断后缺少重试条件。最新代码在已经进入恢复的情况下复用原速度与位姿联合条件，开爪前失稳时继续校正。力、开口及支撑验收阈值保持一致。

`verdict.json` 顶层的 `premature_transport_frames` 和 `premature_transport_source_frames` 保留原来“规划意图”的含义，物理放行验收读取 `hard_gates` 和逐帧的 `unreleased_issued_motion`、`unreleased_measured_motion`。HDF5 提供控制行数据，250 Hz 原始驱动序列在对应回放目录的 NPZ。HOI4D 本轮头部相机的物体分割可见行是 0/269，视频和帧轴校验通过，物体可见性仍未达标。

速度约束接回后，木椅最小倾角进一步降为 1.14°，但 F171–222 几乎没有木椅承重。以 F192 为例，倾角已进入约 1.97° 验收区间，瓶底仍悬在椅面上约 2.2 mm，腕部沿 Z 的实测偏差约 +4.1 mm。这使速度恢复后的执行仍无法进入稳定承重窗。本轮最后的验证针对这个实测垂直残差，用原有步长预算补偿下放，同时保留支撑力、碰撞和双指接触读回。

#### 发布验收

补偿垂直误差后的 Chairbottle 共 637 个控制行。木椅 F167 承重授权，F168–222 有 27 行测到夹持中木椅承重，相比上一版 1 行有所增加。最小倾角 1.54°，但速度、姿态与支撑仍没有连续同时满足，稳定计数峰值为 0，未开爪、未重抓，白椅放稳未完成。机械关节未越限，机器人零支撑碰撞和零自碰，躯干仍超过原包络。这条 HDF5 是失败诊断回合。下一步应在下放前选出能把整个瓶底送到椅面、并留有躯干余量的连续构型。从实际落座姿态启动一小段独立接触回放，先证实静止承重可达，再接完整重抓。

[Chairbottle 诊断 HDF5](release-transport-gates-20261205/chairbottle/contact-depth/episode/episode.hdf5) · [逐帧 CSV](release-transport-gates-20261205/chairbottle/contact-depth/physics/contact_replay_frames.csv) · [判定](release-transport-gates-20261205/chairbottle/contact-depth/physics/verdict.json) · [第一视角](release-transport-gates-20261205/chairbottle/contact-depth/media/first-person.mp4) · [第三视角](release-transport-gates-20261205/chairbottle/contact-depth/media/third-person.mp4)

从同一最终代码重跑的 HOI4D 和 HOT3D 与本轮公开 `candidate` 的完整 NPZ 各自逐字节一致，因此使用已校验的同轨迹 HDF5 和视频。HOI4D SHA-256 为 `fd5e0aadae3cd66b49d58c944864e723243c0a66d42103e2e8203dc908b5c7ea`，HOT3D 为 `6729b01734c135cafda029b6f574916c278b58f9865687ca5f896a116ef5b7aa`。

## 木椅下放前的站位、构型与独立承重

从 0948a7b 的冻结 Chairbottle pair 和 250 Hz trace 出发。木椅源释放意图在 F156。冻结工位为世界坐标 (0.84654, 0.25219) m、270°，旧执行器实际发到 (0.65434, 1.53033) m，相距约 1.293 m。冻结包当时登记的世界路线来自历史接触锚点，原片相机路径保真度仍需另验。站位测试只比较这个冻结工位和旧下发工位，位置与偏航允许变动的配置保持原值。

在同一实测物体系抓姿上，把冻结落姿上方 50 mm 到落座按同一竖向轨迹离散成 6 个检查点。先用上一点热启动，再在同一 URDF 关节范围和躯干包络内最大化沿途余量，维持每点的腕位姿等式。冻结工位的选中轨迹最大关节步长 1.644°，最小躯干余量 1.735°，静态 FK 回投与物理 trace 同帧一致。旧下发工位的四个启动支路均无法满足腕点条件，最佳支路的最大位置残差 221.78 mm。这个收据覆盖木椅下放段的离线运动学，物理承重和碰撞需要独立查看。

先移开机器人，只在 F156 物姿验证原瓶底和木椅碰撞几何。保留木椅时末秒 250/250 个物理子步有实际承重，位置跨度 0 mm。移开木椅时，25 个子步下沉 51.01 mm，拟合重力为 −9.8101 m/s²。[站位筛选回执](wood-station-20261205/station-exact.json) · [保留与移开支撑判定](wood-station-20261205/object-only-support.json) · [逐子步 CSV](wood-station-20261205/isolated-support.csv)

![木椅静止承重和移开碰撞体的负例，两个窗口时间各自标注](wood-station-20261205/isolated-support.gif)

复建筛选回执时，从仓库根目录运行。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
"${PIN_PY:?set Python with Pinocchio and scipy}" -m pipeline.agent3.test.checks.screen_supported_station \
  inputs/frozen/chairbottle/package "$b/release-transport-gates-20261205/chairbottle/contact-depth/physics" \
  configs/mobile/mobile_physics_gates.json wooden_chair
~~~

六个候选下放检查点在 SAPIEN 中逐点核对机器人与支撑、自碰，均无碰撞冲量。这一抽查没有连接全搬运过程，带瓶动态下放与后续重抓还需回放。[候选碰撞采样](wood-station-20261205/station-collision.json)

同批用既有公共命令回归两条冻结 pair，保持 50 mm 离台、40 mm 持物门槛。HOT3D 与上批 trace 逐字节一致，27/27 行释放期机头可见、1.004 秒独立支撑和 44 个源撤腕点全部复现。HOI4D 与上批 trace 逐字节一致，16 行规划意图被拦，实测与下发都无超阈提前搬运。该 HOI4D 的旧躯干包络仍未通过。

| 回归 | HDF5 | 本轮逐帧 CSV |
| --- | --- | --- |
| HOT3D | [同 trace 回合](release-transport-gates-20261205/hot3d/candidate/episode/episode.hdf5) | [接触与执行](wood-station-20261205/hot3d/physics/contact_replay_frames.csv) · [机头可见性](wood-station-20261205/hot3d/head-visibility.csv) |
| HOI4D | [同 trace 回合](release-transport-gates-20261205/hoi4d/candidate/episode/episode.hdf5) | [接触与底盘](wood-station-20261205/hoi4d/physics/contact_replay_frames.csv) |

### 冻结路线的整段物理回放

通过瓶底独立承重和候选碰撞抽查后，用现有 Stage 2 入口接入零站位偏移的收据。第 38 行真实离台后进入搬运，F131 到目标工位停稳后开始下放。此时底盘到目标的 XY 差为 0.354 mm、偏航差 0.0355°。F156 的右腕目标到下发 FK 误差约 0.03 mm／0.06°，下发到实测约 2.24 mm／0.75°。瓶心高度仍比原落姿高约 7.0 mm。木椅窗口 F150–222 只有 2 行夹持中承重证据，承重授权与实测开爪均为零，因此没有完成木椅重抓或白椅放稳。全段机器人零支撑碰撞及门控自碰，F82 实测机械余量最低 −0.0042°，躯干也曾超包络。候选终点的离线余量不能代替整段限位检查。

[运行收据](wood-station-20261205/station-runtime.json) · [回放判定](wood-station-20261205/continuous/physics/verdict.json) · [逐帧 CSV](wood-station-20261205/continuous/physics/contact_replay_frames.csv) · [回归校验](wood-station-20261205/regression.json)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-station-20261205"
out=$(mktemp -d "$b/wood-station-replay.XXXXXXXX")
bash "$d/reproduce-continuous.sh" "$out" "$d/station-runtime.json"
~~~

Chairbottle 本次整段的 HDF5 通过 105 项读取检查，任务仍判失败。[诊断 HDF5](wood-station-20261205/continuous/episode/episode.hdf5) · [机头第一视角](wood-station-20261205/continuous/media/first-person.mp4) · [第三视角](wood-station-20261205/continuous/media/third-person.mp4)

### 带夹爪的固定工位承重探针

保持固定底座和选中末点的实测物体系抓姿，沿用正式执行器的驱动增益，运行 500 个 PhysX 子步。瓶与双指末秒 250/250 子步持续接触，木椅末秒实际承重冲量为零。早期记录到瓶与夹爪本体碰撞冲量约 0.238 N·s，最后瓶身相对初始落姿倾斜 10.85°，腕点相对已设目标偏 28.88 mm。这个探针从种子姿态开始，整段回放还包含在途跟随与真实握持形成。两条证据都指向瓶底交接尚未解决。应先查物体系抓姿在夹爪本体与指垫之间的几何净空，再从新的可承重种子验证连续放置。[静态探针判定](wood-station-20261205/station-static-runtime-r2.json) · [500 子步接触 CSV](wood-station-20261205/station-static-runtime-r2.csv)

~~~bash
d=outputs/experiments/observed-hand-object-20261204/wood-station-20261205
tmp=$(mktemp -d)
"${R1_PY:?set Python with SAPIEN}" "$d/reproduce_static_runtime.py" "$d/station-exact.json" "$tmp/trace"
~~~

## 木椅握姿变化、瓶底净空和带夹爪下放

从 44b0abb 的整段记录独立重发 13,105 个 250 Hz 子步。用原初态、pair 和驱动，逐元素核对关节、物姿、双指冲量和支撑冲量，再按源帧加入右夹爪本体冲量、瓶底与木椅碰撞面间隙、瓶与腕部实测相对姿态。瓶底间隙按实测物体凸包在椅面上的 XY 覆盖取最高三角形顶点，是保守的几何量。承重判定使用实际冲量。

| 源帧 | 瓶底净空 | 瓶身倾角 | 相对原搬运抓姿变化 | 木椅承重冲量 |
| --- | ---: | ---: | ---: | ---: |
| F156 | 4.58 mm | 20.44° | 11.47 mm／20.71° | 0 |
| F192 | 2.80 mm | 20.39° | 11.52 mm／20.71° | 0 |
| F222 | 0.022 mm | 19.52° | 11.43 mm／20.72° | 0.01755 N·s |

80 行木椅区间没有测到夹爪本体碰瓶冲量。F156 双指冲量 3.270／3.546 N·s，测得腕点相对目标的偏差约 2.21 mm。实际物体在夹持中已换了相对姿态。整个窗口只有 3 行有木椅冲量，实测开爪为零。前一轮在另一个种子姿态测到的夹爪本体接触，在本次整段实际状态中未复现。[逐帧接触、净空和物体系变化](wood-grasp-20261205/handoff.csv) · [独立重放判定](wood-grasp-20261205/handoff.json)

固定原木椅世界工位并沿用原落姿。筛选器使用经双指接触和到站回读确认的源开爪时刻的 (T_{	ext{object}ightarrow	ext{pad}}) 重建 6 个下放点。选中解按原机械限位和躯干包络求出，离线最小躯干余量约 0.386°，最大相邻关节步长约 1.410°。其连续执行、承重、开爪和限位仍按物理实测验收。[更新的下放筛选回执](wood-grasp-20261205/registered-grasp-screen.json)

### 带夹爪下放 A/B

两版使用同一更新收据、原木椅站位、冻结物姿、控制时序和驱动增益。筛选同时保留躯干余量和机械余量，最小均为约 0.379°，最大相邻关节步长约 1.373°。在 SAPIEN 中按正式执行器的被动力补偿步进。B 只有在支撑平均载荷连续三个控制块满足原重量分数时复用原卸力曲线，夹爪目标开度保持闭合，原姿态、速度和实际承重门都通过后才允许打开。另保留早期未使用正式动力步进的探测记录，只使用下面两条同输入对照作结论。

| 250 Hz 单测 | A 恒定夹持力 | B 支撑后逐步卸力 |
| --- | ---: | ---: |
| 末秒达到承重阈值 | 250/250 子步 | 250/250 子步 |
| 末帧倾角 | 9.41° | 5.98° |
| 末帧线速度与旋转边缘速度之和 | 0.08235 m/s | 0.00094 m/s |
| 最大连续全条件稳定子步 | 0 | 0 |
| 授权与实测开爪 | 各 0 | 各 0 |
| 机器人碰撞与夹爪本体冲量 | 各 0 | 各 0 |
| 实测最小机械余量 | −0.00130° | −0.00130° |

B 改善了卸力后的速度和倾角，倾角仍高于本瓶由原静置跨度及碰撞体高度得出的约 1.97° 要求。因此两版均判失败，没有授权开爪。按先通过单测的顺序，本轮未启动木椅重抓和白椅放稳。单测 HDF5 标记固定工位诊断，同时保存 250 Hz 指令、实测关节、物姿和接触，不能视为成功示范。

| 瓶底诊断 | 动图 | HDF5 | CSV |
| --- | --- | --- | --- |
| A 恒定夹持力 | [物理视角](wood-grasp-20261205/matched-constant-force/lower.gif) | [下放](wood-grasp-20261205/matched-constant-force/lower.hdf5) | [每子步](wood-grasp-20261205/matched-constant-force/lower.csv) |
| B 载荷建立后卸力 | [物理视角](wood-grasp-20261205/supported-unload/lower.gif) | [下放](wood-grasp-20261205/supported-unload/lower.hdf5) | [每子步](wood-grasp-20261205/supported-unload/lower.csv) |

### 原限位回归与复现

HOT3D 和 HOI4D 的回放 trace 和判定与上一轮逐字节一致。HOT3D 验 27/27 行机头可见、1.004 秒独立放稳和 44 个撤腕点。HOI4D 的 16 行规划意图被锁定，实际下发和实测提前搬运均为零，旧躯干包络失败仍在。冻结输入和 50/40 mm 未改。[回归判定](wood-grasp-20261205/regression.json) · [HOT3D HDF5](release-transport-gates-20261205/hot3d/candidate/episode/episode.hdf5) · [HOI4D HDF5](release-transport-gates-20261205/hoi4d/candidate/episode/episode.hdf5) · [HOT3D 逐帧 CSV](wood-grasp-20261205/hot3d/physics/contact_replay_frames.csv) · [HOI4D 逐帧 CSV](wood-grasp-20261205/hoi4d/physics/contact_replay_frames.csv)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-grasp-20261205"
p=inputs/frozen/chairbottle/package
cfg=configs/mobile/mobile_physics_gates.json
source="$b/wood-station-20261205/continuous/physics"
run=$(mktemp -d "$b/wood-grasp-replay.XXXXXXXX")
"${R1_PY:?set SAPIEN Python}" pipeline/agent6/test/checks/replay_issued_drive.py "$p" "$source/multicontact_trace.npz" "$run/independent"
"$R1_PY" -m pipeline.agent3.test.checks.audit_support_handoff "$p" "$source/multicontact_trace.npz" "$run/independent/issued_drive_replay.npz" wooden_chair "$run"
"${PIN_PY:?set Pinocchio Python}" -m pipeline.agent3.test.checks.screen_supported_station "$p" "$source" "$cfg" wooden_chair --measured-grasp >"$run/station.json"
PYTHONPATH="$PWD" "$R1_PY" "$d/seeded_lower.py" "$p" "$source/multicontact_trace.npz" "$cfg" "$run/station.json" "$run/A"
PYTHONPATH="$PWD" "$R1_PY" "$d/seeded_lower.py" "$p" "$source/multicontact_trace.npz" "$cfg" "$run/station.json" "$run/B" --supported-unload
~~~

对 B 末态再做了一次原工位直立落姿筛选。使用实际低速承重时的物体系握姿，保持瓶底落点和原包络，分别从实测关节及三个已有可行支路起步。四组末点解均未达原姿态条件，最小角残差约 6.06°。这是局部分支搜索的结果，可用于决定下一轮优先重做有物理依据的瓶系夹持与站前下放构型联合解。[末态直立筛选](wood-grasp-20261205/loaded-upright-screen.json)

## 木椅瓶底法向筛选与地面物理核查

本轮从 `8ec1ee4` 重跑，冻结 Chairbottle pair、木椅世界工位及原验收门槛。50/40 mm 分别用于实际离台和搬运保持，两项均未变。原物体路径、支撑 ID 与工位均保留。

### HOT3D 与 HOI4D 物理回归

两条各自的 trace、verdict 和逐帧审计均与上一轮逐字节一致。接入到站握姿重解后又复核相同输入，三个哈希均复现。HDF5 沿用已经写入相同 trace SHA-256 的回合，本轮重新生成逐帧 CSV。HOT3D 的机头可见像素逐帧重新计算，CSV 也与上次一致。

| 样本 | 判定 | 证据 |
| --- | --- | --- |
| HOT3D | 承重后开爪，独立支撑 1.004 s，F255–298 共 44 个撤腕点全部执行。机头放置段 27/27 帧看到圆柱。 | [判定](wood-normal-20261205/hot3d/physics/verdict.json) · [CSV](wood-normal-20261205/hot3d/physics/contact_replay_frames.csv) · [HDF5](release-transport-gates-20261205/hot3d/candidate/episode/episode.hdf5) |
| HOI4D | 提前搬运门控通过。16 行规划意图被拦截，实际下发 0 行，实际提前运动 0 行。旧躯干验收失败仍在。 | [判定](wood-normal-20261205/hoi4d/physics/verdict.json) · [CSV](wood-normal-20261205/hoi4d/physics/contact_replay_frames.csv) · [HDF5](release-transport-gates-20261205/hoi4d/candidate/episode/episode.hdf5) |

[哈希与回读核对](wood-normal-20261205/regression.json)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/wood-normal-replay.XXXXXXXX")
for sample in hot3d hoi4d; do
  bash "$b/release-transport-gates-20261205/reproduce.sh" "$sample" "$run/$sample"
done
~~~

### 地面渲染与 PhysX 碰撞分开验证

`final_scene_world.glb` 的 `floor_0` 位于世界 z=0。两把椅子的同名视觉结点和各自 OBJ 碰撞体的最低顶点也都在 z=0，木椅和白椅分别使用 8,902 与 19,074 个三角面。由 [Stage 2 建场](../../../pipeline/agent3/stage2/replay_multicontact.py#L284) 加载为静态非凸三角网格；本轮瓶体以冻结的碰撞网格建凸体并作为有质量的动态刚体。桌面和椅面都走 mesh 路径。 双向最近顶点检查显示，木椅碰撞的局部坐面修补比同位置显示网格最高差约 7.85 mm，差异集中于 z=218–230 mm；白椅在数值精度内重合。两椅脚部最低点仍共用同一地面坐标。

旧渲染同时画了仿真默认地板与重建地板。冻结 F150 的关节和相机，低视角有 19,447 个原本被默认地板覆盖的像素恢复显示 GLB，斑纹消失。渲染器只在 GLB 含平齐的地板结点时，把默认视觉地板换成 1 mm 下方的垫底层，继续填充重建地板范围外的画面。A/B 核对 PhysX 地面碰撞体仍是同一个零高平面。两个视角都没有步进，接触判定来自独立物理探测和完整回放。[同相机前后图](wood-normal-20261205/floor-validated/floor-render-ab.png) · [像素与碰撞平面](wood-normal-20261205/floor-validated/floor-render-ab.json) · [验证入口](../../../pipeline/agent3/test/checks/check_floor_render_overlap.py)

SAPIEN 按 250 Hz 步进物体、机器人关节和接触。现有 R1 底盘的 x/y/yaw 属于 PhysX 中的平面关节，高度和俯仰由固定根约束。可核对轮侧与地面几何和接触。轮载、悬架以及自由车身竖向动力学没有在这一配置中建模。需要验证椅面落座时，用原片注册后的局部座面、实测瓶底法向、冲量、开爪读回和独立放稳。若需要精确复现家具外形、检查腿部绕行或真实轮地运动，再引入实测尺寸或有来源的 CAD，同时锁定米制配准并复核碰撞。单独换更细的网格无法校正世界坐标偏移。[建场和根约束](../../../pipeline/shared/cb_large_range_sim.py#L66) · [地面与步长](../../../pipeline/shared/robotwin_r1_duck_grasp.py#L126)

固定木椅工位另外运行了物理地面探针。三只轮的地面接触候选分离量 **+9.222 至 +9.226 mm**，五步内根位移为 0 mm，也没有机器人与椅子的接触点。PhysX 的接触候选可出现在正分离量内，不能凭候选数量判轮子已经压地。轮底对齐是 R1 资产和根高的问题；画面的地板重叠与这 9.22 mm 是两个独立的问题。木椅存在时瓶子连续 500 步有承重记录。移除木椅后 0.1 s 下落约 51.0 mm，拟合重力为 −9.8100 m/s²。[地面探针](wood-normal-20261205/floor/floor_diagnosis.json) · [承重 CSV](wood-normal-20261205/floor/bottle_on_wood.csv) · [移除支撑 CSV](wood-normal-20261205/floor/bottle_freefall_25steps.csv)

独立轮底探针从 URDF 碰撞 STL 的实际最低点推得诊断根高偏移 −9.22219 mm。三轮几何间隙缩小至 0–0.004 mm，仍测不到轮地载荷，符合固定根运行模式。最低其他碰撞形状仍高于地面约 69.98 mm。本轮未把诊断偏移写入机器人标定。接回运动学时，根高、腕部和相机外参的世界坐标、起停转场净空都要同批重验。[原轮与几何贴地对照](wood-normal-20261205/floor/wheel_base_offset.json) · [逐轮 CSV](wood-normal-20261205/floor/wheel_base_offset.csv)



~~~bash
b=outputs/experiments/observed-hand-object-20261204
run=$(mktemp -d "$b/floor-underlay-check.XXXXXXXX")
"$R1_PY" pipeline/agent3/test/checks/check_floor_render_overlap.py \
  inputs/frozen/chairbottle/package \
  "$b/wood-station-20261205/continuous/physics/multicontact_trace.npz" \
  wooden_chair "$run/ab"
"$R1_PY" "$b/wood-normal-20261205/floor/floor_probe.py" --out "$run/scene-floor"
"$R1_PY" "$b/wood-normal-20261205/floor/wheel_base_offset_check.py" --out "$run/wheel-base-offset.json"
~~~

冻结工位整段 trace 已用改后的渲染器重新出片，共 637 行，37 个同源注册相机行。图示片段取木椅下放，保留原次物理失败标签。[机头与第三视角 GIF](wood-normal-20261205/frozen-replay-media/wood-head-third.gif) · [独立机头](wood-normal-20261205/frozen-replay-media/robot_head.mp4) · [独立第三视角](wood-normal-20261205/frozen-replay-media/third-person.mp4) · [原轨迹 HDF5](wood-station-20261205/continuous/episode/episode.hdf5)

### 木椅真实底面与夹持姿态对照

用原工位和上一轮已经冻结的夹持关系重跑 1,517 个 PhysX 子步，读 PhysX 实际加载的瓶底凸包三角面，局部外法向为 `[0, 0, -1]`。按原口径，瓶底最终相对竖直倾斜 5.984°，超过约 1.97° 的静置斜率门槛。末步从支持冲量加权得到的接触法向相对竖直倾斜 6.427°，瓶底与这个接触法向只差 0.576°。加权接触点与碰撞台面上一条平面三角形和斜三角形的共有边对齐，最近距离不足 0.001 mm。这里要区分实际接触法向和单个三角面的几何法向。

末帧承重冲量约 0.00251 N·s，仍测到左右指接触。整个受控下放没有授权开爪。第 510 子步右臂第六关节实测超限 0.00130°，下发仍在机械限位内。单测保持未通过。[判定](wood-normal-20261205/measured-bottom-normal/lower.json) · [HDF5](wood-normal-20261205/measured-bottom-normal/lower.hdf5) · [250 Hz CSV](wood-normal-20261205/measured-bottom-normal/lower.csv) · [带夹爪 GIF](wood-normal-20261205/measured-bottom-normal/lower.gif)

用同一把椅子做两次无机器人对照。从原定直立落姿开始，物体横移峰值约 0.029 mm；从实测夹持末态开始，瓶子会自行回正，但横移峰值达 13.02 mm。两个工况最终一秒都达到 250/250 子步承重且位置跨度 0 mm。后一项说明当前夹持末态在撤掉约束后仍会重新落座，不能当作受控开爪已经通过。[两起点独立物理数据](wood-normal-20261205/free-seat/free-seat.csv) · [判定](wood-normal-20261205/free-seat/free-seat.json)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
p=inputs/frozen/chairbottle/package
d="$b/wood-normal-20261205"
r="$b/wood-grasp-20261205"
run=$(mktemp -d "$b/wood-bottom-normal-replay.XXXXXXXX")
PYTHONPATH="$PWD" "$R1_PY" "$r/seeded_lower.py" "$p" \
  "$b/wood-station-20261205/continuous/physics/multicontact_trace.npz" \
  configs/mobile/mobile_physics_gates.json "$r/grasp-with-headroom.json" \
  "$run/held" --supported-unload --collider-bottom-normal
PYTHONPATH="$PWD" "$R1_PY" "$d/check_unheld_pose.py" "$p" \
  "$r/grasp-with-headroom.json" "$run/held/lower.hdf5" "$run/unheld"
~~~

### 首次离台握姿的单测放行

在旧回放的第一次真实搬运确认处从同一瓶与指垫读回对象局部抓姿，筛出 F46 抓姿在原木椅站位可接续的六个下放点。固定站位三条候选通过离线门控，选中支路最大相邻关节变化 1.4175°。单测初始化到这一握姿的高位，按原控制步长下放和卸力，验实测力、关节、开口和瓶底法向。[连续 IK 收据](wood-normal-20261205/first-pickup-screen.json)

| 250 Hz 事件 | 实测证据 |
| --- | --- |
| 子步 788，连续承重后授权 | 双指冲量 0.00299／0.00397 N·s，支撑冲量 0.00598 N·s。瓶底法向偏离竖直 0.985°、偏离支撑接触法向 0.985°。 |
| 子步 800，开爪实测 | 双指接触清零，支撑冲量仍有 0.00294 N·s。开爪后到末段峰值位移 0.538 mm。 |
| 子步 815 到 1064，独立支撑 | 连续 250 步，跨度 0.135 mm。末态瓶底相对竖直 0°，无机器人与支撑碰撞，原机械与躯干验收均通过。 |

接触法向随受力三角面和接触点改变。末帧实测接触法向约倾斜 11.43°，同时瓶底保持直立且支撑通过。放置口径使用瓶底相对重力的角度，接触相对角单独保留供排查。[判定](wood-normal-20261205/first-pickup-lower/lower.json) · [HDF5](wood-normal-20261205/first-pickup-lower/lower.hdf5) · [CSV](wood-normal-20261205/first-pickup-lower/lower.csv) · [带夹爪物理 GIF](wood-normal-20261205/first-pickup-lower/lower.gif)

单测通过验证原站位存在一条可安全下放并开爪的动态轨迹。阶段覆盖从持物高位开始，首抓与实际搬运期间的滑移仍需整段验证。连续回放沿用实际夹持和门控，把筛中的构型作为进站、下放软参考。[连续回放输入](wood-normal-20261205/first-pickup-runtime.json)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-normal-20261205"
p=inputs/frozen/chairbottle/package
cfg=configs/mobile/mobile_physics_gates.json
source="$b/wood-station-20261205/continuous/physics"
run=$(mktemp -d "$b/wood-pickup-replay.XXXXXXXX")
"${PIN_PY:?set Python with Pinocchio}" -m pipeline.agent3.test.checks.screen_supported_station \
  "$p" "$source" "$cfg" wooden_chair --pickup-grasp >"$run/pickup.json"
PYTHONPATH="$PWD" "$R1_PY" "$b/wood-grasp-20261205/seeded_lower.py" \
  "$p" "$source/multicontact_trace.npz" "$cfg" "$run/pickup.json" \
  "$run/lower" --supported-unload --collider-bottom-normal
bash "$b/wood-station-20261205/reproduce-continuous.sh" "$run/continuous" "$d/first-pickup-runtime.json"
~~~

### 整段回接对照

只将筛中的进站与下放躯干软参考接入原公共执行入口，重跑 637 行、13,132 个 250 Hz 物理子步。F131 到站下放时实测 XY 距固定工位约 0.385 mm。已发生离台和搬运，没有实际开爪或放稳。F130 到站时，瓶系握姿相对搬运锚已偏移 17.82 mm／21.81°；F156 的瓶底倾角仍约 18.74°。实测躯干和机械验收也未通过。重抓和白椅没有真实事件。单测中从已夹持高位开始的成功不能证明首抓和搬运能接同一握姿。

[现场 HDF5](wood-normal-20261205/first-pickup-continuous/episode/episode.hdf5) · [105 项读回](wood-normal-20261205/first-pickup-continuous/readback.json) · [逐帧 CSV](wood-normal-20261205/first-pickup-continuous/physics/contact_replay_frames.csv) · [判定](wood-normal-20261205/first-pickup-continuous/physics/verdict.json) · [实测机头](wood-normal-20261205/first-pickup-continuous/episode/robot_head.mp4) · [右腕](wood-normal-20261205/first-pickup-continuous/episode/robot_wrist.mp4)

相机和 HDF5 可用同一批次的 `pack-continuous.sh` 从已验收的完整 trace 重建。它也用于导出已正确执行但任务未通过的诊断回合。

### 瓶颈网格候选与到站实测握姿

从原片抓取的已双指接触位置确定局部截面。五个绕进爪轴的候选宽度约 32.8–33.0 mm，表面法向与闭合轴对齐度约 0.97–1.00。原接近 IK 通过。用冻结木椅工位、原限位与共用求解器复验，选出接近与连续下放都可达的一条，最大相邻关节变化 1.517°、离线最小躯干余量 2.442°。该候选的实际带夹爪单测最终瓶底倾角仍为 20.25°，没有连续稳定承重和开爪，未采纳该候选。这个对照说明对向表面和可达解需要通过动态试夹、试抬和落座才能放行。[网格和接近检查](wood-normal-20261205/pregrasp/mesh-contact-screen.json) · [候选打分](wood-normal-20261205/pregrasp/mesh-grasp-screen.json) · [判定](wood-normal-20261205/pregrasp/lower/lower.json) · [HDF5](wood-normal-20261205/pregrasp/lower/lower.hdf5) · [CSV](wood-normal-20261205/pregrasp/lower/lower.csv)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-normal-20261205"
probe=$(mktemp -d "$d/pregrasp-replay.XXXXXXXX")
cp "$d/pregrasp/"screen*.py "$probe/"
"$R1_PY" "$probe/screen_contacts.py"
"${PIN_PY:?set Python with Pinocchio}" "$probe/screen_mesh_candidates.py"
PYTHONPATH="$PWD" "$R1_PY" "$b/wood-grasp-20261205/seeded_lower.py" \
  inputs/frozen/chairbottle/package \
  "$b/wood-station-20261205/continuous/physics/multicontact_trace.npz" \
  configs/mobile/mobile_physics_gates.json "$probe/mesh-grasp-with-headroom.json" \
  "$probe/lower" --supported-unload --collider-bottom-normal
~~~

重新在到站停稳时使用 F130 实测瓶系握姿计算下放目标，同时启用连续落座 IK，保存原搬运锚以衡量滑移。F156 瓶底的对地倾角由 18.74° 降到 4.86°，出现目标支撑冲量的行数由 10 增至 72。F159 成立的是承重授权，F160 的开爪请求是每指 45 mm。原位置、速度和承重连续条件没有同时满足，开爪实际执行许可始终为 0，下发仍为每指 4.12 mm。因此实际开爪、重抓和白椅放稳仍为 0。[逐帧 CSV](wood-normal-20261205/arrival-grasp-continuous/physics/contact_replay_frames.csv) · [判定](wood-normal-20261205/arrival-grasp-continuous/physics/verdict.json) · [HDF5](wood-normal-20261205/arrival-grasp-continuous/episode/episode.hdf5) · [105 项读回](wood-normal-20261205/arrival-grasp-continuous/readback.json) · [实测机头](wood-normal-20261205/arrival-grasp-continuous/episode/robot_head.mp4) · [右腕](wood-normal-20261205/arrival-grasp-continuous/episode/robot_wrist.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-normal-20261205"
run=$(mktemp -d "$b/wood-arrival-replay.XXXXXXXX")
bash "$d/reproduce-arrival.sh" "$run/arrival" "$d/first-pickup-runtime.json"
bash "$d/pack-continuous.sh" "$run/arrival"
~~~

### 连续承重后先卸力的整段对照

在同一回放打开显式收据选项 `transfer_before_upright`，复用原连续承重帧数触发夹持力渐降。夹爪目标仍保持闭合，保留原放置倾角、速度、连续支撑和开爪逻辑。重复两次实测轨迹哈希一致。木椅区 53 行将夹持力低于 28 N，最低 0.785 N；有实测承重的行数从 72 增至 80，承重侧在 F158 授权。稳定条件连续子步仍为 0，开爪许可和实际开爪均为 0。此模式是显式对照，默认运行沿用原配置。两次回放皆未执行到木椅重抓、白椅放稳。

下一次筛选应把抓取窗口、真实试抬、等速保持到目标工位的握姿变化和下放 IK 放进同一个候选验收。只有从实际搬运末态仍能复现单测放置，才允许进入多次取放。先用同输入验证真实闭爪后的保持窗口，保留原工位、源物体路和 50/40 mm 门控。环境独立使用有米制配准的局部座面、悬空和轮地探针。

[逐帧 CSV](wood-normal-20261205/early-unload-verified/physics/contact_replay_frames.csv) · [判定](wood-normal-20261205/early-unload-verified/physics/verdict.json) · [HDF5](wood-normal-20261205/early-unload-verified/episode/episode.hdf5) · [读回](wood-normal-20261205/early-unload-verified/readback.json) · [独立机头](wood-normal-20261205/early-unload-verified/episode/robot_head.mp4) · [独立第三视角](wood-normal-20261205/early-unload-verified/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-normal-20261205"
run=$(mktemp -d "$b/wood-unload-replay.XXXXXXXX")
bash "$d/reproduce-arrival.sh" "$run/continuous" "$d/early-unload-runtime.json"
bash "$d/pack-continuous.sh" "$run/continuous"
~~~

## 2026-12-06 · 试抬、到站握姿与连续下放联合验收

冻结 Chairbottle 的 pair、碰撞几何、木椅世界工位和源时间轴。从 `a7a5ca2` 开始，用实际下发驱动和 250 Hz 关节 readback 重算指垫 FK，逐源帧对齐已存指垫。下表的握姿误差是同一瓶坐标内的 `T_object_pad` 相对 F37 末测量值。5 mm 和约 1.97° 来自原静置跨度和瓶碰撞体高度，仅作为对照中的变化带。物理离台／保持门仍为 50／40 mm。

| 时间 | 实测瓶系握姿变化 | 当时状态 |
| --- | --- | --- |
| F38 末 | 2.85 mm／0.75° | 存活握姿已经偏离，相应底盘仍未下发搬运步进。 |
| F39 子步 11（从零计） | 1.52 mm／2.02° | 第一次超出约 1.97° 的比较带。 |
| F44 子步 2（从零计） | 5.06 mm／8.12° | 第一次超出 5 mm，双指仍接触。 |
| F46 子步 0（从零计） | 7.00 mm／11.28° | 首次下发物理门控允许的底盘搬运。 |
| F130 末 | 17.82 mm／21.81° | 到达原木椅站位，进入下放前的末个测量。 |

[250 Hz 握姿 CSV](wood-carry-20261206/reference-screen/carry/carry-substeps.csv) · [事件判定](wood-carry-20261206/reference-screen/carry/carry-summary.json)

### 固定已下发目标的物理试抬对照

独立物理重发从原初态开始，前 633 个子步的关节和物体回读与原 trace 完全一致。在 F37 已跨过 50 mm 后，将最后一条已下发位置目标保持 250 步，速度目标归零。双指在 250/250 子步保持接触，底盘 XY 位置跨度仅 **0.018 mm**，瓶系握姿仍达到 **11.63 mm／19.43°** 的峰值偏差。原 F37–F46 的夹爪接触冲量折算至每指约 27 N，和 28 N 驱动力上限处在同一量级。先筛实际抓姿的动态保持，再考虑进一步改变搬运速度。[固定目标物理回读](wood-carry-20261206/held-pickup-final/hold.json) · [CSV](wood-carry-20261206/held-pickup-final/hold.csv)

### 同一次回放的到站与落座

联合筛选用同次 trace 的物理试抬、搬运握姿保持及到站测量。六点连续下放沿用现有机械和躯干验收。只给在原工位找到合法 IK 的到站握姿启动带夹爪下放台架，按原承重、开爪和放稳口径读取物理。台架从该握姿初始化。首抓、转场、撤手及重抓的判定读连续物理回放。

| 对照 | 到站握姿偏差 | 连续下放 IK | 台架物理结果 |
| --- | --- | --- | --- |
| 原冻结回放 | 17.82 mm／21.81° | 通过，最大相邻步长 1.362° | 瓶底相对竖直 11.59°，实际开爪 0。 |
| 试抬缓动＋滑移补偿对照 | 12.77 mm／11.91° | 通过 | 瓶底相对竖直 10.50°，实际开爪 0。 |

缓动对照的夹爪目标未因旧包的滑移补偿试接而进一步闭合。整段完成到站和下放，F158 有承重授权，未通过开爪执行条件。[原到站台架 HDF5](wood-carry-20261206/reference-screen/lower/lower.hdf5) · [原到站台架 CSV](wood-carry-20261206/reference-screen/lower/lower.csv) · [缓动台架判定](wood-carry-20261206/feedback-screen/lower/lower.json) · [缓动整段 HDF5](wood-carry-20261206/feedback/episode/episode.hdf5) · [整段 CSV](wood-carry-20261206/feedback/physics/contact_replay_frames.csv) · [实测机头](wood-carry-20261206/feedback/episode/robot_head.mp4) · [第三视角](wood-carry-20261206/feedback/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-carry-20261206"
p=inputs/frozen/chairbottle/package
cfg=configs/mobile/mobile_physics_gates.json
source="$b/wood-normal-20261205/early-unload-verified/physics"
run=$(mktemp -d "$b/carry-screen-replay.XXXXXXXX")
PYTHONPATH="$PWD" "${PIN_PY:?set Pinocchio Python}" "$d/replay_pickup_hold.py" \
  "$p" "$source" "$cfg" "${R1_PY:?set SAPIEN Python}" "$run/hold"
bash "$d/screen-carry-and-seat.sh" "$p" "$source" "$cfg" wooden_chair "$run/combined"
~~~

### 真抓姿试抬、原工位与开爪后承重

候选从上轮通过连续下放离线检查的真实测量和网格截面出发。新候选把指垫中心的横向位置投到夹持高度截面的质心，保留源抓取进爪轴和同一个木椅站位。先用同一套限位筛离线下放，再在原片整段中以真实接触重试首抓，后续下放重新读取到站姿态。

| 实际首抓候选 | 试抬及到站结果 | 木椅 |
| --- | --- | --- |
| 用旧 F46 实测过的相对姿态重新起抓 | 底隙最高 4.28 mm，未达到 50 mm，移动没有放行。 | 未到站，拒收。 |
| 瓶颈网格候选 | 达到离台，原站位到站握姿偏差 22.90 mm／3.97°。 | 到站 IK 通过，台架瓶底终态倾角 3.01°，没有实际开爪。 |
| 瓶颈网格候选＋缓抬 | 达到离台，到站后复用同一检查。 | 整段 F159 承重授权，实际开爪 0。 |
| 瓶颈网格截面居中 | 达到离台，原站位到站握姿偏差 21.22 mm／8.39°。 | 整段 F159 承重授权，F217 实测开爪，F223 两指均到 45 mm。 |

居中候选 F218–229 连续 **283 个子步（1.132 s）** 只有木椅支撑，物体位置跨度 **0.0113 mm**。整段验收仍未确认撤腕，且仍有实测机械与躯干超限。独立重发同一份指令，物体和关节数组与原 trace 完全一致。旧的近竖直法向过滤只累计 **0.245 N**，低于同配置 **0.3924 N** 的承重门；对木椅全部接触向量取作用在瓶子上的世界竖直有符号分量，读到 **0.585 N**。原 12 行全被旧口径拒绝，按实测有符号载荷与同一门槛 12 行全部满足。现有执行因此没有进入退出和重抓。[有符号载荷 CSV](wood-carry-20261206/centered-support-vectors/wood-support.csv) · [独立复验](wood-carry-20261206/centered-support-vectors/wood-support.json) · [居中试验判定](wood-carry-20261206/centered-pickup/physics/verdict.json) · [物理 HDF5](wood-carry-20261206/centered-pickup/episode/episode.hdf5) · [逐帧 CSV](wood-carry-20261206/centered-pickup/physics/contact_replay_frames.csv) · [第一视角](wood-carry-20261206/centered-pickup/episode/robot_head.mp4) · [第三视角](wood-carry-20261206/centered-pickup/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-carry-20261206"
p=inputs/frozen/chairbottle/package
cfg=configs/mobile/mobile_physics_gates.json
run=$(mktemp -d "$b/carry-candidate-replay.XXXXXXXX")
PYTHONPATH="$PWD" "$PIN_PY" "$d/prepare_pickup_trials.py" "$p" \
  "$b/wood-normal-20261205/early-unload-verified/physics" "$cfg" "$b/wood-normal-20261205" "$run"
bash "$d/reproduce-candidate.sh" "$run/centered" "$run/centered-pickup.json"
bash "$d/screen-carry-and-seat.sh" "$p" "$run/centered/physics" "$cfg" wooden_chair "$run/centered-screen"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$p" \
  "$run/centered/physics/multicontact_trace.npz" "$run/vector-audit" --audit-support-vectors
bash "$b/wood-normal-20261205/pack-continuous.sh" "$run/centered"
~~~

### 重抓与白椅的实际进度

试验回执打开 `verify_signed_release_support`。开爪前仍使用原授权和稳定条件，实测打开后用同一物体、原支撑 ID、停稳、纯支撑接触和有符号竖直载荷复核脱离。承重阈值没有改。保留一条严格等待一秒和正式撤腕净空的回放，也保留一条连续转场诊断。

| 执行 | 木椅 | 白椅 |
| --- | --- | --- |
| 严格等待撤腕和放稳 | F217 实测开爪。上游源重抓窗结束前未达到撤腕净空，未重新闭爪。 | 未发生实际持瓶转场。 |
| 连续转场诊断 | F217 实测开爪，F218 复核脱离，F224 实测重抓，F232 跨过离台门后再搬运。独立支撑在重抓前只有 119 个子步，未满 1 秒，机械和躯干仍超限。 | 真实到站，F578 具备承重授权，片尾续跑后仍约 3.81° 倾斜，未实测开爪。 |

[严格回放判定](wood-carry-20261206/signed-guarded/physics/verdict.json) · [连续转场判定](wood-carry-20261206/signed/physics/verdict.json) · [整段 HDF5](wood-carry-20261206/signed/episode/episode.hdf5) · [逐帧 CSV](wood-carry-20261206/signed/physics/contact_replay_frames.csv) · [第一视角](wood-carry-20261206/signed/episode/robot_head.mp4) · [第三视角](wood-carry-20261206/signed/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-carry-20261206"
run=$(mktemp -d "$b/carry-release-replay.XXXXXXXX")
bash "$d/reproduce-candidate.sh" "$run/signed" "$d/centered-signed.json"
bash "$d/reproduce-candidate.sh" "$run/strict" "$d/centered-signed.json" \
  --rest-before-source-rejoin --evidence-withdrawal-rejoin --continuous-release-rejoin
bash "$b/wood-normal-20261205/pack-continuous.sh" "$run/signed"
~~~

HOT3D、HOI4D 的 trace、verdict 与逐帧审计哈希全部等于冻结参照。HOT3D 保住 44 个撤腕点和 1.004 秒独立支撑。HOI4D 的 16 行提前转场意图全部被拦，实际下发和实测均为 0。[回归哈希与指标](wood-carry-20261206/regression.json) · [HOT3D CSV](wood-carry-20261206/hot3d-release-code/physics/contact_replay_frames.csv) · [HOI4D CSV](wood-carry-20261206/hoi4d-release-code/physics/contact_replay_frames.csv)

### 白椅到站姿态复验

同一候选开启 `rebase_all_arrivals`，让后续支撑也用实测握姿重算下放。第一次木椅开爪、重抓和真实离台的时序一致。白椅 F560 到站读回相对本次搬运锚漂了 **21.89 mm／31.80°**，F561 以实际握姿下放。白椅 F579 获得承重侧授权，终态底面倾角由只重解木椅的 **3.81°** 降到 **0.70°**。但承重在扶正过程中消失，F588 到终态的双指持物支撑冲量为零，最后一行按局部碰撞面估计仍悬空约 **0.26 mm**，实测开爪为零。原净空、实际承重、稳定和限位全部按原口径判定。下一轮先在白椅用实际支撑力闭环接触，再对严格木椅撤腕后的源窗做物理时间接续，保留当前开爪和重抓作为对照。[白椅回执与事件](wood-carry-20261206/signed-rebase-all/physics/verdict.json) · [HDF5](wood-carry-20261206/signed-rebase-all/episode/episode.hdf5) · [逐帧 CSV](wood-carry-20261206/signed-rebase-all/physics/contact_replay_frames.csv) · [第一视角](wood-carry-20261206/signed-rebase-all/episode/robot_head.mp4) · [第三视角](wood-carry-20261206/signed-rebase-all/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-carry-20261206"
run=$(mktemp -d "$b/all-arrivals-replay.XXXXXXXX")
bash "$d/reproduce-candidate.sh" "$run/continuous" "$d/centered-signed-rebase-all.json"
bash "$b/wood-normal-20261205/pack-continuous.sh" "$run/continuous"
~~~

## 2026-12-06 按实测时序重抓与片尾承重闭环

从 `de51634` 继续。固定同一份 Chairbottle pair、场景和配置，pair SHA-256 为 `729d7922303b6ddc35abc493185fe85428010d89396902cbf0f20499d79dc968`。保留 50/40 mm 门槛、机械限位和躯干验收包络。

- 原片的同物同支撑重抓窗提供闭合意图。先等真实开爪、实测净空、再量一整秒独立支撑。在等待过程中仍以实际木椅为承重对象，保持工位，达到条件后再接近和闭合。逐帧分别保留源支撑和执行支撑。
- 白椅沿用到站后的实测握姿重解。用实际持物支撑冲量调节片尾下放，并检查指令有进到 IK 和驱动。预实验发现承重短暂满足后，旧的 `seat_wait` 仍然冻住腕部。即使新目标比旧目标低 **4.40 mm**，F592–636 的发出 FK 高度也停在 **358.33 mm**，末段实测持物支撑力仍为 **0 N**。最终对照允许闭环下放实际进入连续 IK，底盘继续保持停稳。
- 躯干超限在初始化就出现。`q_plan[0]` 写进物理初态，第 0 行的计划、下发和实测连杆角都是 **[-41.46, 52.25, 24.88]°**，验收阈值为 **[35, 45, 18]°**。追溯到规划层启用了躯干软代价，优化结果直接用作首帧初态。机械关节最小余量另计。将来验证启动构型时，应在第一次下发前联合复核首站位、可达性和躯干姿态。

[旧版回放](wood-carry-20261206/signed-rebase-all/physics/verdict.json) · [闭环目标被旧锁拦住的诊断](wood-rest-20261206/terminal/physics/contact_replay_frames.csv)

### 已验证的物理顺序

- **木椅。** F159 授权，F217 实测开爪，F271 撤腕到达原净空。250 个连续物理子步均为木椅独立支撑，位置跨度低于 CSV 精度。源 F224 的闭合意图在执行 F286 重新接近，F289 双指重新接触，F297 重新离台并触发第二次搬运规划。接近前的独立观测为 1.000 s，持续到再次接触前共 1.200 s，平面最大移动 0.0026 mm。等待期间的源/执行支撑分开记录。
- **白椅载荷诊断。** 同一到站测量 F560，握姿相对搬运锚偏移 21.89 mm／31.80°。让载荷反馈进入 IK 并按实测载荷双向补偿后，片尾持物支撑力峰值从 0 N 变为 7.10 N，终态瓶底倾角约 0.54°。末七行载荷在 0.064–1.431 N 间波动，末行瓶体实测线速度约 0.188 m/s，稳定计数仍为零。承重授权 F579，未实测开爪或独立放稳。这组诊断沿用原 F224 重抓以隔离白椅问题，木椅仅独立 0.468 s。
- **延后重抓后的绕行。** 首次接续按当前执行行切原轨迹，实际错过了注册重抓与该执行行之间的绕行段。底盘从 F356 撞白椅，一直未进入实测到站下放，记录 281 个机器人碰支撑行。修正后按原接触窗的源进度重采样物体与底盘的路线，采用相同的到站和离台门控。
- **姿态判定。** 木椅通过后的严格版仍有躯干超限，机械关节最小余量约 −0.0127°。这条整段不能纳入通过示范。HDF5 通过 105 项读取、同步与记录检查，物理资格以 trace 为准。

[严格重抓首次接续](wood-rest-20261206/force-balanced/strict/physics/contact_replay_audit.json) · [白椅诊断 CSV](wood-rest-20261206/force-balanced/terminal/physics/contact_replay_frames.csv) · [白椅诊断 HDF5](wood-rest-20261206/force-balanced/terminal/episode/episode.hdf5) · [白椅诊断第一视角](wood-rest-20261206/force-balanced/terminal/episode/robot_head.mp4) · [白椅诊断第三视角](wood-rest-20261206/force-balanced/terminal/episode/third-person.mp4)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/wood-rest-20261206"
run=$(mktemp -d "$b/wood-rest-replay.XXXXXXXX")
bash "$d/reproduce.sh" "$run" strict
bash "$d/reproduce.sh" "$run" terminal
"$R1_PY" "$d/check.py" "$run/strict" "$run/terminal"
~~~

### 源进度回接后的整段验收

最终回放在 F297 执行第二次搬运时，从源进度 **F224.13** 开始沿原路线重采样。第一次失败的 **281 个碰支撑行降为 0**，同时保住木椅实测开爪、撤腕、独立放稳和重抓。白椅 F563 实际到站，最终底盘相对下发终点约 **0.392 mm**，F564 按本次到站实测握姿下放，握姿相对搬运锚为 **31.51 mm／10.22°**。片尾的 45 行载荷闭环没有取得足够承重，实测瓶子仍随手运动，白椅开爪与放稳未通过。终态倾角约 0.32°，线速度约 0.180 m/s。躯干实测最大绝对倾角 **[63.15, 71.23, 47.72]°**，机械关节最小余量 **−0.0127°**，整段判定仍为失败。

下一次物理复跑可固定这次实际白椅到站状态，比较扶正后开始卸力前的瓶系夹持刚度与落座指令。入座范围按物体底部碰撞几何判定，逐 250 Hz 检查法向支撑、瓶速和指垫接触，确认持续承载及扶正坐实后再开爪。启动姿态先在相同工位和抓姿下独立复核，避免把规划层的越限姿态写入仿真初态。

[整段第一视角](wood-rest-20261206/phase-linked/strict/episode/robot_head.mp4) · [整段第三视角](wood-rest-20261206/phase-linked/strict/episode/third-person.mp4) · [整段 HDF5](wood-rest-20261206/phase-linked/strict/episode/episode.hdf5) · [逐帧 CSV](wood-rest-20261206/phase-linked/strict/physics/contact_replay_frames.csv) · [判定与实测握姿](wood-rest-20261206/phase-linked/strict/physics/verdict.json) · [物理验收](wood-rest-20261206/phase-linked/strict/physics/contact_replay_audit.json)

渲染黑线沿原视频时钟显示，场景运动可按物理执行进度查看。HDF5 同时记录源支撑与运行时有效支撑，搬运参考源进度在 `timeline/carry_reference_source_frames`。

### HOT3D 与 HOI4D 回归

Luna 极高在 dgx59 使用最终回放、门控和审计源码完成两例复跑。两例的 trace、verdict 与审计文件各自等于冻结参照哈希。HOT3D 保留 **44** 个撤腕源点和 **1.004 s** 独立放稳。HOI4D **16** 行提前搬运意图全部拦截，未授权实际下发及实测底盘移动各 **0** 行。最终 Chairbottle 与白椅诊断两个 HDF5 分别通过 **105** 项检查。最终严格版另按 trace 核对连续 250 个物理子步和 HDF5 的实际支撑 ID。

[最终哈希](wood-rest-20261206/regression.json) · [HOT3D 逐帧表](wood-rest-20261206/regression/rest-luna-current-20261206T074955Z-3665276/hot3d/physics/contact_replay_frames.csv) · [HOI4D 逐帧表](wood-rest-20261206/regression/rest-luna-current-20261206T074955Z-3665276/hoi4d/physics/contact_replay_frames.csv) · [HDF5 核对](wood-rest-20261206/final-readback.jsonl)

## 2026-12-06 白椅到站卸力、尺寸运动学与首帧联合验收

起点为 `0afaae7`。使用同一冻结 pair、同一 R1、同一场景及原 50／40 mm 和限位。工位单测先逐子步重发原整段的前 **11,001** 条驱动指令，到 **F563** 后核对机器人关节、瓶姿及瓶体线／角速度逐元素相等，再在同一个 PhysX 场景接管。这样包含此前木椅开爪、独立放稳、重抓及 **0** 碰撞行转场，白椅也沿用当时的实测握姿。

### 现有尺度能夹起，绝对比例仍需标定

首次进入搬运前，瓶底距桌面的实测净空 **52.23 mm**，双指接触覆盖 **17/17** 个子步。木椅重抓后对应实测净空 **57.95 mm**，双指接触 **17/17**。这是重力开启时的实际瓶体和碰撞接触读回。冻结包的桌、木椅、白椅支撑中心高度分别约 **418.61／226.53／219.69 mm**，R1 底盘含轮组碰撞外接投影约 **534.54 × 570.72 mm**，瓶子碰撞体约 **61.50 × 60.16 × 145.46 mm**。包内注册说明仍标为接触锚定诊断。未找到可用于确认米制比例的实测家具高度、瓶尺寸或同源米制深度。

保留 R1 机构，若地板 z=0 上将世界整体放大 1.15×，桌、木椅、白椅支撑分别约 **481.40／260.51／252.64 mm**，瓶宽约 **70.73 mm**，注册底盘路线长度由 **2.337 m** 变为 **2.687 m**。这次仅量化尺寸变化，1.15× 未进入物理回放，也没有作为标定结论。物理比例调整应先用原片同源尺或可靠深度确定尺度，同时转换几何、相机平移、双手和物体轨迹、支撑与底盘路径，然后重解站位。 [尺度和首帧数值](white-seat-20261206/scale-start-verified.json)

### 白椅单测

| 事件 | 250 Hz 回读 |
| --- | --- |
| A，等待瓶速平稳后再卸力 | 最高支撑力 **27.15 N**，但瓶速和角速度波动，连续稳定计数 **0**，未开爪。 |
| B，连续承重后先卸力 | 到站后 **4.136 s** 开始逐步降低夹持力，支撑门与速度门均保留。到 **5.136 s**，指力上限为瓶重 **0.785 N**，瓶速 **0.643 mm/s**，瓶底倾角 **0.60°**，开爪请求通过。 |
| B，实测开爪、撤腕及放稳 | **5.668 s** 两指实测张开，**10.120 s** 达到原撤腕净空 **73.8 mm**。随后 **250/250** 个子步由白椅独立承重，末段载荷约 **0.765 N**，线速度与位置跨度在保存精度内均为零。全段机器人碰白椅 **0** 子步。 |

A 与 B 使用同一实测到站状态、目标支撑碰撞和按原门控授权开爪。B 允许在连续承重成立、开爪门尚未满足时先卸力，实测开爪与撤腕单独记证据。此阶段通过的是固定工位的闭环续跑。主管线的新初态和新释放控制尚未合在同一条从 F0 开始的回放中。

### 首帧站位和躯干

原首帧在固定站位的目标指垫误差约 **2.85 mm／1.61°**，但初始躯干为 **[-41.46, 52.25, 24.88]°**，超出验收包络。保持严格注册站位重解的可行候选，腕点误差变为 **24.29 mm／37.75°**。在原 **50 mm** 接缝预算内联合选择站位与躯干时，最好的候选将底盘平移 **34.39 mm**，误差为 **1.67 mm／5.99°**。250 个 PhysX 子步静态读回，三段躯干最大绝对倾角在 **[35,45,18]°** 范围内且无碰支撑。候选贴着躯干验收边界，未写回正式初态。下一步从这一候选用连续 IK 重解整段，并保留对之后搬运姿态的独立限位检查。

~~~bash
b=outputs/experiments/observed-hand-object-20261204
origin="$b/wood-rest-20261206/phase-linked/strict/physics"
run=$(mktemp -d "$b/white-seat-repeat.XXXXXXXX")
export PYTHONPATH="$PWD"
"$R1_PY" pipeline/agent3/test/checks/screen_chair_scale_and_start.py \
    inputs/frozen/chairbottle/package "$origin/multicontact_trace.npz" "$run/scale-start.json"
"$R1_PY" pipeline/agent3/test/checks/replay_arrival_seat.py inputs/frozen/chairbottle/package \
    "$origin/multicontact_trace.npz" "$origin/verdict.json" configs/mobile/mobile_physics_gates.json "$run/A"
"$R1_PY" pipeline/agent3/test/checks/replay_arrival_seat.py inputs/frozen/chairbottle/package \
    "$origin/multicontact_trace.npz" "$origin/verdict.json" configs/mobile/mobile_physics_gates.json "$run/B" --transfer-on-load
~~~

### 产物与回归

实测 250 Hz 白椅续跑的 CSV／HDF5 有 **2,779** 行。各事件列按 HDF5 存储类型与 CSV 对齐核对，记录的最后 250 个子步均无夹爪接触、无机器人碰白椅，支撑力最低 **0.765 N**。第三视角叠加配准场景 GLB；加渲染场景前后的物理 CSV 字节一致。第一视角使用 R1 实体机头相机，白椅下放和撤腕时画面没有覆盖瓶子，放置动作以第三视角与物理回读验收。

[独立机头](white-seat-20261206/white-registered-render/head.mp4) · [独立第三视角](white-seat-20261206/white-registered-render/third.mp4) · [HDF5](white-seat-20261206/white-registered-render/seat-probe.hdf5) · [逐子步 CSV](white-seat-20261206/white-registered-render/substeps.csv) · [B 结果](white-seat-20261206/white-registered-render/result.json) · [A 结果](white-seat-20261206/white-speed-first/result.json) · [读取核对](white-seat-20261206/white-registered-render/readback.json)

Luna 极高在 dgx59 的 HOT3D 和 HOI4D 复跑，trace／verdict／audit 分别与原基线哈希一致。HOT3D 保住 **44** 点撤腕与 **1.004 s** 独立放稳；HOI4D 保住 **16** 条提前搬运拦截、**0** 实际下发、**0** 实测提前搬运。[回归哈希](white-seat-20261206/regression.json)

## 2026-12-06 VGGT 相机轨迹、手到夹爪尺度与公共入口整段对照

起点为 `9517a1e`。Chairbottle 使用同一冻结 pair、同一碰撞场景及 R1，原限位和 50／40 mm 保留。白椅单测的卸力机制与首帧候选进入公共 Stage 2 的显式回执。另跑相机开关与保护旧交互的对照。

### 相机实际进入了哪里

旧回放的共享套件显式带 `--no-head-ik`，物理入口未传注册相机；后续渲染才读取外参。新版 `video_to_r1.py --follow-camera` 会覆盖旧的关闭开关，Stage 2 接收同源注册外参。已验 37 个原观测姿态、源视频哈希及 raw VGGT 与注册外参的数值一致性。IK 读取光轴朝向和注册后 XY，机器人头高由 FK 决定。已有短缺帧插值只用于软参考，观测有效行仍为 37。搬运延时后，摄像机软参考沿用物体与底盘的源动作进度。

同源相机存在，头部机身仍需要先选正确观察侧。源 F0 相机中心 XY 约 **(1.280, 0.127)**，冻结底盘 **(1.300, 0.970)**。两者与桌上目标的方位差很大。把相机侧的简单 XY/朝向直接当站位，首帧相对原路移动 **1.127 m**，保守几何筛查在 **26/37** 个相机锚点里发现潜在碰撞。因此该候选仅保留诊断。下一步应在 VGGT 同一世界中，联合筛底盘位置、机身朝向、双腕可达和安装相机视锥，再用实际分割验收遮挡。[相机站位证据](camera-scale-20261206/source-camera-stance.json)

### 尺度来源与拒收证据

手、相机、场景和物体先进入同一个 VGGT 世界，再以确认接触帧的手侧夹持跨度和 R1 指垫对应工作跨度拟合一个相似变换。对场景和瓶子网格、手物轨迹、支撑、底盘与相机平移共同缩放，地板锚保持 z=0。R1 URDF、旋转、开口限位和物理门槛继续以机器人米制为准。已有 Stage 0 缩放入口新增同世界的手到夹爪对应量，按多个匹配跨度拟合，拒绝超出夹爪有效开口或比例不一致的输入。合成自验确认相机平移、手物轨迹、支撑和底盘 XY 同比例变化，旋转保持。

Chairbottle 本批 **未应用缩放**。同源 RAS 深度审计覆盖 37 帧、Z-up 有证据，但旧部署版桌子单独沿 Z 放大约 **1.9204×**，椅子又做过各自修补。把这些部署家具整体配回原观测的留出误差 P95 **183.1**（原图地图单位按旧口径乘 1000）。原 EgoFound3R 手链与 RAS/VGGT 相机的留出中心偏差 P95 **516.3 mm**、光轴偏差 P95 **165.3°**，无法把当前手轨迹当作已和场景共尺度的量。应回到同源 VGGT 原始几何与深度，用同帧手观测重新对齐，先证明手、接触物和相机投影一致，再拟合手到指垫尺度。不能用单一放大倍率吸收演员级修补残差。[尺度与哈希核对](camera-scale-20261206/scale-evidence.json)

dgx59 的原始 EgoFound3R 手缓存可读。右手 592/592 帧、左手 37/592 帧，21 个关节点保留。独立同帧相机拟合得到正比例约 **0.7554**，但中心误差 P95 仍约 **342.6 mm**、朝向 P95 **24.82°**，同样失败。原 13 个跨段尺度节点仅 3 个标为可靠。首抓窗口人手拇食指尖距中位约 **57.4 mm**，重抓约 **82.4 mm**，目前只能用于手链排错。这个跨度、实际夹持截面尺寸、腕到指垫工具偏移分别测量。Stage 0 包有指垫轨迹，不能仅凭该轨迹恢复人的手掌绝对尺度。

### 从 F0 执行的实测

相机关闭的上轮冻结基线，木椅开爪、独立放稳、重抓和无碰撞转场已通过，白椅未开。此次相机全段打开的对照和叠加首帧／卸力的对照，都实际夹起并搬到木椅。叠加首帧候选在 F0 的指垫误差为 **1.67 mm／5.99°**，但完整相机约束的版本在木椅没有实际开爪，未到白椅。木椅卸力后瓶速降下来，F217 仍约 **6.91°** 倾斜，原稳定门拦住开爪。相机 37 个观测行的光轴偏差 P95 从冻结基线 **112.39°** 到相机独立对照 **95.30°**，叠加版为 **93.25°**；中位数分别为 **63.39°／74.59°／82.42°**。机头在这些候选的木椅段未看到瓶子。优先解决共同世界与观察侧的站位，当前加权对照不能作为视觉或抓放验收通过。

[相机独立对照](camera-scale-20261206/camera-only/physics/verdict.json) · [首帧与卸力叠加](camera-scale-20261206/combined/physics/verdict.json) · [叠加组真实机头](camera-scale-20261206/combined/episode/robot_head.mp4) · [第三视角](camera-scale-20261206/combined/episode/third-person.mp4) · [HDF5](camera-scale-20261206/combined/episode/episode.hdf5) · [逐帧 CSV](camera-scale-20261206/combined/physics/contact_replay_frames.csv) · [机头像素证据](camera-scale-20261206/combined-head-visibility.csv)

保护已验证交互的版本在实测重抓后才启用相机轨迹与释放视锥软代价。带首帧联合解的版本从 F0 实际运行，木椅 F163 开爪、F212 撤腕，250/250 子步独立支撑，F226 接近原 F224 登记重抓，F229 双指重抓，F237 再次离台搬运。整次机器人碰支撑和自碰均为 **0 行**。白椅 F560 实测到站，握姿相对搬运锚差 **24.42 mm／0.51°**，公共回放已使用新的承重卸力分支，片尾承重仍断续，未开爪。用同一次到站状态重发 **11,357 个子步**单测白椅，允许承重后先卸力，最好的连续稳定为 **23/50 子步**，也没有通过开爪授权。F0 躯干实测约 **[-35.00, 45.00, 18.00]°**，F1 已到 **[-37.15, 47.12, 20.46]°**。整段最大绝对倾角 **[65.00, 76.45, 52.12]°**。首帧联合解进入了公共回放，下一帧与后续求解仍需保姿态余量，整段限位门未通过。

[保护交互版整段第一视角](camera-scale-20261206/protected-start/episode/robot_head.mp4) · [整段第三视角](camera-scale-20261206/protected-start/episode/third-person.mp4) · [整段 HDF5](camera-scale-20261206/protected-start/episode/episode.hdf5) · [逐帧 CSV](camera-scale-20261206/protected-start/physics/contact_replay_frames.csv) · [公共入口结论](camera-scale-20261206/protected-start/physics/verdict.json) · [新到站卸力单测](camera-scale-20261206/protected-arrival-probe/result.json)

~~~bash
b=outputs/experiments/observed-hand-object-20261204
d="$b/camera-scale-20261206"
run=$(mktemp -d "$b/camera-scale-replay.XXXXXXXX")
bash "$d/reproduce.sh" "$run/camera-only" "$b/wood-rest-20261206/strict.json"
bash "$d/reproduce.sh" "$run/combined" "$d/combined.json" --ik-object-gaze release-frustum
bash "$d/reproduce.sh" "$run/protected" "$d/protected-start.json" --ik-object-gaze release-frustum
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py inputs/frozen/chairbottle/package \
    "$run/protected/physics" "$run/protected-head.csv"
~~~

### Agent 3–6 的 GitHub 例子

已有各 Agent README 的成败 GIF、原媒体与证据文件，均查到 `9517a1e` 中的实际对象。各自覆盖的能力如下。

| Agent | 已发布的通过例子 | 已发布的失败或拒收 |
| --- | --- | --- |
| 3 | HOT3D 实际释放后放稳和撤腕。 | Chairbottle 木椅固定工位的一次扶正门未通过。 |
| 4 | Chairbottle 白椅沿 X 平移 50 mm 的一个布局变体，重抓及两次承重释放通过。 | HOI4D 一条取景变体未完成抓放，当前证据只覆盖抽测条件。 |
| 5 | HOT3D 的 488 行 HDF5，96 项读取检查，零失败。 | 注入一行视频时轴偏差的文件被拒收。 |
| 6 | 双桌水杯 HDF5 重发 13,257 个仿真子步，验证关节、物体和接触回读。 | HOI4D 释放窗没有检出纸盒像素。 |

这些例子分别验证各 Agent 的职责。双桌杯可重复验证 Agent 3–6 的后半链。实拍 Chairbottle 的统一世界、相机与最终整段物理资格独立判定。[例子路径核对](camera-scale-20261206/agent3456-showcase-audit.json)

保护交互版的白椅实测到站后，安装机头的 **206 行中 0 行**有瓶体分割像素。真实机头确实按新约束参与了搬运和下放求解，固定的原底盘路线仍没有把观察侧对齐。4 个整段候选的 HDF5 均通过 **105 项**结构／同步读回，并按 NPZ 核对执行帧。摄像机和物理资格仍以逐帧实测为准。[相机与 HDF5 回读汇总](camera-scale-20261206/camera-readback-summary.json) · [保护交互版逐帧机头分割](camera-scale-20261206/protected-start-head-visibility.csv)

README 与展示的八个成败 GIF、来源视频和证据文件摘要均核过。执行历史页中的部分旧服务器路径已失效；本批正式入口和展示从相对路径读取。

最终回归按当前源码哈希复跑。两例 trace、verdict 与逐帧 audit 均对上冻结参照。HOT3D **44** 个撤腕点、**1.004 s** 独立放稳。HOI4D **16** 行计划提前搬运被拦截，未授权下发与实测各 **0** 行。[回归与哈希](camera-scale-20261206/regression.json)

## 2026-12-06 HOT3D 双夹爪接触

以 HOT3D 002078 官方双手轨迹和同一个生成圆柱为输入，调度 299 行整段。辅助左手目标仅在控制行 125–150 增加局部接触动作，原左手观测和双手目标差分保存在派生 pair，按实测指垫和物体读回验收。右夹爪以原任务的抓取姿态执行，完整重解后的运动状态另有实测记录。

整段候选的 5,349 个物理子步里，右夹爪有 3,381 个接触子步，左夹爪为 0。新版日志分别记录两只夹爪各两指的同物体接触冲量。同一子步两只夹爪同时接触为 **0**。控制行 135，左指垫目标相对于**实测**圆柱约为 [−33.5, −37.0, −101.4] mm，实际左指垫约为 [−104.3, 37.8, −83.8] mm。接触窗转入执行后，目标与实际物体未保持物体系对齐，左臂跟随也另有偏差。该整段结果记为双夹爪接触失败。 [同物体冲量 CSV](dual-contact-20261206/full-trial/contacts-250hz.csv) · [验证摘要](dual-contact-20261206/full-trial/contacts.json) · [目标窗口](dual-contact-20261206/full-trial/policy.json) · [第三人称＋机头 GIF](dual-contact-20261206/full-trial/third_and_head.gif) · [物理判定](dual-contact-20261206/full-trial/verdict.json)

### 实测状态快照的同物体接触

在同一 HOT3D 轨迹物理基线的控制行 109 后恢复实测关节、刚体状态与速度，重放 110–135 行。底盘、躯干、右臂和右指驱动逐元素沿用原记录。左腕沿实际圆柱的物体系接近，并保持从原轨迹得到的相对腕轴，只重解左臂与左指命令。生成脚本在干净输出目录复跑得到逐字节相同的控制文件。

- 右夹爪 **446/446** 子步有同物体接触，左夹爪第二指垫 **234/446**。这些 234 个子步中两只夹爪**同时**接触同一个动态刚体，最长连续 **0.280 s**，左指累计冲量 **13.23 N·s**。
- 双夹爪四指同时接触 **0** 子步，机器人碰支撑 **0** 子步。直接重放的原始自碰标志为 **367** 子步，尚未按连杆对区分。结论限于右手持物、左手辅助接触的单段物理验证。整段双夹爪夹持、共同搬运及安全验收仍未通过。
- 展示画面用每个控制行最后一个实测子步的关节和圆柱位姿，机头视角取 URDF 安装的 `zed_link`。沿用完整物理 pair 哈希，展示另切对应控制行的帧轴。

[第三人称＋机头 GIF](dual-contact-20261206/snapshot/third_and_head.gif) · [逐控制行冲量](dual-contact-20261206/snapshot/contact-audit.csv) · [接触摘要](dual-contact-20261206/snapshot/contact-audit.json) · [逐子步回读](dual-contact-20261206/snapshot/physics/issued_drive_replay.npz) · [重放回执](dual-contact-20261206/snapshot/physics/replay_receipt.json) · [左腕求解记录](dual-contact-20261206/snapshot/left-ik-audit.csv)

```bash
b=outputs/experiments/observed-hand-object-20261204
scripts="$b/dual-contact-20261206/snapshot"
package="$b/bimanual-dense-package-v2"
out="$b/dual-contact-20261206/rerun-snapshot"
"$R1_PY" "$scripts/prepare_snapshot_contact.py" "$out"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$package" "$out/snapshot-issued-drive.npz" "$out/physics" --audit-support-vectors
"$R1_PY" "$scripts/audit_snapshot_contact.py" "$out"
"$R1_PY" "$scripts/snapshot_render_trace.py" "$out" "$package"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/render_package" "$out/physics"
```
