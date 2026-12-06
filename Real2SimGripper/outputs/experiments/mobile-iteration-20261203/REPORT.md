# 移动操作 · 同输入对照与迭代记录

2026-12-03，从 `bff657f` 的公开物理入口出发。以能否同时保留原片路径、两次承重后开爪、木椅重抓和两次独立放稳来挑选候选。相机监督、夹爪抓姿、物体质量、摩擦、原始 pair 及 50/40 mm 门控保持原配置。本批涉及的输入类型为冻结回归包。

## 五条冻结示范的连续物理回归

同一公共入口对每条示范各执行三遍。A 用原配置，U 对所有支撑启用局部几何修正，M 只在本任务涉及的每个支撑都有碰撞网格时启用同一修正。三次执行加载同一份冻结 pair，保持原有物理门控。M 是可选参数。五条共十五次实际物理回放均完成。下表“放稳”按开爪后连续至少一秒独立承重计数，Chairbottle 一条含两次放置。视频是 M 的物理执行。

| 样本 | 放稳次数 A／U／M | M 承重授权 → 实测张开（源帧编号含续跑） | 碰支撑／底盘锁定期间计划超差行数 | 实测越机械限位 | M 的整段视频 |
|---|---|---|---:|---|---|
| 456 耳机盒 | 1／1／1 | 236 → 239 | 3／8 | 否 | [四视图](five/456/mesh/source_and_sim.mp4) · [头部](five/456/mesh/robot_head.mp4) · [右腕](five/456/mesh/robot_wrist.mp4) |
| Chairbottle | 2／2／2 | 163 → 168，603 → 608 | 0／0 | 否 | [四视图](five/chairbottle/mesh/source_and_sim.mp4) · [头部](five/chairbottle/mesh/robot_head.mp4) · [右腕](five/chairbottle/mesh/robot_wrist.mp4) |
| EgoExplore ep4 | 1／0／1 | 853 → 858 | 0／7 | 是 | [四视图](five/ep4/mesh/source_and_sim.mp4) · [头部](five/ep4/mesh/robot_head.mp4) · [右腕](five/ep4/mesh/robot_wrist.mp4) |
| HOT3D 杯子 | 1／0／1 | 120 → 125 | 5／11 | 是 | [四视图](five/hot3d/mesh/source_and_sim.mp4) · [头部](five/hot3d/mesh/robot_head.mp4) · [右腕](five/hot3d/mesh/robot_wrist.mp4) |
| HOI4D 纸盒 | 1／1／1 | 177 → 180 | 0／16 | 否 | [四视图](five/hoi4d/mesh/source_and_sim.mp4) · [头部](five/hoi4d/mesh/robot_head.mp4) · [右腕](five/hoi4d/mesh/robot_wrist.mp4) |

M 五条均有实测离台、搬运与放稳，六次开爪均晚于承重授权；五条的完整示范质量仍为 0/5。五条实测躯干均超过姿态评价参考，ep4 与 HOT3D 的最小机械余量分别为 −0.0006° 与 −0.0061°。锁定期间，执行器统计计划底盘 XY 相对上一下发位置偏离超过 5 mm 的行数。逐帧复查这些行，456、ep4、HOT3D、HOI4D 的底盘实测最大单步平移分别为 0.35、0.58、0.49、3.34 mm，Chairbottle 没有被标记的行。计划越过门槛和实测打滑应分别计数。局部支撑几何修正显著改善 Chairbottle 首段路径；强制用于简化支撑时，ep4 没有开爪，HOT3D 没有达到一秒独立放稳。五例不足以验证此选择对其他数据的泛化。

每条逐元素核对 M 和它选中的 A 或 U，在源帧、物理子步、关节、夹爪、物体、底盘、接触冲量、开爪和重抓等 14 组数组上全部一致；五条各自的 trace 文件哈希也与对应对照相同。三路视频均完整解码，各样本每路分别为 300、637、355、150、269 帧，与实测行数相等。头部视频可解码与目标入画分别验收，Chairbottle 的可见性见下文。[三组逐例数值及输入哈希](five/summary.json) · [物理回读核对代码](../../../pipeline/agent3/test/checks/compare_geometry_replays.py)

### 复现五条对照

从仓根运行，先按安装说明准备 SAPIEN、Pink 和冻结输入。命令按单卡串行执行。首次恢复原片请用输入清单核对哈希；每次运行使用独立输出目录。

~~~bash
source pipeline/portable_env.sh
: "${R1_PY:?set the SAPIEN interpreter}" "${PINK_PYTHON:?set the Pink interpreter}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
manifest=configs/mobile/mobile_suite.json
args=$("$R1_PY" -c 'import json, shlex, sys; from pathlib import Path; m=json.load(open(sys.argv[1])); print(shlex.join(m["runner_args"] + ["--config", str(Path(m["physics_config"]).resolve())]))' "$manifest")
"$R1_PY" pipeline/validate_mobile_suite.py "$manifest" --check-inputs
for mode in default always mesh; do
  flags="$args"
  case "$mode" in
    always) flags="$args --scene-geometry-correction" ;;
    mesh) flags="$args --mesh-backed-geometry" ;;
  esac
  "$R1_PY" pipeline/validate_mobile_suite.py "$manifest" --phase physics --regression-replay --jobs 1 --runner-args "$flags" --out "$work/$mode"
done
"$R1_PY" pipeline/agent3/test/checks/compare_geometry_replays.py "$work/default" "$work/always" "$work/mesh" "$work/summary.json"
~~~

## Chairbottle · 桌到木椅的路线可以更贴近冻结轨迹

左列是原片，中列 A 沿用起夹桌高度作为搬运下界，右列 B 按瓶子扫过的局部支撑碰撞网格计算净空，并校核目的支撑落姿。GIF 用相同执行行播放 F32–182，约为两份输出 MP4 播放速度的 2 倍。黑线为 Stage 0 指垫目标，红线为物理回读。下表距离另以瓶子中心计算。

![原视频及同帧的 A、B 两次物理执行](chairbottle/carry-ab.gif)

| 物理读回 | A · 默认 | B · 局部支撑几何 |
|---|---:|---:|
| 第一段搬运，同进度瓶中心误差 P95 | 255.31 mm | 63.24 mm |
| 第一段搬运，至该段冻结折线最近距离 P95 | 217.25 mm | 60.31 mm |
| F97 相对同一源帧的瓶中心误差 | 273.31 mm | 73.85 mm |
| 第二段搬运，同进度瓶中心误差 P95 | 67.26 mm | 58.22 mm |
| 第一段，下发至实测指垫位置误差 P95 | 7.47 mm | 7.40 mm |
| 第二段，瓶系抓姿相对锁定抓姿的平移偏差 P95 | 4.04 mm | 14.02 mm |
| 木椅授权／实际张开／重抓，执行行 | 166／173／224 | 163／168／224 |
| 白椅授权／实际张开，执行行 | 599／604 | 603／608 |
| 两处独立支撑满 1 秒 | 2/2 | 2/2 |
| 机器人碰支撑／自碰／物体碰地，帧数 | 0／0／0 | 0／0／0 |

P95 分段使用执行器记录的有效搬运进度，第一段两版各 119 行；第二段 A 有 345 行、B 有 347 行。“同进度”在线性插值的原物体轨迹上求目标点；“最近距离”只在本次连续搬运的源路径上找最近线段，可排除时间快慢，但不会检验同一段内的运动顺序。这两个量均以冻结的 3D 瓶轨迹为参考。原片独立物体姿态的标注误差尚未计入。原回合现场指出的 272 mm 是旧相对 pair 口径，与本表各列定义不同。[逐帧 A](chairbottle/baseline/layers.csv) · [逐帧 B](chairbottle/existing-local/layers.csv) · [算法与列定义](../../../pipeline/agent3/test/checks/compare_carry_layers.py)

A/B 同初态完整推进 PhysX，各有 592 个源帧和 45 个片尾执行行。B 的两处独立支撑窗口，位置跨度分别为 3.66 和 3.15 mm。B 在首段明显更贴路径，但第二段物体系偏移增大，躯干三段实测角度绝对峰值约为 96°、101°、62°；训练资格仍按物理报告。此处记录的 B 是候选，五样本的默认执行配置继续保留。[A 原回合与视频](../chairbottle-episode-20261202/chairbottle/REPORT.md) · [B 左原片右四视图](chairbottle/existing-local/source_and_sim.mp4) · [B 机身头部](chairbottle/existing-local/robot_head.mp4) · [B 右腕](chairbottle/existing-local/robot_wrist.mp4) · [B 物理判定](chairbottle/existing-local/verdict.json) · [B 接触与开爪](chairbottle/existing-local/contact_replay_frames.csv)

**未采用的尝试。** 在 B 的基础上，再让搬运高度更快接回原曲线。F97 至原折线降到 6.60 mm，但木椅放下后没有重抓，且全片记录 14 帧碰支撑、321 帧自碰。保留实验差分和物理 trace 作失败回归。[候选补丁](chairbottle/local-rejoin/rejected.patch) · [逐帧偏差](chairbottle/local-rejoin/layers.csv) · [失败判定](chairbottle/local-rejoin/verdict.json)

### 复现

从仓根运行，先装好[物理环境及 Pink](../../../docs/INSTALL.md)。每个 `out` 使用新目录。A 去掉最后的 `--scene-geometry-correction`；B 打开该开关。复现失败对照时可在 bff657f 的单独检出目录应用上述补丁，执行 B 命令。原 ep4 视频按清单哈希恢复后才能运行整套五样本。

~~~bash
source pipeline/portable_env.sh
: "${R1_PY:?set the SAPIEN interpreter}" "${PINK_PYTHON:?set the Pink interpreter}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=inputs/frozen/chairbottle
out=$(mktemp -d)
s=pipeline/agent3/stage2
"$R1_PY" "$s/replay_multicontact.py" "$f/package" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release \
  --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik \
  --config configs/mobile/mobile_physics_gates.json --scene-geometry-correction
"$R1_PY" "$s/audit_contact_replay.py" "$f/package" "$out/physics"
"$R1_PY" "$s/render_multicontact.py" "$f/package" "$out/physics" --source "$f/chairbottle.mp4" \
  --stage0 "$f/stage0_trace.npz" --registered-cameras "$f/registered_cameras_37frames.npz"
"$R1_PY" pipeline/agent3/test/checks/compare_carry_layers.py \
  "$f/package/paired_targets.npz" "$out/physics/multicontact_trace.npz" "$out/layers.csv"
~~~

### 躯干和平滑的负结果

B 继续打开原有 `--progressive-motion` 后，报告列出 401 个初始计划行发生变化，但最终下发关节、实测关节、指垫、底盘和物体状态数组与 B 逐元素相同。持物后重新求解的调用重新构建了求解选项。隔离试验把该代价也传给持物求解器，三段躯干峰值降到约 67°、76°、32°，同时失去两次开爪，整段没有独立放稳。候选归入失败记录，下次应联合验证姿态、持物路径与落座可达。[开关及数组读回](chairbottle/live-motion/control.json) · [试验差分](chairbottle/live-motion/rejected.patch) · [物理结果](chairbottle/live-motion/verdict.json)

对 B 冻结物体 ID 重新渲染头相机实例分割，637 行中看到瓶体像素为 0 行。独立头部 MP4 保留该物理安装和机身姿态。机器人的头部观测与原片配准相机需分别读取。[逐帧成像审计](chairbottle/existing-local/head_visibility.csv)

## 白椅换位后，原任务能否重新求解

仅将目标白椅沿世界 X 挪动 50 mm。外观节点、碰撞体、支撑中心及释放目标同步平移，原始视频、源帧、夹爪开合和木椅段保持原样。白椅对应的目标局部关系不变；这是一条从原示范派生的布局任务。执行器在行 549 就改变了实际底盘运动，早于目标平移首次写入的行 567。四组均从各自场景初态完整执行。本例覆盖一件家具的一种位移，未测整间房替换。

| 场景和求解 | 木椅授权／开爪／重抓 | 白椅授权／开爪 | 白椅独立支撑 1 秒内位置跨度 | 机器人碰支撑／自碰帧 |
|---|---|---|---:|---:|
| 原场景，默认 | 166／173／224 | 599／604 | 4.36 mm | 0／0 |
| 原场景，局部几何 | 163／168／224 | 603／608 | 3.15 mm | 0／0 |
| 白椅 +50 mm，默认 | 166／173／224 | 591／599 | 4.73 mm | 0／0 |
| 白椅 +50 mm，局部几何 | 163／168／224 | 591／598 | 4.27 mm | 0／0 |

换位后局部几何版的两处独立支撑均满 1 秒，白椅落座终态倾角约 0.52°、相对派生目标的 XY 误差 37.09 mm。默认版同一落点指标为 23.03 mm，倾角约 5.00°。这次路径更贴合和末端倾角下降，并没有同时改善最终平面精度。[默认版四视图](chairbottle/layout/default/source_and_sim.mp4) · [局部几何版四视图](chairbottle/layout/corrected/source_and_sim.mp4) · [局部几何版头部](chairbottle/layout/corrected/robot_head.mp4) · [局部几何版右腕](chairbottle/layout/corrected/robot_wrist.mp4) · [逐帧](chairbottle/layout/corrected/contact_replay_frames.csv)

用[布局测试脚本](../../../test/pipeline/chairbottle_support_variant.py)重建时，保留原 RAS 来源记录，派生碰撞和外观哈希单列；源包和目标包分开。复建得到相同 pair、碰撞和外观网格，再次执行局部几何版，整段物理 trace 逐字节一致。[派生清单](chairbottle/layout/variant_manifest.json) · [实测哈希比对](chairbottle/layout/portable_readback.json)

~~~bash
work=$(mktemp -d)
"$R1_PY" test/pipeline/chairbottle_support_variant.py \
  --source-package inputs/frozen/chairbottle/package --output-package "$work/package" --dx-mm 50
~~~

沿用上一节物理、审计和渲染命令，将包路径换为 `"$work/package"`。渲染的原片、Stage 0 以及源相机仍取自同一个 `inputs/frozen/chairbottle/`。计算派生任务的分层误差时也读取 `"$work/package/paired_targets.npz"`，与原视频的偏离需另列。

## HOT3D 002078 · 改站位能解决双手问题的哪一部分

固定官方手部 3D、父仓加权 SVD、夹爪目标、双臂全身 IK、关节步限以及原来的任务朝向。运动学试验在底盘局部坐标生成 0.08 m 间隔的对称九点候选。前 120 帧各按两手**各自有效观测**比较位置、姿态 P95，并筛除机身代理净空为负或超过机械步限的解。按四项归一化 P95 的最差一项及其总和选出局部前向 −0.08 m、左向 −0.08 m。零偏移重算与基线前 120 帧的四项分位数均一致。检查同片后 30 帧时固定这个站位。之前的探索已看过全片汇总，同片后段只能诊断时间变化。[九个候选](hot3d/station_selection.json) · [指标](hot3d/metrics.json) · [逐帧](hot3d/comparison_frames_F0_149.csv)

| P95 · 基线 → 候选 | 右侧位置 | 右侧姿态 | 左侧位置 | 左侧姿态 |
|---|---:|---:|---:|---:|
| 整段 F0–149 | 5.39 → 4.93 mm | 13.08 → 11.70° | 80.80 → 22.91 mm | 94.87 → 94.69° |
| 后段 F120–149 | 5.71 → 5.69 mm | 13.57 → 11.73° | 12.44 → 12.14 mm | 50.34 → 78.53° |

右手 150 帧有效，左手 138 帧有效。F110 左手位置从 112.16 降到 37.60 mm，但姿态仍差约 96°。候选机身代理最小净空 174 mm，选择段最小关节余量约 0.001°，仍接近机械极限。左手朝向和后段头部任务朝向均有退化，本轮保留运动学证据，未将该站位送入 Stage 1/2。四视图左栏采用转正后的同帧官方观测，实际求解仍核验冻结原片身份。[四视图 A/B](hot3d/four_view_AB_GT.mp4) · [头部 A/B](hot3d/head_AB.mp4) · [右腕 A/B](hot3d/wrist_AB.mp4)

在[双手复现说明](../../../pipeline/agent3/test/REPORT.md#hot3d-002078-双手映射)得到 `$run/B/package` 和 `$run/B/dual_stage0_trace.npz` 后，运行下面的诊断。脚本按 bff657f 的渲染器源代码构造对照，后续修改渲染器时应重新核对零偏移。两份脚本随本批次保存。

~~~bash
exp=outputs/experiments/mobile-iteration-20261203/hot3d/experiment
"$R1_PY" "$exp/station_sweep.py" --repo . --package "$run/B/package" \
  --trace "$run/B/dual_stage0_trace.npz" --train-end 120 --step-m .08 --out "$run/stations"
"$R1_PY" "$exp/run_station_local.py" --repo . --station-forward-m=-.08 --station-left-m=-.08 \
  --stage 0 --whole-body --ik-preflight --trace "$run/B/dual_stage0_trace.npz" \
  --package "$run/B/package" --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 --out "$run/selected"
~~~

## 为什么相同任务的两种第一人称画面差别很大

下图并排显示 Chairbottle 冻结 A 的原片、源相机配准到仿真后的画面、R1 真实安装位姿下的头相机。三个画面未裁切。F150–180 共 31 行；中栏会注明本行有配准还是沿用此前帧的相机位姿。F166 木椅授权、F173 实测开爪、F178 撤离。

![同一时刻的原片、同源仿真、R1 机身相机](chairbottle/camera/chairbottle_f150-180_triptych.gif)

R1 的相机刚性安装在躯干上，模型定义了光学旋转。按真正的光轴，基线光轴与底盘前向的夹角中位数约为 92°，木椅和白椅开爪附近瓶子在视野外。源片 592 帧里只有 37 个同帧注册相机，片尾续跑没有原片对应。冻结 A 中，同源视角有瓶子实例像素的帧数分别为沿用上次注册 **364/592**、取最近注册 **374/592**、在注册端点间对平移插值并对旋转做 SLERP **371/592**。这是仿真瓶子能否入画的指标，原片几何对齐仍需同帧掩膜评价。仅凭这组数字不替换相机策略。[逐帧像素与相机来源](chairbottle/camera/source_camera_pixel_support.csv) · [像素核算脚本](chairbottle/camera/audit_source_camera_support.py) · [三栏视频生成代码](chairbottle/camera/make_firstperson_triptych.py)

## 这批结果如何进入下一次验收

1. 保留 Chairbottle 两次开爪与重抓的物理回放作对照。下次先在 Stage 0 同帧检查安装光轴、躯干前向和任务物体投影，再求连续全身姿态。优先看物体入画帧数、光轴夹角、躯干姿态与两手实测误差，避免仅靠切换渲染视角掩盖姿态问题。
2. HOT3D 保留官方双手和同一冻结相机。按闭合轴和进爪轴分解目标到 FK 的旋转误差，用选择段和时间留出段分别判断是否来自腕轴映射、关节余量或 IK；在左手朝向通过之前，当前站位只作诊断。物理五条继续使用本报告列出的 pair。
3. Stage 2 继续复用相同五条物理验收。把同进度搬运误差、物体系抓姿滑移、碰撞、独立支撑、真实机头可见性分开报。带网格和简化支撑两类均需回归。局部几何、换位和失败尝试的代码留在本批次或 Agent 3 的测试入口；训练数据交付另验。

## Agent 3 同帧轴与相机站位复核

### Chairbottle · 相机 XY、朝向与 R1 高度

保留同一原片、夹爪参考、机器人、原片时间与工位。输入 pair SHA-256 为 `729d7922…dc968`。整段 592 帧中有 37 帧带已配准的源相机外参。方向取 OpenCV 光轴的世界 yaw/pitch；相机侧选站使用世界 XY，常规跟随使用相对起点的 XY 位移。头高由 R1 当前基座、躯干与固定安装外参的 FK 决定。三版使用相同 10° 单关节步限。相机误差仅统计真观测行，夹爪误差、可见像素与机身代理净空逐帧统计。可见定义为仿真瓶子至少有一个分割像素。

| 592 源帧的运动学检查 | 夹爪位置／姿态 P95 | 机头能看到瓶子 | 相机偏航绝对误差 P95 | 机身代理净空为负 | 视频 |
|---|---:|---:|---:|---:|---|
| 原站位，任务朝向 | 17.88 mm／36.27° | 57/592 | 165.78° | 178 帧 | [原片与四视图](stage0-axes/chairbottle/route/stage0_0_replay.mp4) · [头部](stage0-axes/chairbottle/route/stage0_0_head.mp4) · [右腕](stage0-axes/chairbottle/route/stage0_0_wrist.mp4) |
| 原站位，相机参考进全身 IK | 162.23 mm／84.59° | 169/592 | 180.00° | 236 帧 | [原片与四视图](stage0-axes/chairbottle/camera/stage0_0_replay.mp4) · [头部](stage0-axes/chairbottle/camera/stage0_0_head.mp4) · [右腕](stage0-axes/chairbottle/camera/stage0_0_wrist.mp4) |
| 相机侧选站，接触时固定底盘 | 11.36 mm／19.53° | 546/592 | 162.73° | 0 帧 | [原片与四视图](stage0-axes/chairbottle/stations/stage0_0_replay.mp4) · [头部](stage0-axes/chairbottle/stations/stage0_0_head.mp4) · [右腕](stage0-axes/chairbottle/stations/stage0_0_wrist.mp4) |

F40 原相机朝向 6.34°，源相机位置约 (1.31, 0.16, 0.79) m。原站位机头朝 −58.94°。只加相机任务后机头朝 14.36°，仍从另一处看，瓶子为 0 像素。按相机所在侧选站后机头约 (1.28, 0.21, 1.33) m，朝 11.09°，瓶子有 39 像素。原片头高和机器人头高相差约 54 cm，世界 XY 接近、视线可以同时成立。整段 37 个配准观测上，站位版机头与源相机的绝对 XY 偏差 P95 为 0.766 m，相对首帧的位移偏差 P95 为 0.718 m；首抓结果不能外推成整段相机跟随成功。

站位版四段接触窗的瓶子可见帧数为 13/13、13/13、7/7、7/7。最小代理净空 41.96 mm。F89、F92–95、F98–128、F319–328 是全部 46 帧不可见区间。跨工位的 F300，源相机与机头偏航相差 170.24°。冻结 Stage 0 中这时的瓶姿是补值。用它投到同帧源相机，物体中心相对光轴约 67°，这个值不能证明原片中人的注视点。运动学晋级口径为夹爪姿态 P95 ≤12°、最大 ≤25°，站位版实测 19.53°、27.21°，保留为候选。这里的净空是几何代理检查，承重、撤腕和滑移仍以物理记录为准。[全部逐帧数值](stage0-axes/chairbottle/stations/stage0_0_frame_errors.csv) · [运动学关节和双侧位姿](stage0-axes/chairbottle/stations/stage0_0_pose_readback.npz) · [工位及接触证据](stage0-axes/chairbottle/stations/contact_stations.json)

**未采用的转场尝试。** 保持三个站位、站间底盘路线和窗口不变，只在站间搬运用源相机方向替换盯住冻结瓶位的视线项。源偏航 P95 降到 96.14°，指垫位置／姿态 P95 为 6.35 mm／18.87°，但目标可见由 546 降至 345 帧，白椅放置窗只可见 6/7。将这次失败留在 history，下次应在搬运段联合检查底盘朝向、机头视野和夹爪可达性，接触窗保留已验证站位。[实验差异](stage0-axes/chairbottle/history/transfer-heading.patch) · [转场逐帧表](stage0-axes/chairbottle/history/transfer-heading-frames.csv) · [机头回放](stage0-axes/chairbottle/history/transfer-heading-head.mp4)

**旧物理回合中机头为何看不到瓶子。** 另取已经保存的两次物理回读 A/B，在木椅 F150–180 的 31 个源帧逐帧复算投影。A 全部 31 帧瓶心在机前、画幅外；B 有 26 帧瓶心在机后，另 5 帧在机前、画幅外。两次分割记录在这段都为零瓶子像素。F160 的 A 投影约为 (1919, 1617) px，机头图像为 480×270。这段有 F160、F167、F180 三帧带真实同源外参，其他帧的同源相机面板显式留空。右上面板按同一投影画出目标和实测指垫三轴；此包未提供世界系原手三轴。下方两幅为当时真实物理机头录屏，这个诊断直接读取历史 trace，并与已存的深度、投影及分割记录核对。[物理同帧四宫格](stage0-axes/chairbottle/physical/physical_four_view.mp4) · [62 行投影](stage0-axes/chairbottle/physical/physical_projection.csv) · [原物理 A/B 结果](../chairbottle-episode-20261202/chairbottle/REPORT.md)

### HOT3D 002078 · 原手、SVD 目标、双臂关节 FK

原始输入为官方双手 3D；转正后的源相机显示与同帧图像匹配。用源手的进爪、闭合和法向，对照父仓加权 SVD 写出的目标以及本次关节解算出的指垫 FK。右手有效 150 帧，左手有效 138 帧。左侧源轴到 SVD 目标的旋转误差 P95 为 1.86°，目标到 FK 的整体旋转误差 P95 为 94.87°，三个轴分别为 90.17°、79.00°、49.32°。以 F0–119 选择固定轴修正，在 F120–149 验证：固定补转 −90° 使误差由 50.34° 增至 74.42°。保留原映射。[同帧双手四视图](stage0-axes/hot3d/four_view.mp4) · [机头](stage0-axes/hot3d/stage0_0_head.mp4) · [右腕](stage0-axes/hot3d/stage0_0_wrist.mp4) · [分轴逐帧表](stage0-axes/hot3d/axis_frames.csv) · [轴与关节对照](stage0-axes/hot3d/axis_summary.json)

- F0–11 左手缺测。首次出现的 F12，基线姿态偏 114.47°；固定同帧底盘和躯干，以 F11 为初值、沿用 10° 步限单独求左臂，结果仍差 114.61°。允许同一帧在机械限位内自由初始化，可达 11.12°，这个解相对最初停放姿态的单关节最大变化为 138.89°。这定位了起手连续性与可用运动时间的问题。
- F110 左臂 joint2 抵到机械边界，基线 112.16 mm／96.50°。同一任务只换左臂初值，全身求解能走到另一分支，此帧降到 7.99 mm／18.27°，全段左侧姿态 P95 从 94.87° 降至 25.53°。代价是右手后段姿态 P95 从 13.57° 增至 24.33°，机身代理最小净空从 99.92 mm 降至 0.224 mm。这个候选也未晋级。下一次用双手首个共同有效窗生成站位和初态，再连续接回；独立计分左右手和净空，缺测帧保持缺测。[同输入初值对照](stage0-axes/hot3d/history/seed_only_ab.json) · [候选逐帧](stage0-axes/hot3d/history/seed_only_frames.csv)

### 复现与交付

在仓库根目录，设置已安装 SAPIEN 等依赖的 Python 路径。新的空目录保留每一次运行。

~~~bash
export R1_PY=/path/to/r1-environment/bin/python
batch=outputs/experiments/mobile-iteration-20261203/stage0-axes
bash "$batch/chairbottle/reproduce.sh" "$(mktemp -d)" 592
bash "$batch/hot3d/reproduce.sh" "$(mktemp -d)" --seed-ab
"$R1_PY" pipeline/agent3/test/checks/compare_head_frames.py "$(mktemp -d)" --start 150 --end 180
R1_PY="$R1_PY" bash test/pipeline/run_release_smoke.sh
~~~

HOT3D 复现会逐字节比较原发布基线 CSV，四视图使用仓库已有的同源转正视频和相机文件。Chairbottle 各对照使用同一个源视频、trace 与 pair；这三项 SHA 都在各自 FK 文件中。Stage 0 两条均未签发新 pair，五条既有物理回放与 Chairbottle 两次承重后开爪、木椅重抓继续作为历史回归。公共晋级检查现在也按同样口径核对有效左手的覆盖和 P95／最大残差。

## 12 月 3 日续验：尺度、双臂与 Agent 3–6

### 尺度误差首先出现在哪一层

| 同帧对照 | 实际测量 | 结论 |
|---|---|---|
| HOT3D 002088，ViDiHand2 对官方 MANO，48 帧双手可见 | 左／右掌宽的逐帧比值中位数为 1.035／1.042；拇、食指尖间距比值为 0.778／0.973。左手指距中位数从标注 42.24 mm 变成预测 33.04 mm | 左手指距缩小，手掌反而更宽。给三维世界加一个统一比例无法同时修正两项。此处只检验相机系手形。[逐帧表](../scale-bimanual-20261203/hot3d-002088/scale_frames.csv) · [输入哈希与统计](../scale-bimanual-20261203/hot3d-002088/scale.json) |
| HOT3D 002078，官方双手 → 原 SVD 目标 → R1 运动学 FK | 两手同时可见 138 帧。源指尖中点到目标的双手间距最大绝对变化 0.000107 mm。左侧从目标到 FK 的位置／姿态 P95 为 80.80 mm／94.87°，右侧为 5.39 mm／13.08°（右侧全部 150 帧） | 双手间距在目标写入时保留。大的左手残差出现在 R1 求解之后。这个检查不能标定世界里桌椅的绝对尺度。[分层统计](../scale-bimanual-20261203/hot3d-002078/scale/scale.json) · [逐帧手间距](../scale-bimanual-20261203/hot3d-002078/scale/scale_frames.csv) · [逐手姿态、关节和误差](stage0-axes/hot3d/axis_frames.csv) |

两段各用各自源帧与参考。002088 观察到的左手开口偏小，不能拿来解释使用官方真值的 002078 左臂姿态误差。要单独验证房间尺度，需要同一视频里有实测尺寸的物体或家具、米制深度及相机注册。机器人尺寸和场景比例本轮沿用冻结值。

002078 的冻结几何还记录了一项会影响画面判断的简化。罐子有碰撞网格，抓持弦宽约 65.7 mm；凳面和桌面只用半宽 0.15、0.20 m 的局部承重板表示。抓取参考锚定到已有的 456 夹爪种子，保持源竖直轴后重定了朝向。画面里桌子比机器人小，不能单凭这个比例推出手、罐子或整间房该放大多少。五样本回归用的 002078 冻结 pair 只有右手目标；此处的 150 帧历史双臂 pair 与双手 Stage 0 轨迹各自有独立哈希。[冻结几何与来源](../../../inputs/frozen/hot3d/package/geometry.json#L46-L63)

### 左手什么时候可达

用同一份 002078 双手目标和原求解器，让两只手在同一机器人姿态接受 FK 检查。

| 源帧 | 上一帧附近的连续解 | 允许重新选静态站位和构型 | 验收 |
|---|---|---|---|
| F12，左手首次可见 | 固定当前站位、关节每帧至多 10°，左手余差 9.35 mm／106.29° | 左手 0.08 mm／0.53°，右手 0.03 mm／0.17° | 该静态解相对原分支要横移底盘 334 mm，至少一个关节相对上一帧差 182.1°，左臂最小关节余量约 0.013°。单帧目标可以同时达到，这个构型无法一步连续接入。 |
| F110，放置接近 | 原连续解左手 112.16 mm／96.50°，右手 1.56 mm／5.96° | 左手改善到 4.77 mm／9.08°，右手朝向余差增到 30.82° | 在本次有限候选中没有找到同时满足两个朝向和连续性的解。此次只查了机身与支撑的简化净空，两臂互碰仍未验。 |

下一项 Agent 3 对照固定官方双手目标、场景和机器人尺度。在接触之前选择能同时覆盖双手的站位及种子，以两臂各自的逐帧残差、与上一帧的关节变化、关节余量和真实连杆碰撞筛选连续段；已确认的交互窗保持底盘停稳。先从左手首次可见前的可用时间检验能否到位，若时间不足则记录所需提前量。单帧静态解不写入执行 pair。[同帧轴与关节回放](stage0-axes/hot3d/four_view.mp4) · [两帧求解诊断](../../../pipeline/agent3/test/checks/stage0_axes_hot3d/bimanual_static.py) · [各分支、关节余量及输入哈希](../scale-bimanual-20261203/hot3d-002078/bimanual_static.json)

复现这两个源帧，使用已经安装 SAPIEN 的 R1 Python，在仓根运行。
~~~bash
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"${R1_SIM_PY:?set to the SAPIEN Python}" pipeline/agent3/test/checks/stage0_axes_hot3d/bimanual_static.py "$PWD" "$(mktemp -d)"
~~~

### 四个 Agent 这次实际验了什么

| 环节 | 实际执行 | 如何解释 |
|---|---|---|
| 3　运动学及物理回读 | 同帧测两侧目标到 FK；公共发布检查读回五条已有物理 trace。另外用一条历史双臂 HOT3D 执行试验了 16 列实际下发的导出 | 双臂下发与双手协作抓取分开判。该 150 帧回放左右夹爪的双指接触均为 0 帧，搬运放行和实测开爪均为 0。本例不签发训练通过。[原片与四视图](../scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/source_and_sim.mp4) · [头部](../scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/robot_head.mp4) · [右腕](../scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/robot_wrist.mp4) |
| 4　变体仿真 | 桌面 7，同一条 IK 与初态，用种子 7 单改物体摩擦，A/B 各跑 941 个 PhysX 子步。两版 F42 离台；A 在 F96 开爪，独立承重 0.532 s；B 未开爪 | 在这个重复试验里，改变摩擦足以改变释放结果。两版都不满足一秒放稳，作为扰动诊断保存。[两版实测](../scale-bimanual-20261203/agents3456/agent4-tabletop7/physx-seed7-friction-ab/comparison.json) · [配置与同一 IK 哈希](../scale-bimanual-20261203/agents3456/agent4-tabletop7/physx-seed7-friction-ab/manifest.json) |
| 5　回合数据 | 从两份历史实测重新导出 HDF5。HOT3D 双臂 150 行，94 项通过；Chairbottle 单臂 637 行，103 项通过。Chairbottle 两次实测开爪行 173、604，重抓行 224 | HOT3D 左臂 6 列指令和指垫实测均有 150 行，旧 trace 没记录左指当时下发的开口，缺失标志保留。新执行器逐帧记下实际写入驱动的左指命令。导出与校验通过只证明记录一致。[双臂 HDF5](../scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/episode.hdf5) · [双臂回读](../scale-bimanual-20261203/hot3d-002078/historical-bimanual-episode/validation.json) · [Chairbottle 回读](../scale-bimanual-20261203/agents3456/agent5-chairbottle/chairbottle/readback.json) |
| 6　离线标定 | 用发布的 R1 URDF 给 torso_joint4 加 10°；光学 yaw 同向变化 10.0°，pitch 变化约 0° | 验证关节与相机光学轴的方向约定。实机曝光时刻、安装外参与控制延迟仍待标定。[离线读数和 URDF 哈希](../scale-bimanual-20261203/agents3456/luna_offline/agent6_camera_yaw.json) |

### 从仓根复核

使用安装文档中已装 NumPy、SciPy、OpenCV、h5py 的 Python。下面两条尺度检查各写到自己的新目录。发布自检会从双臂 trace 重新生成 HDF5，重新解码视频，再和归档原始信号逐行比较。桌面摩擦试验另需 SAPIEN 环境。

~~~bash
a=outputs/experiments/scale-bimanual-20261203
d=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203
run=$(mktemp -d)
py="${R1_PY:-python3}"
"$py" pipeline/agent3/test/checks/audit_bimanual_scale.py hands \
  "$a/hot3d-002088/hand_observations.npz" "$a/hot3d-002088/official_reference.npz" --out "$run/002088"
"$py" pipeline/agent3/test/checks/audit_bimanual_scale.py stage0 "$d/official_landmarks.npz" \
  "$d/parent-svd/dual_stage0_trace.npz" outputs/experiments/mobile-iteration-20261203/stage0-axes/hot3d/axis_poses.npz \
  inputs/frozen/hot3d/package/retarget_debug.npz --out "$run/002078"
R1_PY="$py" bash test/pipeline/run_release_smoke.sh
# 选用安装了 SAPIEN 的 R1 Python
"${R1_SIM_PY:?set to the SAPIEN Python}" test/tabletop/tabletop7_friction_ab.py --seed 7
~~~


### 本次新跑的 HOT3D 双臂物理与视频

用上述历史双臂 pair 的原始字节、随仓同哈希碰撞网格和现行执行器，重新跑完 150 帧、1,250 个 PhysX 子步。此次是下发和回读的轻量测试：关闭接触策略、第二遍平滑及头部 IK。左手 F12 起有目标，138 行实际下发了左指驱动，前 12 行保留缺失；左指驱动伸出量为 16.93–24.64 mm，命令和关节回读的绝对差 P95 为 1.53 mm。两侧夹爪各自双指接触均为 0 帧，物体最大净空仅 0.63 mm，有 121 帧机器人碰支撑。该次执行没有夹起或释放。

新四视图、头部、右腕与 HDF5 全部绑定本次 trace `c2d63772…`。独立回读 94 项通过，左指指令的 138 个有效行逐元素匹配。实看片中 F110 的头部画面主要是浅色平面，难以辨认目标；本次不能用于验证头部跟随质量。另在旧回合的临时副本给 F12 左臂第 1 轴指令加 0.1 rad，读回准确报出左臂指令差异。[左臂与左指逐帧命令、实测及接触 CSV](../scale-bimanual-20261203/agents3456/hot3d-left-replay/left_command_rows.csv) · [本轮物理实测](../scale-bimanual-20261203/agents3456/hot3d-left-replay/measured_channels.json) · [原片与四视图](../scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/source_and_sim.mp4) · [头部](../scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/robot_head.mp4) · [右腕](../scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/robot_wrist.mp4) · [新 HDF5](../scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/episode.hdf5) · [逐项回读](../scale-bimanual-20261203/agents3456/hot3d-left-replay/episode/validation.json) · [负例](../scale-bimanual-20261203/agents3456/release-check/changed-left-command.json)

复跑上述物理诊断时，临时包沿用冻结目录中的相对路径几何、同一碰撞网格与执行种子，把已验证的双臂 pair 和对应清单一起放入。原来的五样本输入保留在原处。

~~~bash
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${R1_SIM_PY:?set to the SAPIEN Python}"
a=outputs/experiments/scale-bimanual-20261203
e="$a/hot3d-002078/historical-bimanual-episode/evidence"
run=$(mktemp -d)
cp -R inputs/frozen/hot3d/package "$run/package"
cp "$e/paired_targets.npz" "$e/agile_pair_manifest.json" "$run/package/"
"$py" pipeline/agent3/stage2/replay_multicontact.py "$run/package" "$run/physics" \
    --carry-path source --no-second-pass --no-head-ik --config configs/mobile/mobile_physics_gates.json
"$py" pipeline/agent3/stage2/render_multicontact.py "$run/package" "$run/physics" \
    --source inputs/frozen/hot3d/hot3d_002078_214camera.mp4 --stage0 "$e/stage0_trace.npz"
~~~

## HOT3D 002078 双臂预规划与可独立评测的数据

本轮从 `278eb45` 出发。主试验锁定 002078 的官方双手、当前世界注册与尺度，同一组 R1 指垫目标用于 A/B。检验接入、双臂跟随和自碰后，才允许用通过的轨迹写新 pair。桌面 7 用于独立验执行和数据交付，HOI4D 提供另一个单手物理回归。各实验各自计分。[后续计划与验收顺序](../../../docs/plan/agent_acceptance.md)

### 002078 相机的来源与转正

用 `hot3d_upright.py` 从官方 clip-002078.tar 的原生 Aria 214-1 流重新去畸变、生成 512 px 透视图并顺时针转正 90°。150 行的源帧号、外参、内参、有效标记和时间戳均与已发布校准逐元素相同，生成视频 SHA `d59fa34c…` 与发布的视频逐字节一致。原 RGB 编码的 SHA 是 `170db970…`，接触窗以原编码验证，四视图中的源图使用转正编码及对应相机。检查基于同一物体 ID，像素坐标变换的数值一致性最大差 1.80×10⁻¹³ px；这个数值衡量坐标变换计算，不衡量真实手姿的标注精度。[原生源包、相机哈希与逐项检查](../bimanual-lookahead-20261203/hot3d/camera_lineage.json)

### 002078 同帧双手能否连续接入

150 帧共用同一份官方双手目标、相机、世界尺度和物体几何。右手全程有效，左手首次有效是 F12。F26–36 和 F110–120 为已登记的抓、放窗口。沿用双手各自的位置 P95／最大 30／60 mm、姿态 P95／最大 12／25°。运动学每行从上一行的关节解接续。各数字均由实际写入仿真模型的关节和底盘重算 FK。此表反映空载运动学，受力抓放另行验收。

| 站位与预备 | F12 左手位置／角度 | F110 左手位置／角度 | F110 右手位置／角度 | 150 帧内双臂自碰 | 同帧影像和逐帧误差 |
|---|---:|---:|---:|---|---|
| A 原冻结解 | 22.05 mm／114.47° | 112.16 mm／96.50° | 1.56 mm／5.96° | 0 帧 | [四视图](../bimanual-lookahead-20261203/hot3d/before/rendered/four_view.mp4) · [头部](../bimanual-lookahead-20261203/hot3d/before/rendered/head.mp4) · [右腕](../bimanual-lookahead-20261203/hot3d/before/rendered/right_wrist.mp4) · [逐帧](../bimanual-lookahead-20261203/hot3d/before/rendered/axis_frames.csv) |
| 共享单站 | 79.47 mm／152.72° | 3.96 mm／69.40° | 54.07 mm／24.88° | 4 帧 | [四视图](../bimanual-lookahead-20261203/hot3d/after/rendered/four_view.mp4) · [头部](../bimanual-lookahead-20261203/hot3d/after/rendered/head.mp4) · [右腕](../bimanual-lookahead-20261203/hot3d/after/rendered/right_wrist.mp4) · [逐帧](../bimanual-lookahead-20261203/hot3d/after/rendered/axis_frames.csv) |
| 双工位 | 38.06 mm／109.82° | 11.97 mm／44.57° | 2.78 mm／6.52° | 0 帧 | [四视图](../bimanual-lookahead-20261203/hot3d/two-station/after/rendered/four_view.mp4) · [头部](../bimanual-lookahead-20261203/hot3d/two-station/after/rendered/head.mp4) · [右腕](../bimanual-lookahead-20261203/hot3d/two-station/after/rendered/right_wrist.mp4) · [逐帧](../bimanual-lookahead-20261203/hot3d/two-station/after/rendered/axis_frames.csv) |
| B 双工位＋首见预备 | 0.004 mm／0.01° | 19.80 mm／65.52° | 5.78 mm／3.04° | 0 帧 | [四视图](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/rendered/four_view.mp4) · [头部](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/rendered/head.mp4) · [右腕](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/rendered/right_wrist.mp4) · [逐帧](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/rendered/axis_frames.csv) |

准备版从原初态用了 14 个关节子区间（0.467 s），F0–11 左手按第一次有效目标准备，观测标志仍记为缺测。F11→12 最大关节步长 4.15°，F12 左臂最近限位余量 5.37°。两个工位的底盘在两段交互窗内均保持不动，转场每行最大 10.88 mm、0.299°。抓取窗双手均通过；放置窗右手通过，左手姿态失败。双工位未预备版在 F110 碰到左臂第 2 关节上限，准备版碰到第 6 关节上限。F109→110 左手源目标只移动 0.15 mm、转动 0.82°。这个片段的主要问题可以定位到连续双臂求解。位置单项会漏判。[准备与关节余量](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/selection.json) · [双工位逐帧](../bimanual-lookahead-20261203/hot3d/two-station/after/metrics.csv)

把双工位候选的底盘固定在原位，用相同双手目标独立求解 F110。四组种子中有两组达到双手单帧误差要求。误差较小的一组左手 1.63 mm／3.83°，右手 0.034 mm／0.20°；左臂最近机械限位余量仅 0.008°。相对原 F109 的关节指令，最大单轴角度差 282.36°，按 10° 单步上限至少需要 29 个区间。独立静态解说明现有站位下能找到同时对准的构型；能否从已经验过的起夹姿势沿源轨迹安全抵达，还要计算整段连接。两组通过误差门槛的 F110 静态构型都做了 327 对自身形状的独立采样，均无穿透，最近跨臂距离分别为 254.32 和 249.23 mm。原 F109 的关节是运动学指令，此处没有动力学实测。优先从终点的多个可达构型反向求解，与正向路径在转场段对接；同时评价两臂误差、关节余量、自碰和连续性。[固定站位对照与四组种子](../bimanual-lookahead-20261203/hot3d/static-station-test/bimanual_static.json) · [采样构型到关节名称和源帧的映射](../bimanual-lookahead-20261203/hot3d/static-station-test/collision_candidate_map.json) · [F110 静态构型碰撞明细](../bimanual-lookahead-20261203/hot3d/static-station-test/collision_audit/F110_seed3/collision_summary.json)

碰撞审核按每个源帧和每个准备姿态独立采样。准备版全部 150 帧覆盖 SRDF 筛选后的 327 对自身连杆形状，含 41 对跨臂组合，最近跨臂距离 2.44 mm，最近其他自碰距离 2.22 mm。还需连续时间的扫掠检验。对桌和凳的额外查询存在漏报形状对，保守的躯干／底盘支撑代理最小间隙为 −2.82 mm，不能据此签署整机对环境的净空。共享单站在 F80 首次出现两指互碰，F83 穿入 2.55 mm。每个审核目录保存帧表、摘要和逐连杆对明细（`collision_pairs.csv.gz`；解压内容的 SHA 对应摘要中的 `pair_csv`）。[准备版逐帧碰撞](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/audit-source/collision_frames.csv) · [准备段碰撞](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/audit-preroll/collision_summary.json) · [共享站位碰撞](../bimanual-lookahead-20261203/hot3d/after/audit-source/collision_summary.json)

首见预备只使用未来首次有效的目标，需排查左手提前碰罐。用本片罐体 GLB 的凸包和 R1 URDF 碰撞形状逐帧检查 F0–11，12 帧 × 11 个左侧连杆全部覆盖。最小可证间距下界为 583.17 mm（F1，左指 2），这段预备未发现提前接触。此项只覆盖该段源帧时刻和该罐体。[物体网格及检查定义](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/preposition_object_clearance/object_clearance_summary.json) · [逐帧](../bimanual-lookahead-20261203/hot3d/two-station-prepared/after/preposition_object_clearance/left_preposition_object_frames.csv)

**交接判定**　HOT3D 002078 的 Stage 0 前运动学仍未通过。F110 独立头部画面主要看见简化的场景支撑，容器轮廓难以辨认；此处用同帧原片、目标轴和 FK 轴验姿态。各视频中黑线表示右指垫目标，红线表示本次关节 FK，双手工具轴和左右手误差单独显示。物体按原参考展示。这里未生成可交接的新 pair，后续的空载动力学、Stage 1 接触与 Stage 2 物理抓放均未启动；本报告上文的历史物理记录单列。下一轮保留准备版作为 F12 参照；其他数据可直接推进下文的 Agent 3–6 评测。

发布回读从 GitHub 另取本分支，校核四组共 12 个 MP4 的内容 SHA，并实际解码 1,800 帧；四份渲染逐帧表均为 150 行。桌面两份 HDF5 各 113 行、四个相机逐帧读回，HOI4D 的 269 行 episode 通过 94 项检查。

从仓根运行。`R1_PY` 指向已安装 SAPIEN、R1 资产和项目依赖的 Python。结果写入新目录，源帧不随预备或减速改变。

~~~bash
source pipeline/portable_env.sh
: "${R1_PY:?set to the SAPIEN environment interpreter}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
t=pipeline/agent3/test/checks/stage0_axes_hot3d
cal=outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203
pkg=inputs/frozen/hot3d/package
work=$(mktemp -d)
"$R1_PY" "$t/run_lookahead.py" . "$work" --mode shared
"$R1_PY" "$t/run_lookahead.py" . "$work/two-station" --mode two-station
"$R1_PY" "$t/run_lookahead.py" . "$work/two-station-prepared" --mode two-station --prepare-first-valid
"$R1_PY" "$t/recompute_lookahead_metrics.py" "$work"
"$R1_PY" "$t/bimanual_static.py" . "$work/static-station-test" --candidate-dir "$work/two-station/after"
st="$work/static-station-test"
"$R1_PY" "$t/export_static_collision_candidates.py" . "$st/bimanual_static.json" "$work/two-station/after/candidate_poses.npz" "$st"
for pose in "$st"/collision_candidates/*.npz; do
  name=$(basename "$pose" .npz)
  "$R1_PY" "$t/audit_self_collision.py" . "$pose" "$st/collision_audit/$name" --package "$pkg"
done
for d in "$work/before" "$work/after" "$work/two-station/after" "$work/two-station-prepared/after"; do
  mask=()
  if test -f "$d/candidate_poses.npz"; then mask=(--candidate-poses "$d/candidate_poses.npz"); fi
  "$R1_PY" "$t/render_candidate_views.py" . "$pkg" "$d/axis_poses.npz" "$cal/official_two_hands_upright.mp4" "$d/upright_cameras.npz" "$d/rendered" --trails "${mask[@]}"
  "$R1_PY" "$t/audit_self_collision.py" . "$d/axis_poses.npz" "$d/audit-source" --package "$pkg"
  if test -f "$d/pre_roll.npz"; then
    "$R1_PY" "$t/audit_self_collision.py" . "$d/pre_roll.npz" "$d/audit-preroll" --package "$pkg"
  fi
done
prep="$work/two-station-prepared/after"
"$R1_PY" "$t/check_preposition_object_clearance.py" . "$pkg" "$prep/candidate_poses.npz" "$prep/axis_poses.npz" "$prep/preposition_object_clearance"
~~~

### 可接手的新视频 · HOT3D 002075

官方 Aria 原片中，右手从桌上取牛奶盒，移到架面，在片尾撤离。原片 150/150 行有左右手 MANO、同一只纸盒的世界位姿和 RGB 相机外参。原生世界坐标下，盒子首尾相距 800.28 mm，首十帧相对首帧最大位移 0.203 mm，末十帧相对末帧最大位移 0.230 mm。F120 右拇指／食指尖至盒坐标原点为 122／136 mm，F149 为 431／421 mm。指尖到原点的距离可辅助辨认撤手，和指尖到表面的距离以及架面承重需要分别测量。

[带源帧编号的原片](../bimanual-lookahead-20261203/hot3d-002075/source_review.mp4) · [逐帧物体、相机及指尖距离](../bimanual-lookahead-20261203/hot3d-002075/source_frames.csv) · [双手原生 3D](../bimanual-lookahead-20261203/hot3d-002075/official_hand_landmarks.npz) · [来源和尺度记录](../bimanual-lookahead-20261203/hot3d-002075/source_summary.json)

新 NPZ 含 `src_frames`、`timestamp_ns`、`J_left/right`（150 × 20 × 3，HOT3D 世界系、米）、`mano_valid_left/right`、关节映射与源包哈希。两侧均与独立逐手运行的官方 MANO FK 逐元素一致，150 帧原片已解码。参数存在与摄像头可见性是两个信号。下一步使用**本片**相机和桌／架观测确定 R1 世界变换、构建两处支撑碰撞，再走同一 Stage 0。机器人在这条新视频上的抓放尚待运行。没有使用 002078 的世界变换或旧 pair。

在安装 HOT3D toolkit、相容的 NumPy 与 Chumpy，并取得 MANO 授权模型的 Python 环境中，从仓根复现。只核对 RGB 和原始对象／相机时可省略 `--mano-models`。本机使用 NumPy 1.24 时对旧 Chumpy 使用 NumPy 1.23 的标量别名兼容环境。

~~~bash
: "${HOT3D_CLIPS:?directory containing clip-002075.tar}" "${MANO_MODELS:?directory containing MANO_LEFT.pkl and MANO_RIGHT.pkl}"
python pipeline/agent3/test/checks/inspect_hot3d_alternative.py   "$HOT3D_CLIPS/clip-002075.tar" 17 outputs/hot3d-002075-source --mano-models "$MANO_MODELS"
~~~

### 换片后的执行对照 · HOI4D 纸盒

使用五条公共清单中原有的 HOI4D 行，原片 F31–299，右手目标共 269 行。Stage 0 的位置误差 P95／最大 4.64／4.85 mm，姿态 6.70／6.95°，最大关节单步 9.09°。物体轨迹只有 2 行独立观测，267 行补全；本例可验单手执行。缺少已注册的源相机外参，机头为 R1 的任务朝向。[Stage 0 四视图](../bimanual-lookahead-20261203/hoi4d/stage0/stage0_0_replay.mp4) · [逐帧误差](../bimanual-lookahead-20261203/hoi4d/stage0/stage0_0_frame_errors.csv) · [指标](../bimanual-lookahead-20261203/hoi4d/stage0/metrics.json)

物理 A 从发布的冻结 pair `3b18e22f…` 实际推进 4,754 个 PhysX 子步。离台净空最高 72.95 mm，F177 支撑授权、F180 实际张开；紧接开爪的第一段独立支撑为 0.268 s，从 F185 起另有完整 250 子步独立承重，1 s 内跨度 2.22 mm。机器人碰支撑与自碰均为 0 帧。搬运相对起夹锚点最大滑移 20.22 mm，F115 首次超过 10 mm；躯干姿态评价超限，冻结回归有放稳结果，整段示范质量仍未通过。三路视频各解码 269 帧。[原片与四视图](../bimanual-lookahead-20261203/hoi4d/physics/source_and_sim.mp4) · [机头](../bimanual-lookahead-20261203/hoi4d/physics/robot_head.mp4) · [右腕](../bimanual-lookahead-20261203/hoi4d/physics/robot_wrist.mp4) · [逐帧接触](../bimanual-lookahead-20261203/hoi4d/physics/contact_replay_frames.csv) · [滑移及开爪审核](../bimanual-lookahead-20261203/hoi4d/physics/contact_replay_audit.json) · [物理判定](../bimanual-lookahead-20261203/hoi4d/physics/verdict.json)

本次修复了公共物理审计遇到空的夹持锚点观测时在旧版 SciPy 上中断的问题。缺测分位数记为 null。已从空输出目录重新运行物理、审核、合成、报告四个阶段，全部以 0 退出。复现使用与公开五条清单相同的参数；先配置含 SAPIEN 的 `R1_PY` 和含 Pink 的 `PINK_PYTHON`。

~~~bash
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
suite=outputs/experiments/bimanual-lookahead-20261203/hoi4d/suite.json
work=$(mktemp -d)
"$R1_PY" pipeline/validate_mobile_suite.py "$suite" --check-inputs
"$R1_PY" pipeline/validate_mobile_suite.py "$suite" --phase preflight --out "$work/kinematic" --jobs 1
"$R1_PY" pipeline/validate_mobile_suite.py "$suite" --phase physics --regression-replay --out "$work/physics" --jobs 1
~~~

Agent 5 将本次 HOI4D 实际执行导出为一个 269 行的 [episode.hdf5](../bimanual-lookahead-20261203/hoi4d/physics/episode.hdf5)。关节名称由同一 SAPIEN 平面底盘模型读取，视频、相机和 trace 以合成时记录的 SHA 校验。94 项读回检查通过，包含目标与实测状态、开爪事件及逐行媒体同步。[验证结果](../bimanual-lookahead-20261203/hoi4d/physics/episode_readback.json)

~~~bash
sample=outputs/experiments/bimanual-lookahead-20261203/hoi4d/physics
python pipeline/agent5/test/robotwin/check_mobile_episode.py "$sample/episode.hdf5" --pair inputs/frozen/hoi4d/package/paired_targets.npz
~~~

### 7 号片尾续跑 · 能否独立承重与留在落点

以公开的 113 帧冻结包为输入，复用已有 `extend_settle.py`，把最后一行命令保持 30 个控制周期。重新从同一初态推进 SAPIEN。前 113 行的源帧、实际物体、关节、底盘目标和实测、下发手臂和指爪、双指接触与独立支撑共十组字段逐元素相同。新增行 113–142 是仿真续跑。新增的 **250/250 个物理子步**都由蓝盘独立承重，使释放后的连续独立支撑达到 **1.532 s**。相对于原片末态，鸭子在续跑中的最大横移 **7.381 mm**，最终横移 **1.190 mm**；按原版末 15 帧指标漂移 **7.971 mm**，超过该指标的 3 mm。只看末态会漏掉中间的摆动。[前缀和续跑复核](../bimanual-lookahead-20261203/tabletop7/settle-extension/prefix_check.json) · [逐帧物理](../bimanual-lookahead-20261203/tabletop7/settle-extension/replay/physics_frames.csv) · [判定](../bimanual-lookahead-20261203/tabletop7/settle-extension/replay/verdict.json)

从仓根运行；以下两个临时链接只用于让旧的续跑工具读取公开的冻结包和 IK，原输入只读。

~~~bash
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
mkdir -p "$work/layout/refined_ik"
ln -s "$PWD/inputs/tabletop/7/frozen/package" "$work/layout/refined"
ln -s "$PWD/inputs/tabletop/7/frozen/ik_plan.npz" "$work/layout/refined_ik/ik_plan.npz"
"$R1_PY" examples/pickplace7-mobile-grasp/extend_settle.py "$work/layout" "$work/extended" --settle-frames 30
"$R1_PY" examples/tabletop/7/replay_frozen.py "$work/extended/refined" "$work/replay" --plan "$work/extended/refined_ik/ik_plan.npz"
~~~

### 桌面 7 可以怎样验 Agent 3–6

原版保留了熟悉的桌面、鸭子和蓝盘。113 帧实测底盘相对起点最大平移 **183.16 mm**、转向 **6.04°**。另从原版第一行的世界站位重解整段，保留同一场景与动作，代表近似驻点的独立对照。原版和驻点版都有自己的原生 trace。两版四视图均有正面、俯视、侧面和右腕相机，7 号现有相机配置里的 `robot_fpv` 安装在右腕。

| 测试 | 原冻结 IK，允许小范围移动 | 从相同起点重新解驻点 IK |
|---|---|---|
| Agent 3，标准摩擦 | F42 双指持鸭离台，F96 实际张开；蓝盘独立支撑 0.532 s，末 15 帧漂移 3.801 mm | 实测距指定站位最大 0.486 mm，指垫规划误差 P95 0.498 mm，物理跟随误差 P95 51.48 mm。F43 离台，接触蓝盘后没有得到承重开爪授权，3 帧机器人碰家具 |
| Agent 4，同初态、同 seed，只改鸭子碰撞材质 | 摩擦倍率 0.81477，F42 离台，未开爪 | 同倍率 F43 离台，未开爪。底盘目标与标准摩擦版逐行相同，末段自适应落座造成 23 行手臂下发不同 |
| Agent 5，导出后与 trace 逐项核验 | [113 帧 HDF5](../bimanual-lookahead-20261203/tabletop7/agent4-physics-friction/tabletop-7/7/baseline/episode_diagnostic.hdf5) · [四视图](../bimanual-lookahead-20261203/tabletop7/agent4-physics-friction/tabletop-7/7/baseline/four_views.mp4) · [腕部](../bimanual-lookahead-20261203/tabletop7/agent4-physics-friction/tabletop-7/7/baseline/robot_fpv.mp4) | [113 帧 HDF5](../bimanual-lookahead-20261203/tabletop7/fixed-base/baseline/episode_diagnostic.hdf5) · [四视图](../bimanual-lookahead-20261203/tabletop7/fixed-base/baseline/four_views.mp4) · [腕部](../bimanual-lookahead-20261203/tabletop7/fixed-base/baseline/robot_fpv.mp4) |

两个 HDF5 均通过 4 路图像、相机矩阵及关节／指爪／底盘／物体记录的核对，均保留 `training_data_pass=false`。旧入口曾在写入 HDF5 前引用未定义的 `digest`。公开入口现重新计算输入包身份，两种故意错配（trace、资产包）均抛出预期异常。Agent 6 的离线检查涵盖关节／相机方向、驱动命令与仿真状态差值。名义机身 yaw 增加 10° 时光学 yaw 也增加 10°；仿真没有硬件传感器时钟或真实手眼标定。RoboTwin 独立策略成功率及实机复现留给后续条件具备时评测。[分项结果](../bimanual-lookahead-20261203/tabletop7/results.json) · [驻点逐帧](../bimanual-lookahead-20261203/tabletop7/fixed-base/baseline/physics_frames.csv) · [统一 1 s 复核](../bimanual-lookahead-20261203/tabletop7/fixed-base/a6-trace-audit-support-1s.json) · [驻点及数据导出复现命令](../bimanual-lookahead-20261203/tabletop7/REPRODUCE.sh)

从仓根运行 `"$R1_PY" test/tabletop/tabletop7_friction_ab.py --seed 7` 可复现原移动参考及其材质变体。驻点对照用上面的脚本传入新的输出目录。两种试验均复用仓内冻结资产。
