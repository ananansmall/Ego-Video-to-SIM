# A4.1 · 缓存一条示范后，能生成多少条有效数据

本页保留首轮证据。更新后的三组落点对照、已导出的完整 HDF5 和机头可见性见[后续验收](#agent3456-followup)。

同一批次使用 **3 条独立原视频，3 个零偏置对照和 6 个非零变体**。九条完整 R1 回放均结束，HOI4D 的两个新目标均实际落在预期方向且独立放稳 1 秒。ep4 的两个变体和 Chairbottle 的两个变体均未完成各自的全任务。按严格正示范口径，本批纳入训练 **0 条**。另有一次 Chairbottle 的环境错误重试；不把重试算作新视频或新变体。[计划、共用代码与可复制命令](../../../docs/agent4/a4_1/README.md)

## 同一落点生成器，用在两条原片

每片各自核对冻结源视频、pair、碰撞资产及实测释放 trace。用支撑自身的 X 方向设置偏置，同一套规则生成动作，无须重新提手或重建场景。以下 F 为各自原片帧号，目标和实际落点的区别见物理 trace。所有回合都核对了 R1 实际加载的 pair SHA。耗时为共享服务器的实测墙钟时间，无完整冷启动和单 A6000 对照。

| 原片 | 支撑局部 X 偏置 | 实际开爪 | 满 1 秒独立放稳 | 搬运最大滑移 | 完整物理耗时 |
|---|---:|---|---:|---:|---:|
| HOI4D 纸盒 | 0 | F180 | 是 | 20.22 mm | 109.9 s |
| HOI4D 纸盒 | +25 mm | F189 | 是 | 20.56 mm | 91.7 s |
| HOI4D 纸盒 | −25 mm | F181 | 是 | 20.45 mm | 110.4 s |
| ep4 小烧瓶 | 0 | F831 | 否 | 6.76 mm | 99.8 s |
| ep4 小烧瓶 | +25 mm | 未开 | 否 | 3.65 mm | 86.1 s |
| ep4 小烧瓶 | −25 mm | F831 | 否 | 6.85 mm | 99.9 s |

六次目标生成约 0.009–0.012 s/次，物理 86.1–110.4 s/次，物理后的审计 5.6–5.9 s/次。两片都有固定初态下的零偏置实跑。HOI4D +25 mm 的三路视频额外渲染约 32.9 s，实际计时不含上传。此处的“成本”不包含首次抽取、模型安装或训练。若只改光照，可在同一物理 trace 上重新渲染；统计中它增加一套观测，不增加一次新的移动操作。

与同一原片零偏置相比，取撤腕后首个合格的独立承重 1 秒，统计碰撞网格中心在支撑局部 XY 的平均位置。HOI4D +25 的实测位移为 **(+33.42, −6.73) mm**，与设定向量的距离 **10.78 mm**。−25 的实测为 **(−29.51, +3.31) mm**，距离 **5.59 mm**。ep4 的三次执行都没有合格的独立承重窗口，最终落点记为空。HOI4D 各次还有 16 行提前搬运记录、约 20 mm 夹持滑移；这批放稳的纸盒可作诊断示范，尚不宜扩充训练集。[六次落点、计时与各项判据](placement/results.json)

独立支撑预筛另完成八次短仿真。两片的 0、±25 mm 均通过，故意移出支撑面的 +1,000 mm 均被筛除；整批含启动实测 17.9 秒。ep4 正好说明预筛的边界：落点能承重，机器人执行仍会在卸力阶段失败。[支撑预筛实测](support-screen/results.json)

HOI4D +25 的数据可直接查看。NPZ 的 `source_frames` 是源帧，`actual_object` 是物体实测位姿，`q_actual` 是机器人关节实测，`measured_opening` 是开爪回读。保留原输入时标与派生意图的区别。视频中黑线参考父 Stage 0，红线为本次实测，不能据两线间距直接判定派生目标的误差。[物理视频](placement/hoi4d/plus25/physics/source_and_sim.mp4) · [机头](placement/hoi4d/plus25/physics/robot_head.mp4) · [右腕](placement/hoi4d/plus25/physics/robot_wrist.mp4) · [派生 pair](placement/hoi4d/plus25/package/paired_targets.npz) · [物理回合 NPZ](placement/hoi4d/plus25/physics/multicontact_trace.npz) · [逐帧 CSV](placement/hoi4d/plus25/physics/contact_replay_frames.csv) · [开爪及滑移审计](placement/hoi4d/plus25/physics/contact_replay_audit.json)

## 移动目标家具的另一项对照

Chairbottle 只移动白椅，对应世界 X ±25 mm。源视频、木椅、物体系抓姿和门控保持原样。原布局另用相同代码与选项重新执行。三组都是 **F165 授权，0 次实测开爪、0 次重抓、0 次独立放稳**。三组 637 行的实际物体、实际关节、开爪和重抓序列逐元素相同，命令参考 `target_pair` 随布局变化。失败发生在第一站木椅，白椅实测落点缺失。末帧物体之间相差 0 mm，只描述这三次停在了同一状态。+25 首次因未设置 `PINK_PYTHON` 失败，保留该次状态；显式设置后从初态重新跑。原片与资产未改变。[三次实测与逐项比对](chairbottle/summary.json) · [当前公共执行器](../../../pipeline/agent3/stage2/replay_multicontact.py) · [过往可重现的 +50 mm 双工位证据及提交](https://github.com/ananansmall/Real2SimGripper/commit/436dd41)

## 版本、文件与下一步

本轮从 `c411365` 出发，首个提交 `4f27382` 给出生成器和计划，第二个提交交付可运行测试、分项计时、视频及本报告。`278eb45..c411365` 是上一批的 11 次提交。本轮的“3 个对照、6 个变体”是物理回合口径。主仓 `main` 仍保持原发布状态。

- 正式执行继续使用 Agent 3 原有入口、物理配置和阈值。本轮新增的可选方法均在 [test/agent4/a4_1](../../../pipeline/agent4/a4_1/)。
- 先把 HOI4D 保留为“新目标进入实测运动”的对照。选择另一个原片进行跨视频扩量之前，先复现其零偏置，只有完整抓、放、撤腕并保持稳定，才把它列为能产生训练正例的父示范。
- 对 Chairbottle，先在相同环境比对当前零偏置与历史冻结版第一次不同的承重、卸力和开爪读数。对 ep4，先复核原版末段完成独立支撑所需时长。两者的基线未通过，扩大偏置范围会增加待诊断回合。
- 下一阶段的指标是每个严格合格回合花费多少时间，以及按原视频隔离的留出集成功率。按 A4.1 计划新增同类零件的独立原片，再验“从 A 移植动作到 B”，本次覆盖的两源分别用了各自的轨迹。

视频复现示例，运行前按计划完成相应变体，设置 `batch` 为该次输出的父目录。

~~~bash
source pipeline/portable_env.sh
case_dir="$batch/placement/hoi4d/plus25"
mapfile -t src < <(python3 -c 'import json; c=json.load(open("configs/mobile/mobile_suite.json"))["cases"]["hoi4d"]; print(c["video"]); print(c["stage0"])')
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$case_dir/package" "$case_dir/physics" --source "${src[0]}" --stage0 "${src[1]}"
~~~

Chairbottle 的三次对照从同一冻结输入起步。先在上面设置好的新批次中给每次回放分配独立目录，使用本项目已提供的 R1 和 Pink 解释器。

~~~bash
for dx in 0 25 -25; do
  run="$batch/chair-layout/$dx"
  mkdir -p "$run"
  pkg=inputs/frozen/chairbottle/package
  if [ "$dx" != 0 ]; then
    "$R1_PY" test/pipeline/chairbottle_support_variant.py --source-package "$pkg" --output-package "$run/package" --dx-mm "$dx" || exit 1
    pkg="$run/package"
  fi
  "$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$pkg" "$run/physics" --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config configs/mobile/mobile_physics_gates.json --scene-geometry-correction || exit 1
  "$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$pkg" "$run/physics" || exit 1
done
~~~

<a id="agent3456-followup"></a>

## 继续验收 Agent 3 → 4 → 5 → 6

**同一份 pair 每次只改变一项。** A 为本报告第一批的原执行器；B 启用持物下滑反馈；C 在 B 上额外启用落座连续 IK。HOI4D 的零偏置和 ±25 mm 均从各自相同的派生包和初态重新跑完。HOT3D 采用自己的冻结抓姿和原配置验证跨视频表现。物体、重力、摩擦、关节速度及 50/40 mm 放行条件沿用原设置。

**更正第一批的提前搬运计数。** 原表的 HOI4D 16 行、ep4 7 行来自“底盘锁住时仍有规划移动请求”。使用每个锁站段开始前一帧的实测底盘作为锚点重算，HOI4D 三条回放的最大 XY 漂移均为 1.875 mm，ep4 三条为 0.719–1.188 mm；六次均无超过原 5 mm 容差的锁站行。规划请求仍保留为诊断字段。[六回合重算](followup/diagnostics/corrected_placement.json)

**抓持和落点可以分开定位。** 原 HOI4D 使用物体系下的实测抓持锚点；+25 mm 纸盒双指仍在接触，F114 的累计相对滑移已超过 10 mm。原规则只在站定阶段使用接触力补偿。B 使用指垫坐标系中物体沿重力方向的新增下滑量，在已确认腾空且持续双指承载时小幅收紧。实测宽度受原机械和抓姿行程约束，首次闭爪仍须停稳。第一版算出了补偿，但移动期间被最终开口门控拦住，+25 mm 的滑移仍有 17.55 mm。[第一版与原始对照](followup/carry-feedback/hoi4d/plus25/comparison.json)

B 改善了夹持，同时暴露了下放时的关节衔接问题。+25 mm 在 F166 进入放置时，腕部任务目标的 XY 步长为 0，B 的下发 FK 却走了 28.04 mm，实测盒子走了 27.00 mm。此时底盘已停稳，从持物运动切回离线关节解。C 在这一段沿前一帧实测关节解继续求解，同帧下发 FK 横移 **0.054 mm**，实际盒子横移 **0.734 mm**。以下落点误差统一为首个合格的独立放稳窗口内，实际物体中心与该变体目标中心在支撑局部 XY 的距离。

| HOI4D 支撑局部目标 | 搬运最大滑移 A → B → C | 最终落点误差 A → B → C | C 承重授权 → 实际开爪 | C 独立放稳 |
|---|---|---|---|---|
| [0 mm](followup/seat-ik/hoi4d/zero/comparison.json) | 20.22 → 5.56 → 5.56 mm | 22.62 → 40.17 → 1.83 mm | F177 → F179 | 1.000 s，位置跨度 0.0065 mm |
| [+25 mm](followup/seat-ik/hoi4d/plus25/comparison.json) | 20.56 → 5.56 → 5.56 mm | 32.66 → 47.92 → 3.40 mm | F177 → F179 | 1.000 s，位置跨度 0.0001 mm |
| [−25 mm](followup/seat-ik/hoi4d/minus25/comparison.json) | 20.45 → 5.42 → 5.42 mm | 17.88 → 38.05 → 3.68 mm | F177 → F179 | 1.000 s，位置跨度 2.0751 mm |

C 三次均达到真实离台、独立放稳，机械关节在限，机器人与支撑的碰撞帧及门控自碰均为 0。三个目标来自同一条原片。以 C 的零偏置为对照，±25 mm 的实际支撑局部位移为 (+24.20, −1.54) 和 (−25.62, −1.85) mm。躯干姿态的原评测参考仍未达到：+25 mm 第三段在首次闭爪附近 F56 达到 39.55°，原版也在这一帧出现同一峰值。本轮沿用躯干软代价；机械关节限位与姿态参考分别记录。训练正例接收数仍为 0。

三条 C 回放使用代码提交 [df4f9ac](https://github.com/ananansmall/Real2SimGripper/commit/df4f9ac) 的下放逻辑。部分回执在提交前记录了父提交；逐文件 SHA、原始对照及复现命令一起保留。[四视图与原片](followup/seat-ik/hoi4d/plus25/physics/source_and_sim.mp4) · [机头](followup/seat-ik/hoi4d/plus25/physics/robot_head.mp4) · [右腕](followup/seat-ik/hoi4d/plus25/physics/robot_wrist.mp4) · [逐帧审计](followup/seat-ik/hoi4d/plus25/physics/contact_replay_frames.csv)

**用另一条原片验证 HOT3D。** 原执行器 A 和只加滑移反馈的 B 都完成离台及 60 行搬运，收到承重授权后仍未测到开爪。启用落座连续 IK 的 C 在 F120 承重授权，F138 实测开爪，F139 撤腕净空达标。片尾 F149 时，撤腕后的观测时长不足 1 秒。随后仅启用已有的 `verification.observe_released_tail`，从相同初态重跑。前 150 行的 95 个逐行字段完全一致；片尾外另有 15 个仿真行，物理回读确认连续 250 个子步仅由支撑承重，合格 1 秒窗口内位置跨度 0.00080 mm。第三段躯干峰值为 23.34°，F3 的机械关节最小余量为 −0.0000415°；均保留原口径判定。此回合记录的是右手执行。[开爪前后对照](followup/seat-ik/hot3d/comparison.json) · [首 150 行与额外观察](followup/seat-ik/hot3d-observe/identity_and_tail_check.json) · [逐帧审计](followup/seat-ik/hot3d-observe/physics/contact_replay_frames.csv) · [原片与四视图](followup/seat-ik/hot3d-observe/physics/source_and_sim.mp4) · [机头](followup/seat-ik/hot3d-observe/physics/robot_head.mp4) · [右腕](followup/seat-ik/hot3d-observe/physics/robot_wrist.mp4) · [续跑用配置](followup/seat-ik/hot3d-observe/config/mobile_physics_gates.observe_released_tail.json)


**Agent 5 与 Agent 6。** HDF5 使用新回放的 `loaded_pair_sha256`、控制时间、实际关节和物姿、开爪及相机帧；导出器不自动给予训练标签。相机复核用 HDF5 里的关节和底盘位姿独立走 URDF 链，分别与头部和右腕记录比较。历史 HOI4D 冻结文件的相机中心与当前模型接近，但头部和腕部方向最大分别差约 120° 和 180°；保存为旧安装约定的负对照。当前 +25 mm 原版与修正回合分别读回，独立实机标定及 Sim2Real 成功率尚无数据。

推荐直接读取 C 的 +25 mm 回合，269 行、15 fps，HDF5 证据对照 94 项通过。头部安装链最大位置/方向偏差 0.00134 mm / 0.000083°，右腕 0.00089 mm / 0.000079°。对冻结实测关节和物体状态重新渲染分割后，269 帧均无纸盒像素，中心投影也全部在画面外；没有已配准的原片相机外参。当前机头视频能证明渲染和坐标一致，还需要单独做面向任务物体的视线规划。[C 的 HDF5](followup/episode-seat/hoi4d-plus25/episode.hdf5) · [从零组装并导出 HDF5](followup/episode-seat/README.md) · [94 项证据回读](followup/episode-seat/readback.json) · [Agent 6 相机检查](followup/episode-seat/agent6/hoi4d_plus25_c_mounts.json) · [可见性逐帧 CSV](followup/seat-ik/hoi4d/plus25/head_visibility.csv) · [原版对照 HDF5](followup/episode-review/hoi4d-plus25/episode.hdf5)

**如何复现。** 从仓根设置 `R1_PY` 和 `PINK_PYTHON`，运行下面的命令。这里使用已发布的 HOI4D +25 mm 派生包。将 `level` 设为 A、B、C 可重复三组实验，输出各自写入新目录；把 `v` 换成 `zero` 或 `minus25` 可跑同片另两个目标。HOT3D 使用 `inputs/frozen/hot3d/package`。有原视频和 Stage 0 时，用前文渲染命令为实际执行的 `package`、`physics` 配对出片。

~~~bash
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${R1_PY:?set R1 simulation Python}" "${PINK_PYTHON:?set Pink Python}"
d=outputs/experiments/agent4-1-20261203
v=plus25
package="$d/placement/hoi4d/$v/package"
batch=$(mktemp -d "$PWD/outputs/experiments/carry-ab.XXXXXXXX")
mapfile -t common < <(python3 -c 'import json; print(*json.load(open("configs/mobile/mobile_suite.json"))["runner_args"], sep="\n")')
for level in A B C; do
  flags=()
  if [ "$level" != A ]; then flags+=(--carry-slip-feedback); fi
  if [ "$level" = C ]; then flags+=(--continuous-seat-ik); fi
  phy="$batch/$level/physics"
  "$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$package" "$phy" "${common[@]}" --config configs/mobile/mobile_physics_gates.json "${flags[@]}" || exit 1
  "$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$package" "$phy" || exit 1
done
"$R1_PY" pipeline/agent4/a4_1/test/compare_feedback.py "$package" "$batch/A/physics" "$batch/B/physics"
"$R1_PY" pipeline/agent4/a4_1/test/compare_feedback.py "$package" "$batch/B/physics" "$batch/C/physics"
~~~


复核 HOT3D 时，在上述命令中选用 `inputs/frozen/hot3d/package`，在 C 组的 `--config` 后传入 [片尾观察的配置](followup/seat-ik/hot3d-observe/config/mobile_physics_gates.observe_released_tail.json)。这份配置与发布配置相比只增加了观察开关。视频中的片尾续跑只计入仿真时长。抽看原片与仿真对照，HOT3D 左侧仍是原数据的广角斜置画面，当前对照没有验证原片转正或原相机到机头的方向映射。

下一轮从两个已定位的问题入手。先对同一条 HOI4D 复核 F56 的底盘站位与躯干姿态，并逐帧检查目标是否进入机头视锥。两个问题各自做开关对照，保留本轮的抓稳、落点和 1 秒放稳作回归。通过后才用另一条独立原片统计增强成功率。Agent 6 本轮完成的是仿真相机安装链检查，真机执行和恢复初态后的整段指令重放仍待单独验证。

<a id="station-view"></a>

## 到站姿态与机头视线的物理对照

本轮从 `85df425` 的已放稳回合继续，站位和机头分别对照。[目录归属](../../../docs/workflow/repository_layout.md) · [执行计划](../../../docs/plan/camera_mobile_sim.md)

本轮在两条独立原片上新增 8 次完整物理回放。HOI4D 的原落点及两个 ±25 mm 变体共用一条源视频。每次 A/B 固定该目标的 pair、几何、初态和 50/40 mm 门控。HOT3D 沿用原对照的片尾观察配置。黑线表示 Stage 0 目标指垫中心，红线表示物理实测指垫中心。

| 原片和方案 | 机头见到物体的行 / 总行 | 确认搬运行数 | 搬运最大滑移 | 承重授权 → 实际开爪 | 放稳 1 秒 / 落点误差 |
|---|---:|---:|---:|---|---|
| [HOI4D +25 mm 原版](followup/station-view/hoi4d/carry-gaze/comparison.json) | 0/269 | 82 | 5.56 mm | F177 → F179 | 通过 / 3.40 mm |
| [HOI4D +25 mm 固定底盘](followup/station-view/hoi4d/stance/fixed-base/comparison.json) | 0/269 | 0 | 无确认搬运 | F185 → F226 | 通过 / 10.35 mm |
| [HOI4D +25 mm 全程朝向物体](followup/station-view/hoi4d/gaze/comparison.json) | 147/269 | 0 | 无确认搬运 | 无 → 无 | 未通过 / 缺失 |
| [HOI4D +25 mm 只在搬运朝向物体](followup/station-view/hoi4d/carry-gaze/comparison.json) | 84/269 | 83 | 7.69 mm | F177 → F199 | 通过 / 3.05 mm |
| [HOI4D −25 mm 只在搬运朝向物体](followup/station-view/hoi4d/minus25-carry-gaze/comparison.json) | 79/269 | 77 | 7.08 mm | F177 → F180 | 通过 / 4.24 mm |
| [HOI4D 原落点只在搬运朝向物体](followup/station-view/hoi4d/zero-carry-gaze/comparison.json) | 83/269 | 80 | 8.03 mm | F177 → F182 | 通过 / 5.93 mm |
| [HOI4D +25 mm 只在搬运纠正视野边界](followup/station-view/hoi4d/carry-frustum/comparison.json) | 0/269 | 83 | 5.70 mm | F177 → F182 | 通过 / 3.98 mm |
| [HOT3D 原版](followup/station-view/hot3d/carry-frustum/comparison.json) | 114/165 | 60 | 0.57 mm | F120 → F138 | 通过 / 6.37 mm |
| [HOT3D 只在搬运朝向物体](followup/station-view/hot3d/carry-gaze/comparison.json) | 103/150 | 60 | 0.71 mm | F125 → 无 | 未通过 / 缺失 |
| [HOT3D 只在搬运纠正视野边界](followup/station-view/hot3d/carry-frustum/comparison.json) | 117/165 | 60 | 0.65 mm | F120 → F124 | 通过 / 7.56 mm |

落点误差取第一个合格的独立放稳窗，通过碰撞网格表面质心在支撑局部 XY 与配对目标比较。固定底盘组虽能放稳，但没有确认搬运。原站位在 F56 的躯干第三段倾角为 39.55°，固定底盘增至 42.11°。全程朝向物体组的双指承载为 0，机器人接触支撑达 234 行；物体可见本身不足以证明交互完成。

只在搬运施加方向代价，HOI4D +25 mm 在确认搬运的 83 行中有 80 行看到纸盒，承重授权到实际开爪的 23 行仍有 0 行看到。其实际关节、物体、底盘、臂命令和夹爪读数在首次搬运 F70 之前与原版逐元素一致。−25 mm 搬运 77 行可见 75 行。对同一 HOT3D 原片，搬运朝向物体发生 8 行碰支撑，虽获承重授权，最终未实测开爪。改为按原渲染内参只惩罚视锥外方向，确认搬运 60 行可见 53 行（原版 50 行），F120 承重授权，F124 实测开爪；恢复独立放稳。两种方案均为显式启用。各样本的躯干评测参考仍有超出，HOT3D 的视野边界组机械关节最小余量为 −0.00056°。这些回合均未获严格训练资格。

**Agent 5 与 Agent 6 的复核。** HDF5 只记录相应回放的物体、关节、开口、时间轴与相机。机头分割 CSV 新增对象 ID 和运行 trace 的 SHA。用不同运行的 HDF5 与同帧号旧表交叉测试，第 0 行投影中心即相差 877.4 px，检查拒绝使用那份像素数。[故意错配负例](followup/station-view/hoi4d/episode-audit/gaze-vs-plus25-csv.json) · [HOI4D 分阶段可见性](followup/station-view/hoi4d/episode-audit/carry-gaze-matched.json) · [HOT3D 分阶段可见性](followup/station-view/hot3d/carry-frustum/coverage.json)。本轮只覆盖仿真机头、右腕与物理回读，原片外参映射和真机执行另外验收。

| 查看一个完整回合 | 原片与四视图 | 独立机头 | 独立右腕 | 数据与回读 |
|---|---|---|---|---|
| HOI4D +25 mm 搬运朝向 | [对照视频](followup/station-view/hoi4d/carry-gaze/physics/source_and_sim.mp4) | [机头](followup/station-view/hoi4d/carry-gaze/physics/robot_head.mp4) | [右腕](followup/station-view/hoi4d/carry-gaze/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hoi4d/carry-gaze/episode/episode.hdf5) · [回读](followup/station-view/hoi4d/carry-gaze/readback.json) · [逐帧 CSV](followup/station-view/hoi4d/carry-gaze/physics/contact_replay_frames.csv) |
| HOI4D −25 mm 搬运朝向 | [对照视频](followup/station-view/hoi4d/minus25-carry-gaze/physics/source_and_sim.mp4) | [机头](followup/station-view/hoi4d/minus25-carry-gaze/physics/robot_head.mp4) | [右腕](followup/station-view/hoi4d/minus25-carry-gaze/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hoi4d/minus25-carry-gaze/episode/episode.hdf5) · [回读](followup/station-view/hoi4d/minus25-carry-gaze/readback.json) · [逐帧 CSV](followup/station-view/hoi4d/minus25-carry-gaze/physics/contact_replay_frames.csv) |
| HOI4D 原落点搬运朝向 | [对照视频](followup/station-view/hoi4d/zero-carry-gaze/physics/source_and_sim.mp4) | [机头](followup/station-view/hoi4d/zero-carry-gaze/physics/robot_head.mp4) | [右腕](followup/station-view/hoi4d/zero-carry-gaze/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hoi4d/zero-carry-gaze/episode/episode.hdf5) · [回读](followup/station-view/hoi4d/zero-carry-gaze/readback.json) · [逐帧 CSV](followup/station-view/hoi4d/zero-carry-gaze/physics/contact_replay_frames.csv) |
| HOT3D 搬运视野边界 | [对照视频](followup/station-view/hot3d/carry-frustum/physics/source_and_sim.mp4) | [机头](followup/station-view/hot3d/carry-frustum/physics/robot_head.mp4) | [右腕](followup/station-view/hot3d/carry-frustum/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hot3d/carry-frustum/episode/episode.hdf5) · [回读](followup/station-view/hot3d/carry-frustum/readback.json) · [逐帧 CSV](followup/station-view/hot3d/carry-frustum/physics/contact_replay_frames.csv) |
| 全程朝向失败例 | [对照视频](followup/station-view/hoi4d/gaze/physics/source_and_sim.mp4) | [机头](followup/station-view/hoi4d/gaze/physics/robot_head.mp4) | [右腕](followup/station-view/hoi4d/gaze/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hoi4d/gaze/episode/episode.hdf5) · [回读](followup/station-view/hoi4d/gaze/readback.json) · [逐帧 CSV](followup/station-view/hoi4d/gaze/physics/contact_replay_frames.csv) |
| HOT3D 实测未开爪 | [对照视频](followup/station-view/hot3d/carry-gaze/physics/source_and_sim.mp4) | [机头](followup/station-view/hot3d/carry-gaze/physics/robot_head.mp4) | [右腕](followup/station-view/hot3d/carry-gaze/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hot3d/carry-gaze/episode/episode.hdf5) · [回读](followup/station-view/hot3d/carry-gaze/readback.json) · [逐帧 CSV](followup/station-view/hot3d/carry-gaze/physics/contact_replay_frames.csv) |
| HOI4D 视野边界未见纸盒 | [对照视频](followup/station-view/hoi4d/carry-frustum/physics/source_and_sim.mp4) | [机头](followup/station-view/hoi4d/carry-frustum/physics/robot_head.mp4) | [右腕](followup/station-view/hoi4d/carry-frustum/physics/robot_wrist.mp4) | [HDF5](followup/station-view/hoi4d/carry-frustum/episode/episode.hdf5) · [回读](followup/station-view/hoi4d/carry-frustum/readback.json) · [逐帧 CSV](followup/station-view/hoi4d/carry-frustum/physics/contact_replay_frames.csv) |

**从仓根复现。** 先按项目说明设置已安装的 `R1_PY` 和 `PINK_PYTHON`。每次传入一个新的输出目录。HOI4D 的零偏置及 −25 mm 使用同级 `zero`、`minus25` 包。对照参数可选 `off`、`fixed-base`、`whole`、`carry` 或 `carry-frustum`。脚本会按套件记录取原片与 Stage 0，顺序完成回放、渲染、HDF5 导出和分阶段视野核查。

~~~bash
d=outputs/experiments/agent4-1-20261203
runner=pipeline/agent3/test/checks/replay_object_gaze.sh
e=outputs/regression/five-intake-20261202
work=$(mktemp -d "$PWD/outputs/experiments/station-view.XXXXXXXX")
bash "$runner" "$d/placement/hoi4d/plus25/package" "$work/hoi4d" "$e/hoi4d/episode/evidence/multicontact_trace.npz" carry
bash "$runner" inputs/frozen/hot3d/package "$work/hot3d" "$e/hot3d/episode/evidence/multicontact_trace.npz" carry-frustum "$d/followup/seat-ik/hot3d-observe/config/mobile_physics_gates.observe_released_tail.json"
~~~

**视频抽查。** 按导出视频的零起始行，HOI4D 第 101 行与 HOT3D 第 84 行的机头均可见机械臂，但腕视角画面主要是黑红轨迹和低纹理背景，难以凭这些画面辨认双指接触。两条左栏保留数据源画面，HOT3D 可见原鱼眼边缘。机头物体分割、相机挂载回读与物理接触各自提供不同证据。下一轮在相同搬运行同时量腕部的目标分割像素、双指可见性和原片相机方向，再判断第一视角是否可作示范。

**下一轮的准入项。** 让到站候选同时满足夹爪可达和释放端物体可见，用同一个选择器评两条原片。先看接近及释放段，再查搬运、落点和碰撞有没有退化。优先保留两个已放稳的冻结对照。此次覆盖两条独立原片，三个 HOI4D 目标按同源变体统计。
