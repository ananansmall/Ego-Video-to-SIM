# Agent 3 · 搬运开始时预选释放站位的朝向

本批固定原片、箱体或杯子的物体系抓姿、场景、原物体路径、夹持反馈、连续下放 IK 和开爪门控。A 是已发布的同模式物理运行，B 在实测离台后试算终点底盘航向。每条原片的 A/B 只变这一项。HOI4D 延续搬运朝向模式，HOT3D 延续搬运视锥模式。

## 复现

从仓根设置 R1_PY、PINK_PYTHON，使用安装说明中的 R1 和 Pink 环境。传入新的输出目录，实测比较使用同源 pair 哈希。

~~~bash
d=outputs/experiments/agent4-1-20261203
a=$d/followup/station-view
trace=outputs/regression/five-intake-20261202
b=$(mktemp -d "$PWD/outputs/experiments/release-station.XXXXXXXX")
runner=pipeline/agent3/test/checks/replay_object_gaze.sh
check=pipeline/agent4/a4_1/test/compare_feedback.py
hp=$d/placement/hoi4d/plus25/package
cp=inputs/frozen/hot3d/package
hc=configs/mobile/mobile_physics_gates.json
cc=$d/followup/seat-ik/hot3d-observe/config/mobile_physics_gates.observe_released_tail.json
bash "$runner" "$hp" "$b/hoi4d" "$trace/hoi4d/episode/evidence/multicontact_trace.npz" carry "$hc" release-station
bash "$runner" "$cp" "$b/hot3d" "$trace/hot3d/episode/evidence/multicontact_trace.npz" carry-frustum "$cc" release-station
"$R1_PY" "$check" "$hp" "$a/hoi4d/carry-gaze/physics" "$b/hoi4d/physics" --station-view --config "$hc"
"$R1_PY" "$check" "$cp" "$a/hot3d/carry-frustum/physics" "$b/hot3d/physics" --station-view --config "$cc"
~~~

## 物理结果与逐帧复验

| 原片 | 试算源帧 / 选中航向偏移 | 搬运 / 释放期间机头可见行 | 承重授权 → 实测开爪 | 最大滑移 / 独立承重 / 落点误差 |
|---|---|---|---|---|
| HOI4D +25 mm | F70 / 0° | 80/83、0/23 | F177 → F199 | 7.69 mm / 1 秒 / 3.05 mm |
| HOT3D | F41 / 0° | 53/60、6/6 | F120 → F124 | 0.65 mm / 1 秒 / 7.56 mm |

HOI4D 的 −15° 和 +15° 相对原站均提高了视锥残差，所以选回原站。HOT3D 的 −15° 将视锥残差由 0.346 降至 0.308，位姿代价由 0.00000674 增至 0.00000716，因此也选回原站。这些是相同目标、单终点 IK 的加权代价。三站的 XY 相同，各候选保留在本次 verdict。两组 A/B 的关节、底盘、物体、指垫、双指接触、实测开爪及源帧逐元素一致。两个回合保持放稳，均未通过全段躯干参考评价；HOI4D 的释放端视野仍不合格。首次使用错误的 Pink 环境在试抓时退出，计入环境启动失败；表中两条完整运行使用与 A 相同的 R1 与 Pink 环境。

| 样本 | 物理与数据 | 视频 |
|---|---|---|
| HOI4D | [候选与判定](hoi4d/physics/verdict.json) · [物理 A/B](hoi4d/comparison.json) · [逐元素核对](hoi4d/trace_comparison.json) · [分段可见性](hoi4d/coverage.json) · [HDF5](hoi4d/episode/episode.hdf5) · [回读](hoi4d/readback.json) | [四视图](hoi4d/physics/source_and_sim.mp4) · [机头](hoi4d/physics/robot_head.mp4) · [右腕](hoi4d/physics/robot_wrist.mp4) |
| HOT3D | [候选与判定](hot3d/physics/verdict.json) · [物理 A/B](hot3d/comparison.json) · [逐元素核对](hot3d/trace_comparison.json) · [分段可见性](hot3d/coverage.json) · [HDF5](hot3d/episode/episode.hdf5) · [回读](hot3d/readback.json) | [四视图](hot3d/physics/source_and_sim.mp4) · [机头](hot3d/physics/robot_head.mp4) · [右腕](hot3d/physics/robot_wrist.mp4) |

下一步先校验打分器。HOT3D 在原站预测物体中心越出视锥，真实释放时六行均看到杯子。应把同帧物体中心投影、分割轮廓及实测相机位姿分开对齐，并区分预测关节姿态与实际下放姿态。完成此项后，在同一释放段增加支撑边缘可达的 XY 候选，按经过验证的全位姿误差容差和沿途净空筛选，再用同一判据回归两片。

## 释放时究竟是头姿偏了，还是物体偏了

用相同输入重新积分两条回放，把终点 IK 试算的头部光学位姿、目标中心和目标源帧保存在各自的 prediction-replay 中。两次新 trace 的 SHA-256 分别匹配原回合 HDF5 记录，因而可以逐行复用渲染和分割。比较固定的落点目标在两种相机位姿下的投影，再用实际头姿比较目标与实测物体中心。以下为首个承重授权帧，像素坐标原点为左上，图像宽高为 480×270。

| 回合 | 预测头姿投影目标 (u,v) | 实际头姿投影同一目标 | 实际物体投影 | 预测终点头姿与实际头姿之差 | 物体与目标中心之差 |
|---|---|---|---|---|---|
| HOT3D F120 | (514,467) | (334,243) | (334,244) | 327 mm、50.5° | 6.1 mm |
| HOI4D F177 | (926,418) | (870,454) | (875,458) | 82 mm、4.1° | 2.9 mm |

HOT3D 在释放的六行中物体中心和分割都入镜。误判在固定目标、切换预测头姿至实测头姿时就出现。HOI4D 在释放的 23 行中两者均未入镜，其手中纸盒确实处于机头视野之外。这里比较的是静态终点 IK 解和执行到释放时的实际状态，不能据此单独归因为控制器延迟。下一轮应保存连续下放解的预期头姿和最终下发关节的 FK，先核哪一级开始偏离实测；HOT3D 作为假阴性回归，HOI4D 作为真实出画回归。用这两项校验后再扩展底盘 XY 候选。

[HOT3D 六行](hot3d/release_prediction.json) · [HOI4D 二十三行](hoi4d/release_prediction.json)。复核命令从仓根执行：

~~~bash
d=outputs/experiments/agent3-station-20261203
for x in hoi4d hot3d; do
  "$R1_PY" pipeline/agent6/test/checks/check_release_prediction.py "$d/$x" "$d/$x/prediction-replay"
done
~~~

## 释放时的三层 FK 与桌边 XY 对照

[HOT3D 六个授权行的机头视频](hot3d/release_overlay.mp4)和[HOI4D 二十三个授权行的机头视频](hoi4d/release_overlay.mp4)沿用原机头帧率。右栏依次列出旧终点 IK 的目标中心、实测头姿下的同一目标中心、实测物体中心；位于画面内的点会叠加到左栏。单次复现用 `python pipeline/agent6/test/checks/render_release_overlay.py <run> <run>/prediction-replay <out.mp4>`。

**仅平移机头的几何参照。** 保持原回放每个授权行的相机朝向、Z 和实测物体不变，求一个对全部授权行都有效的世界 XY 平移，使物体中心落入 480×270 的像素边界。HOT3D 的最短平移为零。HOI4D 为 (+300.7, +237.3) mm，长度 383.1 mm。此位移是上述固定姿态假设下的相机位移；机器人改变躯干、朝向后需要重新求解并检查可达性、碰撞及分割遮挡。

~~~python
import h5py
import numpy as np
from scipy.optimize import minimize

for case in ("hot3d", "hoi4d"):
    with h5py.File(f"outputs/experiments/agent3-station-20261203/{case}/episode/episode.hdf5") as h:
        rows = h["events/authorized_release"][:].astype(bool)
        cam = h["vision/T_world_head_sapien"][:][rows]
        obj = h["object/T_world_object"][:][rows, :3, 3]
        K = h["vision/K_head"][:]
        w, height = h["vision/head_size_wh"][:]

    def margins(xy):
        ray = obj - cam[:, :3, 3] - np.r_[xy, 0.]
        f, left, up = np.einsum("nji,nj->ni", cam[:, :3, :3], ray).T
        return np.r_[f, K[0,2]*f-K[0,0]*left, (w-1-K[0,2])*f+K[0,0]*left,
                     K[1,2]*f-K[1,1]*up, (height-1-K[1,2])*f+K[1,1]*up]

    fit = minimize(lambda xy: xy @ xy, [0., 0.], constraints=dict(type="ineq", fun=margins),
                   method="SLSQP", tol=1e-10)
    assert fit.success and margins(fit.x).min() >= -1e-8
    print(case, fit.x, np.linalg.norm(fit.x))
~~~

**HOT3D F120 分层对照。** 标准物理复跑仅开启 `--record-lower-ik` 记录连续下放解。两片新 trace SHA 分别与原回放逐字节相同。以同一 R1 URDF、同一机头光轴和世界系底盘计算每层的头部 FK。下表的角度是两个三维旋转的相对角，不能当作同一轴上的有符号数相加。

| 授权帧 | 旧静态终点预测 → 连续下放解 | 连续下放解 → 最终下发 FK | 下发 FK → 实测头姿 |
|---|---|---|---|
| HOT3D F120 | 51.22° / 319.86 mm | 1.08° / 13.48 mm | 0.34° / 5.28 mm |
| HOI4D F177 | 5.24° / 90.25 mm | 3.28° / 11.62 mm | 0.31° / 4.60 mm |

HOT3D 的独立静态 IK 从搬运开始时的关节种子求释放端抓姿。连续下放在 F101 到站后从当时的关节、底盘和物体系抓姿接续，在 F120 评估时已经处于末端保持。两个解面对相近的夹爪目标，给出了不同的机头姿态。50.5° 主要出现在这两条求解路径之间。本次对照只定位层级；躯干各关节单独造成多少角差尚未分解。

**用实测释放姿态选 XY，再完整回放。** 这是同一录像的第二遍规划。HOT3D 原站连续 6/6 行中心可见，评分器保留零偏移。HOI4D 在输入包给定半径 0.23 m 内，以 5 mm 网格比较 6625 个候选；没有一个候选在保持基线头姿的预测中让中心入画。选取仅用于诊断的 (+185,+135) mm 偏移，按原片路径在搬运中渐变下发，抓姿、夹持、释放门控和仿真配置沿用原版。

| HOI4D 实测 | 原站 | 非零 XY |
|---|---:|---:|
| 搬运期间机头看到纸盒 | 80/83 | 80/83 |
| 释放授权期间机头看到纸盒 | 0/23 | 0/9 |
| 授权 → 实测开爪 | F177 → F199 | F177 → F185 |
| 最大滑移 / 落点误差 | 7.69 / 3.05 mm | 9.95 / 12.10 mm |
| 开爪后独立支撑 | 1 秒 | 1 秒 |
| 机器人碰支撑 / 自碰门触发 | 0 / 0 行 | 0 / 0 行 |

非零组 F153 已实测停稳；F177 实际底盘相对原站平移 (+168.8,+109.2) mm，合计 201.1 mm，距本次下发的底盘目标 0.53 mm。两个版本均未通过整段躯干参考评价。原控制继续作为对照。两组释放时长不同，比较使用各自的授权行。新 episode 的 94 项回读均通过，三路视频各解码 269 帧。

[HOI4D 候选](hoi4d/xy-test/planning.json) · [HOT3D 保留原站的依据](hot3d/xy-test/score.json) · [物理 A/B](hoi4d/xy-test/physical_ab.json) · [分阶段分割](hoi4d/xy-test/candidate/coverage.json) · [四视图](hoi4d/xy-test/candidate/physics/source_and_sim.mp4) · [机头](hoi4d/xy-test/candidate/physics/robot_head.mp4) · [右腕](hoi4d/xy-test/candidate/physics/robot_wrist.mp4) · [完整回合](hoi4d/xy-test/candidate/episode/episode.hdf5)

~~~bash
d=outputs/experiments/agent3-station-20261203
pkg=outputs/experiments/agent4-1-20261203/placement/hoi4d/plus25/package
out=$(mktemp -d "$PWD/outputs/experiments/xy-repeat.XXXXXXXX")
"$R1_PY" pipeline/agent3/test/checks/score_release_station_xy.py "$d/hot3d" inputs/frozen/hot3d/package "$out/hot-score.json"
"$R1_PY" pipeline/agent3/test/checks/score_release_station_xy.py "$d/hoi4d" "$pkg" "$out/hoi-score.json"
read dx dy < <("$R1_PY" -c 'import sys,json; print(*json.load(open(sys.argv[1]))["selected"]["offset_world_xy_m"])' "$out/hoi-score.json")
bash pipeline/agent3/test/checks/replay_object_gaze.sh "$pkg" "$out/run" outputs/regression/five-intake-20261202/hoi4d/episode/evidence/multicontact_trace.npz carry configs/mobile/mobile_physics_gates.json xy-offset "$dx" "$dy"
~~~

### Measured head FK through lowering and release

The per-frame tables retain the source frame, command, measured joints, mounted camera pose and observation availability. The lower-IK recorder starts when the continuous lowering solve runs. Earlier frames and the terminal continuation have no new lowering solution. The recorded physics traces matched the frozen replays byte for byte.

| Source frame | Static endpoint to continuous lower IK | Lower IK to issued FK | Issued FK to measured FK |
| --- | --- | --- | --- |
| HOT3D F120 | 319.86 mm / 51.22° | 13.48 mm / 1.08° | 5.28 mm / 0.34° |
| HOI4D F177 | 90.25 mm / 5.24° | 11.62 mm / 3.28° | 4.60 mm / 0.31° |

[HOT3D frame table](hot3d/head_layers.csv) · [HOI4D frame table](hoi4d/head_layers.csv) · [Station command and measured arrival](hoi4d/xy-test/comparison.json)

From the repository root, with R1_PY pointing to the simulation environment's Python executable, reproduce the two tables individually.

~~~bash
d=outputs/experiments/agent3-station-20261203
for sample in hot3d hoi4d; do
  "$R1_PY" pipeline/agent6/test/checks/check_head_layers.py "$d/$sample"
done
~~~

### 固定底盘、保持双腕的释放视野预检

读取同一回放的实测底盘、实测关节、刚体中心、机头内参与 R1 URDF。每行固定底盘和手指，以两腕实测六维位姿为参考，在机械限位内求躯干和两臂构型。当前行沿用上一行的关节修正量作初值。可见列只判断纸盒或杯子中心是否投进传感器画幅。

|样本|原中心入画|候选中心入画|双腕最大位置误差|最大单关节改变量|
|---|---:|---:|---:|---:|
|[HOT3D](hot3d/release_view_ik.json)|6/6|6/6|0 mm|0°|
|[HOI4D](hoi4d/release_view_ik.json)|0/23|23/23|0.0042 mm 以内|42.26°|

HOI4D F177 的候选中心接近右下角 (478,268)，躯干第 4 轴相对该帧实测约 −24.91°，左臂第 5 轴约 −41.62°。F186 的左臂第 5 轴改变量最大。这个解依赖重放中的实测状态，仅说明运动学可达。实际遮挡、速度、全身碰撞和新构型下的卸力均待验证。下轮从搬运末段连续回接，先检查步长和净空，再用物理回放的目标分割像素和独立放稳时间验收。

~~~bash
d=outputs/experiments/agent3-station-20261203
for sample in hot3d hoi4d; do
  "$R1_PY" pipeline/agent3/test/checks/check_release_view_ik.py "$d/$sample/episode/episode.hdf5" "$d/$sample/release_view_ik.json"
done
~~~

投影交叉检查使用同帧记录的 SAPIEN 机头矩阵和 URDF 双腕求解器的原始 FK。两条正例逐帧相符；在临时 HOI4D 副本将相机沿世界 X 平移 100 mm 后，检查于首个释放帧 F177 拒绝该输入。

### 同批次交叉验收

- **Agent 6，光轴。** 固定光心，仅改变相机旋转时，HOI4D 实测释放窗要让纸盒中心抵达视锥边界，各行至少需旋转 20.21°–20.59°；直接对准中心则需 74.59°–75.00°。HOT3D 6 行的最小改变量都是 0°。R1 头相机固定在躯干上，这个角度描述相机几何条件。遮挡需在下次动态执行时用分割复核。[HOI4D](hoi4d/release_view_rotation_A.json) · [HOT3D](hot3d/release_view_rotation_A.json)
- **Agent 4，增强准入。** 对既有落点变体重跑评估，6/6 份回放和审计证据可读，0/6 通过候选质量门。本轮发布的运动学解只供执行测试。 [增强验收](../../../pipeline/agent4/test/failure/README.md)
- **Agent 5，完整回合。** HOI4D XY 实测变体 HDF5 读回 94 项通过，269 行。按源帧 F177 授权、F185 实际开爪，三路视频各 269 帧。数据完整与物体是否入镜分别计分。 [完整 HDF5](hoi4d/xy-test/candidate/episode/episode.hdf5) · [读回记录](hoi4d/xy-test/candidate/readback.json)

从仓根运行独立光轴检查，`sample` 取 `hot3d` 或 `hoi4d`，输出包含源帧、光学坐标约定和输入哈希。

~~~bash
d=outputs/experiments/agent3-station-20261203
"$R1_PY" pipeline/agent6/test/checks/estimate_release_view_rotation.py "$d/$sample" "$d/$sample/release_view_rotation_A.json"
~~~

### 历史结果：五条回放的双臂协调与提前量（parent-link head 位姿）

本节原始数字和链接按旧 HDF5 中保存的 head parent-link 位姿计算，不是光学相机位姿。保留这些文件作为历史证据；当前结论见下方“head 光学坐标勘误”。

|样本与历史视频|A 锁左臂|B 双臂可动|C 到窗才调|D 提前调（释放）|D 提前段|
|---|---:|---:|---:|---:|---:|
|[456 耳机盒（历史）](456/arm_coordination.mp4)|0/6|6/6|6/6|6/6|7/7|
|[Chairbottle（历史）](chairbottle/arm_coordination.mp4)|0/20|20/20|13/20|20/20|14/14|
|[ep4 小烧瓶（历史）](ep4/arm_coordination.mp4)|0/6|6/6|6/6|6/6|7/7|
|[HOT3D（历史）](hot3d/arm_coordination.mp4)|0/6|6/6|6/6|6/6|7/7|
|[HOI4D（历史）](hoi4d/arm_coordination.mp4)|0/23|23/23|23/23|23/23|7/7|

原 JSON 和视频仍在以上旧路径，没有被覆盖。

456、Chairbottle、ep4 的原始回合都记录了左臂实测关节；左臂有效动作分别为 0/300、0/637、0/355。保持左腕与用左手协同抓物需要不同验收：前者可从实测关节恢复，后者需可靠左手任务目标和左指受力。这三份旧 HDF5 未保存机器人头相机内参。HOT3D 已经入镜，10°只用于比较。所有候选只检验运动学和机械速度上限；碰撞、驱动跟随、物体遮挡和支撑卸力尚需重跑物理。

### 勘误：head 光学坐标修正后的双臂协调

旧 456、Chairbottle、ep4 HDF5 的 vision/T_world_head_sapien 与 FK zed_link parent pose 一致；HOT3D、HOI4D 已保存 optical_mount pose。离线测试现在识别两种 convention，并只对 parent-link 记录乘上 R1 相机 optical mount。mount 平移为零，光学相机前向 +X 映射到 zed_link +Z，与在线求解器使用的 zed_link optical +Z 同轴；mount 定义和挂载点见 pipeline/agent3/stage2/render_multicontact.py:183-185。修正脚本为 pipeline/agent3/test/checks/compare_release_arm_coordination.py；每份结果 JSON 记录识别出的 head_pose_convention。

|样本与修正后视频 / 结果|HDF 位姿 convention|A 锁左臂|B 双臂可动|C 到窗才调|D 提前调（释放）|D 提前段|
|---|---|---:|---:|---:|---:|---:|
|[456 视频](head-optical-corrected/456/arm_coordination.mp4) · [JSON](head-optical-corrected/456/arm_coordination.json) · [提前量 JSON](head-optical-corrected/456/arm_coordination_lead.json)|parent_link → optical|0/6|6/6|6/6|6/6|7/7|
|[Chairbottle 视频](head-optical-corrected/chairbottle/arm_coordination.mp4) · [JSON](head-optical-corrected/chairbottle/arm_coordination.json) · [提前量 JSON](head-optical-corrected/chairbottle/arm_coordination_lead.json)|parent_link → optical|0/20|20/20|20/20|20/20|14/14|
|[ep4 视频](head-optical-corrected/ep4/arm_coordination.mp4) · [JSON](head-optical-corrected/ep4/arm_coordination.json) · [提前量 JSON](head-optical-corrected/ep4/arm_coordination_lead.json)|parent_link → optical|0/6|6/6|5/6|6/6|7/7|
|[HOT3D 视频](head-optical-corrected/hot3d/arm_coordination.mp4) · [JSON](head-optical-corrected/hot3d/arm_coordination.json) · [提前量 JSON](head-optical-corrected/hot3d/arm_coordination_lead.json)|optical_mount|0/6|6/6|6/6|6/6|7/7|
|[HOI4D 视频](head-optical-corrected/hoi4d/arm_coordination.mp4) · [JSON](head-optical-corrected/hoi4d/arm_coordination.json) · [提前量 JSON](head-optical-corrected/hoi4d/arm_coordination_lead.json)|optical_mount|0/23|23/23|23/23|23/23|7/7|

修正前后，456 的实测初始视线角变化 −16.32° 至 −13.17°，Chairbottle 增加 40.56° 至 45.72°，ep4 增加 39.81° 至 40.06°；HOT3D、HOI4D 不变。Chairbottle 的 C 结果由 13/20 改为 20/20；ep4 的 C 结果由 6/6 改为 5/6。其余表中通过数不变。相机来源覆盖率和双指接触统计不受坐标修正影响：456、Chairbottle、ep4 的右爪双指接触子步非零分别覆盖 165、523、312 个控制行，左爪均为 0；有效原片外参分别为 0/300、37/637、0/355 行。

五份修正后视频均完整解码，帧数依次为 13、34、13、13、30。JSON 初始视线角与独立 FK 的 zed_link +Z 计算最大差异小于 0.00002°；D 的逐行关节变化均未超过 URDF 速度上限。

仓根复现命令：

~~~bash
b=outputs/experiments/agent3-station-20261203/head-optical-corrected
for s in 456 ep4 chairbottle hot3d hoi4d; do
 case $s in
 456|ep4) e=outputs/regression/five-intake-20261202/$s/episode/episode.hdf5;;
 chairbottle) e=outputs/experiments/chairbottle-episode-20261202/chairbottle/episode.hdf5;;
 *) e=outputs/experiments/agent3-station-20261203/$s/episode/episode.hdf5;;
 esac
 for lead in 0 1; do name=arm_coordination; if [ "$lead" = 1 ]; then name=arm_coordination_lead; fi
 OPENBLAS_NUM_THREADS=1 "$R1_PY" pipeline/agent3/test/checks/compare_release_arm_coordination.py "$e" "$b/$s/$name.json" --lead-seconds "$lead"
 done
 "$R1_PY" pipeline/agent3/test/checks/render_arm_coordination.py "$e" "$b/$s/arm_coordination_lead.json" "$b/$s/arm_coordination.mp4"
done
~~~

## Chairbottle 双腕物理复跑

同一 pair（729d7922…）、场景、限位和支撑门控。A 为公共入口，B 仅开启释放前的双腕与头部协调。B 将实测物体转换到含站位偏置的世界底盘坐标，再由上一帧实测构型求解。首次协调在 F142。此前 A/B 关节逐项相同、物体位置差为零。

|物理记录|木椅授权 → 实测开爪|重抓与白椅|机头可见瓶帧|
|---|---|---|---|
|历史成功 trace 48f35c0d|F166 → F173，独立静置 1 秒|F224 重抓，白椅 F599 → F604，独立静置 1 秒|0/637|
|当前 A|F170 → 未开|未完成|0/637|
|当前 B|F178 → 未开|未完成|0/637|
|复用历史接触预跑，关闭协调|F165 → F176，静置窗口位移范围 64.79 mm|未完成|0/592|
|复用同一历史接触预跑，开启协调|F175 → F183，静置窗口位移范围 58.78 mm|未完成|0/592|

公共 A/B 各自授权窗的实测光轴到瓶心角中位数为 74.26° / 62.39°，两窗起止不同。B 协调完全生效的 481 行中，在同一行比较原指令、最终指令和实测，偏角中位数为 71.4°、61.4°、61.4°；下发到实测的左、右腕位置误差中位数为 0.4、0.6 mm。渲染分割全程均无瓶像素。两腕跟随这次下发的命令已经可测，双手共同操作物体仍缺物理证据。

历史成功记录与当前 A 在 F0–16 的底盘、关节目标和物体状态一致，F17 首先出现到站判定差异、底盘目标相差 3°。F25 物体平移差超过 1 mm。复用历史接触预跑可以恢复前段站位，后续 F38 又出现 43/44 个物理子步的差异。尚未定位子步分叉的底层原因。下一轮固定预跑和接触前状态，核对 F37–38 首次满足试抬退出条件的子步、接触力、物体高度和下发关节，再重验两次承重开爪、撤腕、独立放稳。现保留实验开关默认关闭。

|结果|原片与四视图|头部|右腕|HDF5 与逐帧数据|
|---|---|---|---|---|
|A-current|[四视图](chairbottle/coord-physics/A-current/physics/source_and_sim.mp4)|[头部](chairbottle/coord-physics/A-current/physics/robot_head.mp4)|[右腕](chairbottle/coord-physics/A-current/physics/robot_wrist.mp4)|[episode](chairbottle/coord-physics/A-current/episode/episode.hdf5) · [状态](chairbottle/coord-physics/A-current/physics/contact_replay_frames.csv) · [回读](chairbottle/coord-physics/A-current/readback.json)|
|current-world|[四视图](chairbottle/coord-physics/current-world/physics/source_and_sim.mp4)|[头部](chairbottle/coord-physics/current-world/physics/robot_head.mp4)|[右腕](chairbottle/coord-physics/current-world/physics/robot_wrist.mp4)|[episode](chairbottle/coord-physics/current-world/episode/episode.hdf5) · [状态](chairbottle/coord-physics/current-world/physics/contact_replay_frames.csv) · [回读](chairbottle/coord-physics/current-world/readback.json)|
|archived-probe-off|[四视图](chairbottle/coord-physics/archived-probe-off/physics/source_and_sim.mp4)|[头部](chairbottle/coord-physics/archived-probe-off/physics/robot_head.mp4)|[右腕](chairbottle/coord-physics/archived-probe-off/physics/robot_wrist.mp4)|[episode](chairbottle/coord-physics/archived-probe-off/episode/episode.hdf5) · [状态](chairbottle/coord-physics/archived-probe-off/physics/contact_replay_frames.csv) · [回读](chairbottle/coord-physics/archived-probe-off/readback.json)|
|archived-world|[四视图](chairbottle/coord-physics/archived-world/physics/source_and_sim.mp4)|[头部](chairbottle/coord-physics/archived-world/physics/robot_head.mp4)|[右腕](chairbottle/coord-physics/archived-world/physics/robot_wrist.mp4)|[episode](chairbottle/coord-physics/archived-world/episode/episode.hdf5) · [状态](chairbottle/coord-physics/archived-world/physics/contact_replay_frames.csv) · [回读](chairbottle/coord-physics/archived-world/readback.json)|

四份 HDF5 各通过 103 项记录回读检查。结果表分别来自[公共 A/B](chairbottle/coord-physics/live_ab.json)、[历史预跑 A/B](chairbottle/coord-physics/verified_probe_ab.json)、[分叉定位](chairbottle/coord-physics/control_diagnostics.json)与[同帧双腕和头部 FK](chairbottle/coord-physics/current-world/drive.csv)。

从完整克隆的仓库根目录、已设置 R1_PY 和 PINK_PYTHON 的环境复跑，指定新的输出目录。

```bash
b=outputs/experiments/agent3-station-20261203/chairbottle/coord-physics
out=$(mktemp -d)
for item in A-current B-current; do
    bash "$b/run.sh" "$item" "$out/$item"
    bash "$b/export.sh" "$out/$item"
done
for mode in off on; do bash "$b/frozen.sh" "$out/archived-$mode" "$mode" archived; done
"$R1_PY" pipeline/agent3/test/checks/compare_coordination_replays.py "$out/A-current/physics" "$out/A-current/head_visibility.csv" "$out/B-current/physics" "$out/B-current/head_visibility.csv" "$out/ab.json"
```

## 固定物理环境后的整段对照

公共入口从同一 pair 重新生成接触预跑和整段物理结果。A 关闭双腕取景。B 加载 Pinocchio 2.7 的同 ABI 绑定并开启取景。两次预跑文件的 SHA-256 相同。仿真使用发布清单中的 SciPy 1.15.3、trimesh 5.1.0、SAPIEN 3.0.0b1，Pink 使用独立进程。先前的物理运行改用了 SciPy 1.10.1、trimesh 4.4.3 等版本。整体换回已发布环境足以恢复基线，单个库的因果作用还未分离。媒体和 HDF5 由同一独立读回环境生成。

|公共入口|木椅授权 / 实际开爪 / 撤离|木椅独立放稳|重抓 / 白椅|头部可见瓶帧|机器人碰支撑 / 自碰帧|
|---|---|---|---|---|---|
|A，原控制|166 / 173 / 178|1.000 s，位置跨度 0.036 mm|224 重抓；599 授权、604 开爪、605 撤离，独立支撑 1.000 s、跨度 4.364 mm|0/637|0 / 0|
|B，取景协调|167 / 187 / 187|1.068 s 检查窗中位移跨度 342.50 mm，支撑中断|未完成|0/592|380 / 12|

A 有 592 行原片和 45 行仿真续跑；白椅开爪在续跑中。A 的 11 个冻结字段（源帧、子步数、底盘目标和实测、手臂指令、实测关节和指垫、物体位姿、双指接触步数、支撑冲量、释放授权）在 637 行全部精确相等。A/B 在 B 启用前关节和物体完全相同，F142 开始物体平移差超过 1 mm。木椅开爪后 B 未稳定，首次机器人碰支撑在 F202。两份 HDF5 各通过 103 项回读。历史记录中的 F38 子步数由进入仿真步进前的指令变化和重定时公式决定；此前报告中建议查试抬退出条件已由本次对照更新。下一轮优先在接近工位时改变可行站位与机头视角，用 A 的实测落座和撤腕作为保护条件。验收须同时看到瓶子、保留两次放稳并通过碰撞检查。

[环境版本对照](chairbottle/coord-physics/lift-onset/robotwin_curobo.json) · [本轮物理版本](chairbottle/coord-physics/lift-onset/embodiedgen.json) · [逐字段一致性](chairbottle/coord-physics/lift-onset/frozen-vs-A.json) · [物理 A/B](chairbottle/coord-physics/lift-onset/physical_ab.json)

![A 整段全局视角，每六个执行行抽取一帧](chairbottle/coord-physics/lift-onset/chairbottle-success.gif)

![A 左 B 右，同源帧腕部与开爪记录](chairbottle/coord-physics/lift-onset/wood-wrist-ab.gif)

A · [原片＋四视图](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/physics/source_and_sim.mp4) · [独立头部](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/physics/robot_head.mp4) · [独立右腕](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/physics/robot_wrist.mp4) · [逐帧](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/physics/contact_replay_frames.csv) · [HDF5](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/episode/episode.hdf5) · [读回](chairbottle/coord-physics/lift-onset/current-A-historical-runtime/readback.json)

B · [原片＋四视图](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/physics/source_and_sim.mp4) · [独立头部](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/physics/robot_head.mp4) · [独立右腕](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/physics/robot_wrist.mp4) · [逐帧](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/physics/contact_replay_frames.csv) · [HDF5](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/episode/episode.hdf5) · [读回](chairbottle/coord-physics/lift-onset/current-B-historical-runtime/readback.json)

复现时在仓库根目录设置物理和 Pink 解释器。可选 B 需要 Pinocchio 2.7 可导入，实验用与物理进程 Python 3.10 匹配的 cmeel 绑定路径加入 PYTHONPATH，版本检查在加载绑定之后再次执行。由同一读回环境解码 A/B。

```bash
b=outputs/experiments/agent3-station-20261203/chairbottle/coord-physics
check=pipeline/agent3/test/checks
"$R1_PY" "$check/check_replay_runtime.py" pipeline/dependencies/requirements-r1-physics.txt
"$PINK_PYTHON" "$check/check_replay_runtime.py" pipeline/dependencies/requirements-pink-worker.txt
work=$(mktemp -d)
bash "$b/run.sh" A-current "$work/A"
"$R1_PY" "$check/check_frozen_motion.py" outputs/experiments/chairbottle-episode-20261202/chairbottle/evidence/multicontact_trace.npz "$work/A/physics/multicontact_trace.npz"
"$R1_PY" -c "import scipy, pinocchio; print(scipy.__version__, pinocchio.__version__)"
bash "$b/run.sh" B-current "$work/B"
for m in A B; do bash "$b/export.sh" "$work/$m"; done
"$R1_PY" "$check/compare_coordination_replays.py" "$work/A/physics" "$work/A/head_visibility.csv" "$work/B/physics" "$work/B/head_visibility.csv" "$work/ab.json"
"$R1_PY" "$check/render_release_comparison.py" "$work/A/physics" "$work/B/physics" "$work/wood.gif" --frames 155 195
```

F38 在历史和本轮 A 中都是 17 个基础子步加 26 个额外子步；旧环境在相同历史预跑下为 17 加 27。进入该行时下发的关节变化已经不同。见[三份 trace 的关节增量及子步](chairbottle/coord-physics/lift-onset/retiming.json)。

## 木椅与白椅的到站前取景预检

本轮从已复现两次放稳的 Chairbottle A 回放取实测底盘、关节、物体位姿和相机内参。两段释放分别计算，重抓和转场之间清除上一段 IK 的热启动修正。左右图来自同一 SAPIEN 场景、原有头部相机安装和同一执行行。左图使用 A 实测关节；右图固定该行的物体位姿并渲染候选关节。粉色轮廓画在瓶子可见分割像素的外侧，计数来自未标注的分割图。候选是运动学检查，物体放稳、避碰与动力学均须由后续完整回放验收。

**先查底盘。** 冻结包给出的 XY 参考半径为 0.000001 m，偏航参考容差为 0.0001°。在其中以 5 mm 步长搜索，网格上仅有原站位；保持原关节时，两次释放共 20 行均看不到瓶心。这个包支持原路线回归，无法据此评判重新规划其他桌椅站位的效果。[包中参数](../../../inputs/frozen/chairbottle/package/geometry.json#L227) · [搜索结果](chairbottle/prearrival-view/score.json)

|同一站位上的候选|木椅看见瓶面 / 13 行|白椅看见瓶面 / 7 行|木椅 / 白椅最大右腕位置差|
|---|---:|---:|---:|
|A 实测|0|0|参考|
|逐帧求入画|13|7|41.00 / 14.97 mm|
|将入画姿态投回双腕目标|2|7|0.011 / 0.003 mm 以内|
|提前 1 秒，同时按实际时间和关节速度限速，再投回双腕目标|1|5|0.019 / 0.010 mm 以内|

连续版木椅只有一行露出 4 个瓶面像素，13 行瓶心均在画面外；白椅 5 行露出瓶面，只有 1 行瓶心入画。两次释放的两腕位置差均小于 0.02 mm，各行未超过关节速度预算；这是候选 FK 对基准腕姿的误差。单帧求解虽然能把物体送入视野，但木椅和白椅的首行至少需要约 0.314 s 和 0.306 s 移动关节，各自只有 0.136 s。速度约束已单独核验；加速度、碰撞、物体动力学及候选路径进出仍待物理验证。白椅的行号属于仿真续跑。

[逐帧视野优先](chairbottle/prearrival-head/head_screen.csv) · [固定双腕](chairbottle/prearrival-head/wrist-preserving/head_screen.csv) · [提前接入的逐帧结果](chairbottle/prearrival-head/continuous/head_screen.csv)

![木椅释放，左实测右连续 IK](chairbottle/prearrival-head/continuous/head_rows_159_178.gif)

![白椅释放，左实测右连续 IK](chairbottle/prearrival-head/continuous/head_rows_592_605.gif)

**本轮决策。** 保留当前成功 A。新候选未达到两次释放均能看清物体的目标，未写入执行 pair，也未重跑这条候选的动力学。下一轮在冻结前的站位规划层读取同源相机朝向、场景桌椅碰撞和底盘足迹，分别为木椅和白椅生成可达停靠区域，连通前后转场；保留物体系抓姿。用本节同一套双腕、限速、可见像素及净空检查筛选，最后与 A 同初态做完整物理回放。

复现使用具备 SAPIEN、Pinocchio 2.7、SciPy、h5py、Pillow 的运动学检查解释器。输入使用已发布的 A 回合、配套冻结几何和样本包。CHECK_PY 指向安装了上述依赖的解释器。

```bash
b=outputs/experiments/agent3-station-20261203/chairbottle
run="$b/coord-physics/lift-onset/current-A-historical-runtime"
kit=pipeline/agent3/test/checks
f=inputs/frozen/chairbottle/package
out=$(mktemp -d)
"$CHECK_PY" "$kit/score_release_station_xy.py" "$run" "$f" "$out/score.json"
"$CHECK_PY" "$kit/render_release_ik_views.py" "$run/episode/episode.hdf5" "$f" "$out/visible"
"$CHECK_PY" "$kit/render_release_ik_views.py" "$run/episode/episode.hdf5" "$f" "$out/wrists" --preserve-wrists
"$CHECK_PY" "$kit/render_release_ik_views.py" "$run/episode/episode.hdf5" "$f" "$out/continuous" --preserve-wrists --lead-seconds 1
```

### Agent 3-6 双桌水杯测试例

R1 从前桌右手取杯，持杯转身并行驶到后桌，承重后开爪撤腕。这是 **Agent 3、4、5、6 的独立测试例**。输入由测试场景直接提供，包括桌面和杯体碰撞几何、杯初态、手部轨迹和底盘航点。测试跳过 Agent 1 的视频场景重建和 Agent 2 的手部估计。

| 要测哪个 Agent | 用哪组回放 | 看什么 |
|---|---|---|
| **Agent 3 · 执行** | [2.60 m 公共回放](cup-tables/REPORT.md#加宽公共回放与复现命令) | 双指夹持、实际离台、转身约 180°、行驶约 1.10 m、承重后开爪和撤腕后独立放稳 1 秒。[物理判定](cup-tables/public-turn-v2/public-joint-bridge/verdict.json) |
| **Agent 4 · 增强** | [近桌基线](cup-tables/acceptance/baseline/result.json)和[后桌落点偏移 40 mm 的变体](cup-tables/acceptance/variant/result.json) | 从通过的父回合派生目标，重新解算并执行物理。近桌变体已验收，2.60 m 版的增强待跑。[变体来源和参数](cup-tables/acceptance/variant_hand.json) |
| **Agent 5 · 交付** | [2.60 m HDF5](cup-tables/public-turn-v2/public-joint-bridge/issued_drive_episode.hdf5) | 491 个控制行、13,175 个子步的初态、驱动和实测记录可读，与原 trace 对得上。[读回结果](cup-tables/public-turn-v2/public-joint-bridge/issued_drive_readback.json) |
| **Agent 6 · 复现** | 2.60 m 的同指令独立物理重放 | 从相同初态逐子步执行，比较关节、杯姿和接触冲量。[重放比对](cup-tables/public-turn-v2/public-joint-bridge/issued_drive_replay_comparison.json) |

只想验交付可以直接读回随仓的 HDF5 和 trace。需要重跑时，近桌基线和变体用本节的命令，加宽公共回放和同指令重放用[加宽版复现命令](cup-tables/REPORT.md#加宽公共回放与复现命令)。任务动作完成、姿态质量门控与回放一致性分别见各自结果文件。

#### 近桌基线和 Agent 4 落点变体

本节使用两张已知支撑桌、一只 90 g 动态杯和人工右手关键点。杯体高 140 mm、直径 66 mm，杯把仅用于渲染，物理接触计算使用杯身凸碰撞体。前后放置中心相距 1.10 m。提供初始接近位姿、手的阶段和底盘航点；左臂驻停。输入共 156 行，执行按 10 Hz 下发，PhysX 按 250 Hz 积分，含片尾观察共 169 个控制周期。这个实验用于区分 Agent 3–6 的问题与视频前端的误差。

| 实测 | 基线 | 后桌目标沿局部 X 平移 40 mm |
|---|---:|---:|
| 杯体峰值抬升 | 206.90 mm | 207.31 mm |
| 底盘实际转角 | 179.990° | 179.990° |
| 持杯转身相对指垫最大平移 | 0.0174 mm | 0.0161 mm |
| 落点 XY 误差 | 5.28 mm | 5.24 mm |
| 撤手后连续由后桌独立支撑 | 3.2 s | 3.2 s |
| 末秒位移范围 | 0.00 mm | 0.00 mm |
| 机器人自碰 / 碰桌子步数 | 0 / 0 | 0 / 0 |

两次都在控制行 20 确认双指夹持，34 达到 50 mm 离台，46 开始转身，131 确认后桌承重并下发开爪，135 实测张开。变体用同一初态和控制器重新求解，实测落点横向改变 40.13 mm。分别从初态重新执行两份保存的驱动指令，逐行比较，关节指令、实测关节位置、杯姿矩阵和接触统计的最大绝对差均为 0。此结论适用于本次固定物理环境。

**单独记录的两项失败。** 两个回合的头相机杯体分割均为 0/169 行；右腕为 169/169 行，全局为 166/169 行。下一轮用实际外参定位取景误差，再对照保持视野的躯干解。另一个独立的二维包络预检将桌板向下投影，底盘在两端的间距约 −0.10 mm，未过 40 mm 预检；杯包络间距 165 mm。后续区分桌板和桌腿的高度再验净空。实测碰撞和规划余量各自保留。[预检](cup-tables/route/route.json)

[基线 GIF](cup-tables/acceptance/baseline/replay.gif) · [全局](cup-tables/acceptance/baseline/overview.mp4) · [头部](cup-tables/acceptance/baseline/head.mp4) · [右腕](cup-tables/acceptance/baseline/right_wrist.mp4) · [逐帧](cup-tables/acceptance/baseline/frames.csv) · [基线物理判定](cup-tables/acceptance/baseline/result.json) · [变体](cup-tables/acceptance/variant/result.json)

从仓库根目录运行。使用 R1 物理环境及匹配该 Python ABI 的 Pinocchio 模块，先按 [R1 依赖](../../../pipeline/dependencies/requirements-r1-physics.txt) 配置；首步会检查运行版本。下面的目录必须为本次新输出。
```bash
export R1_PY="$(command -v python)"
f=pipeline/agent3/test/cup_tables
out=outputs/experiments/front-rear-cup/rerun-01
bash "$f/run_turn_episode.sh" "$f" "$out"
bash "$f/export_and_verify.sh" "$f" "$out"
```

场景独立检查也做了正反例。杯放到任一桌面都能建立连续接触，末 50 个物理子步漂移为零；移除支撑和地面碰撞后仍保留视觉桌面，杯子在 0.22 秒内实际下落 241 mm，拟合加速度 −9.800 m/s²。[支撑实测](cup-tables/settle_metrics.json) · [全局与右腕同步 GIF](cup-tables/acceptance/baseline/overview_and_wrist.gif)

Agent 4 负例：在相同父回合上请求 1 m 的桌外偏移，被拒绝；提供与父回合不一致的手轨迹哈希，也被拒绝。两个负例均未产出新轨迹。

**公共执行器的独立对照。** 同一套桌面、手目标和航点重新打包，通过 156 行交接检查。公共全身规划在 F49 开始与输入转向相差超过 5°；F105 目标为 4.71 rad，计划和实测约为 1.65 rad，底盘主要沿 Y 平移。双指接触 140 行、确认搬运 92 行，F148 承重授权后双指读数仍约为 25.5 mm/指，最终实测打开 0 次。该对照保留为失败；上表来自遵循完整底盘参考的合成手轨迹执行入口。[公共 trace 判定](cup-tables/r1-run/physics/verdict.json)

**Agent 5 交付。** 基线、变体及它们各自的独立重放都生成 HDF5 并通过读回。每个文件含 169 个控制周期、23 个关节目标与实测值，以及头、右腕、全局三路各 169 帧图像。坐标采用 Z 向上、位置单位 m、时间单位 s；移动关节按 m、转动关节按 rad，速度单位各自除以 s，列序查 `state/joint_names`。底盘为世界系 x、y、yaw，夹爪开合由命名指关节读取。相机 `T_world_camera` 将 SAPIEN 相机坐标变换到世界；本格式中 `extrinsics_matrix` 是该矩阵的前三行，进行针孔回投时需先求逆并换成光学轴。图像采用 JPEG，动作采用关节位置驱动目标。本例没有源视频或原始相机帧。

[基线 HDF5](cup-tables/acceptance/baseline/episode.hdf5) · [变体 HDF5](cup-tables/acceptance/variant/episode.hdf5) · [基线读回](cup-tables/acceptance/baseline/readback.json) · [变体读回](cup-tables/acceptance/variant/readback.json)

同一公共 pair 又验证了已有的 progressive-motion 选项。仍在 F148 授权，实测开爪及独立放稳次数均为零；此选项未恢复所要求的转身和释放。[对照判定](cup-tables/r1-run/progressive-recovery/physics/verdict.json)

**Agent 6 指令重放验收。** 从固定初态以原控制节拍再次运行物理，逐行核对初态、动作、实测状态、杯姿、左右腕、三台相机和承重开爪事件。两组对应回合均通过；把变体重放混入基线进行负例检查时，被输入哈希和指令差异拒绝。该检查可以验证轨迹与记录是否可复现，头相机持续看不见杯仍单独判失败。[基线比对](cup-tables/acceptance/baseline/comparison.json) · [变体比对](cup-tables/acceptance/variant/comparison.json) · [错配负例](cup-tables/acceptance/wrong_parent.json)

补充：已有 carry-gaze 选项把公共执行器的实测转角从 2.83° 提到 15.79°，仍未达到要求的半圈，授权后也没有实测开爪。[公共取景对照](cup-tables/r1-run/object-gaze-recovery/summary.json)。下一步在同一任务上逐行比较输入底盘参考、规划站位和实测驱动，并将受控执行的承重及开爪事件作为回归目标。交付脚本另在干净代码目录中从四套物理日志重建 HDF5，四次读回、两次指令重放比对全部通过。
