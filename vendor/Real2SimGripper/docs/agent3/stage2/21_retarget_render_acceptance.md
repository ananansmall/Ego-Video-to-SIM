# R1 重定向视频交付与验收

日期 2026-11-17。适用样本为 456 耳机盒、HOT3D、EgoExplorer ep4、Chairbottle 和历史回归 7。下文的数值门槛是下一轮候选的验收建议，开跑前冻结到运行配置。历史结果沿用各自原判据。

## 目前有证据的结论

| 样本 | 已核实 | 下一步先解什么 |
|---|---|---|
| **456 耳机盒** | 同一批 300 个源帧。Stage 0 到当前红线位置 P95 **289.41 mm**，192 帧超过 50 mm。Stage 0 到回放输入 `source_pad` 已是 **289.41 mm**，回放输入到 `commanded_pad` 为 **27.53 mm**。只排除旧起夹窗 F64–90，黑红仍有 **278.51 mm** P95。归档 Stage 0 求解的 FK 对原目标位置 P95 **8.17 mm**，证明那套站位和求解下多数位置可达。 | 最大偏差在进入当前回放前已存在。先查原片配准、手到指垫的工具轴、哪一步改写 pair，再查朝向、碰撞及执行时的可达性。本次红线所用物理版本有 172 帧双指接触、F244 实测开爪，也有 26 帧机器人与支撑碰撞。继续用同一耳机盒做诊断。 |
| **HOT3D 花纹杯，clip-002088** | 150 帧有官方双手 MANO 数据的几何对照。R1 的结果是固定底盘/躯干右臂 IK，未跑物体动力学。黑红中心在该 A/B 里重合，变化在朝向和开口。 | 补同帧双腕目标、双臂 R1 回放和动态物体，先用官方标注验证左右手与坐标转换，再评估 ACE。 |
| **EgoExplorer ep4 小烧瓶** | 当前包只接了右手 slot 1，红黑视频里的黑线取 F531–840 中的 248 帧原观测。左腕没有输入证据；现有回放未回答原片的左手在哪些段可用。 | 用 ACE 补双手观测，区分可见、遮挡、出画与未检出。左手若稳定托物，按同帧接触证据交给双臂；单手有效阶段按有效掩码执行。 |
| **Chairbottle 从桌面到木椅再到白椅** | 上轮黑红视频只有 F216–591。已有 F0–591 连续物理失败样例，首程失夹，没有授权释放。源手与 R1 的跨重建配准仍未通过。画面里疑似方向反了，具体发生在哪个变换还待定位。 | 用全段同一标定与同一模拟时钟，先查相机/世界/底盘/夹爪方向，再查首程持物转向及家具扫掠。 |
| **7 号蓝盘放鸭子** | 冻结回归 F0–112，F38 双指、F42 带载抬升、F93–95 蓝盘承重、F96 开爪，独立承重 0.532 s，末 15 帧漂移 2.631 mm；**历史短窗通过**。再续跑 1 s 后漂移 **11.275 mm**，按原 3 mm 门槛失败。 | 保留两个已归档结果做物理回归。旧准备脚本的搬运目标含手写轨迹，作为源重定向评分前需要独立 Stage 0。 |

456 证据见 `examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/{stage0/stage0_trace.npz,report/metrics.json}` 和 `examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/{multicontact_trace.npz,contact_replay_audit.json}`。MANO 的 j0/j4/j8 和夹爪轴的定义在 `scripts/compat/large_range_track.py:1107`。两者按 `src_frames/source_frames` 精确匹配。F64–90 仅是历史起夹窗，用于定位偏差；本轮接触窗按原片证据重新冻结。现有 A/B 支持窗外相等检查，参考 `examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidate_packages.json`。

HOT3D 的检测参考为 `examples/r1_multicontact/runs/shared-time-20261117/bimanual/clip002088_hand_prior_comparison.npz`，运动学范围见 `examples/r1_multicontact/runs/humannet-alignment-20261117/render/ik_comparison/fk_comparison.json`。ep4 用 `examples/egoexplore/ep4/runs/source-small-flask-20261117/tracking/retarget_right_wrist_on_ras.py` 定位原右手入口。Chairbottle 看 `examples/chairbottle/chair-full-luna-20261116/full-source-registration.log` 和 `examples/r1_multicontact/runs/contact-policy-20261117/chairbottle/route-b-592/replay/source_and_sim.mp4`。

7 号的原片是 `examples/7.mp4`，代码在 `examples/pickplace7-mobile-grasp/{run_sample_lf.sh,prepare_pickplace7.py,extend_settle.py}`。历史四视图和右腕位于 `examples/pickplace7-mobile-grasp/regression-7.O6rrIV/refined_replay/{source_and_sim.mp4,robot_fpv.mp4,verdict.json}`，续跑判据在 `examples/pickplace7-mobile-grasp/settle-1s.boSXv8/refined_replay/verdict.json`。旧视频是历史原件，新提交的影片适用下节格式。

## 唯一的视频交付格式

每个完整运行交 **一个 `source_and_sim.mp4`**。左边是对应源帧的原片，右边固定为 2×2 仿真四视图，顺序为正面、侧面、机器人腕视角、俯视。各固定视角画同一条源帧映射下的轨迹，腕视角按逐帧相机外参投影可见部分。让人能同时看到真实 R1 模型、抓取物体、起止支撑和路线障碍。全段用一次连续回放，保留接近、抓起、搬运、放开及下一次接触。允许放慢，保留源时间与仿真时间。

- **黑线**取冻结的原始 Stage 0 指垫中心。**红线**在 Stage 0／1 取运动学回放的 R1 指垫 FK，在 Stage 2 取物理实测指垫。两种红线均在画面和报告标注。优化参考和最终下发 FK 另列逐帧数据。三者使用同一个 `T_world_pad` 工具定义和同一米制世界。重合时可用黑外缘配红内线。
- 双手用标签 `L`、`R` 和线型区分，保持同一黑红语义。遮挡或无效时断线，补帧用独立标记，统计时保留掩码。画面持续显示两只机器人手，只有具备有效观测的手才绘制相应黑线。
- 配准不达标时，整段同坐标黑红叠图记为 **BLOCKED**。若已有连续回放，按同一四视图版式提交诊断，明确标出缺失的轨迹。验收通过要求两条轨迹齐全。XYZ 折线、坐标示意图和拼接片段均不能作为提交视频。
- 每个运行目录另交 `manifest.json`、`trajectory_errors.csv` 和 `verdict.json`（沿用现有报告生成器，可同时保留 `metrics.json`）。manifest 写源视频与场景哈希、代码提交、左右手来源、相机与工具轴、时间映射、接触窗证据、运行命令。CSV 逐源帧、逐手记录观测/补帧/缺失、对象 ID、接触阶段、Stage 0、接触窗合并目标、后处理目标、IK FK、物理实测和底盘，附实际双指/支撑载荷、开爪和碰撞状态。verdict 分别给输出格式、观测配准、轨迹、物理的 PASS/FAIL/BLOCKED 与首个失败帧。

## 验收门槛

| 检查 | 通过条件 |
|---|---|
| **相机与手观测** | 源帧严格匹配且全段覆盖。分别用未参与配准的场景/物体观测验证尺度、手性、重力方向、回投和米制误差。每手分工位报有效帧数、连续缺测、翻手/换手；关键接触窗没有可信手物证据就记 BLOCKED。 |
| **接触窗边界** | 从原片确认交互后冻结窗口和短过渡，保存物体 ID、手侧、源帧与证据。AGILE/夹爪接触优化输出在窗口及过渡之外逐帧等于 Stage 0，含夹持位姿和开口。物体系锁定和避障引起的执行偏移在后处理一级单独标明。窗内允许较大修正，逐窗验夹持面、进爪净空、接触与放置。 |
| **黑红一致性** | 同坐标、同源帧，分别报位置及 SO(3) 角度的中位、P95、最大、有效数和最大偏差所在帧。初始窗外门槛 **P95 ≤30 mm / 12°，max ≤60 mm / 25°**，包括搬运。确因避碰或可达性必须越线时保留全量误差，标记偏离区间、证据及恢复点，轨迹栏照实判定。 |
| **平滑** | 同场景、同控制器、同时间表的 A/B。以实际物理时间计算指垫线/角速度、加速度，底盘线/偏航角加速度，关节及躯干速度/加速度；对最明显的抖动预先指定一个主指标（必要时加 jerk P95）。建议主指标 P95 至少下降 **20%**，其余主要指标不得恶化超过 **5%**，并核对各自峰值、限位与接触窗边界。小量基线先用实测噪声下限定义绝对容差。降速另列对照。 |
| **物理** | 双指实际接触后抬离支撑，搬运持续持物，物体系平移滑移峰值 **≤10 mm**，各级限位及场景禁碰通过。目标支撑连续 **≥3 个仿真采样帧**有经校验的承重后才开爪，记录采样周期和对应物理步；候选放下后续跑至少 **1 s**，独立承重，默认末 15 帧横移 **≤5 mm**、末态相对目标姿态偏差 **≤5°**。任务特定门槛预先登记。7 冻结回归继续使用原 3 mm 漂移门槛及其原短窗，另报长尾。每次重抓都分别检查。 |
| **鲁棒性** | 456、HOT3D、ep4、Chairbottle 用同一共享入口与报告格式。再对一条事先未调过、带跨工位和连续接触的长片做留出验证。样本配置提供观测、标定、资产、源时间和手侧证据，按统一代码解析接触窗与抓姿。结果按原片单列 PASS/FAIL/BLOCKED。 |

门槛均为工程验收值，根据数据置信度预先记录适用范围。源观测有置信度缺口的段落保留覆盖率与阻塞原因。像素误差和 3D 跟踪误差分别报告；物理跟随额外计算实测对命令，以区分任务目标改写与控制滞后。

## 可直接复制给执行 agent

> 在 dgx56 的 `/cto_studio/linzhengan/3d_ws/Real2SimGripper` 工作。先读 `docs/agent3/stage2/21_retarget_render_acceptance.md`。使用现有 RAS、EgoFound3R、AGILE 和 R1 主入口，在同一套代码修 456、HOT3D、ep4、Chairbottle。先冻结原片、Stage 0、旧 pair、碰撞场景、控制参数和时钟。全段每次只交一部左原片右四视图的黑红轨迹 MP4，附 manifest、逐帧 CSV、verdict。每个样本汇报首个故障源帧、对应模块和证据。7 用冻结回归对照，保留续跑失败结果。
>
> **1. 456 先分清抓姿、可达性和轨迹改写。** 以已有耳机盒实例、独立盒姿和桌椅几何为准核对回投。逐源帧比较原始 MANO、Stage 0 指垫、初始 pair、接触合并后 pair、后处理目标、IK FK 和实际指垫。定位第一次超差在哪一级及对应代码行。对原 Stage 0 用同一个底盘/限位做全位姿 IK，分别报位置/朝向、净空和首次失败。原片接触与抬升证据支持的短窗才重算进爪和开口，放置承重窗同理。先做冻结的原重定向与只接触窗的 A/B，再做同时间表的平滑开关对照。搬运保持物体系抓姿，按原目标约束腕路径，降低抖动后逐帧核对实际夹稳、抬升、放稳。
>
> **2. HOT3D 作为双手检测和重定向的带标注对照。** 用 clip-002088 官方左/右 MANO、相机与杯姿校验左右身份、腕轴/双指轴、覆盖率、位置/朝向误差。在相同帧上用 ACE 与官方标注比较，把误差最大的遮挡和手侧交换挑出来。再将真实的双手目标接 R1；用杯子与支撑碰撞做物理抓放或按证据报告无法完成的阶段。固定底盘的单右臂 IK 结果单列为基线。
>
> **3. ep4 按 HOT3D 验证过的方法补左右手。** 对 file-003.mp4 从原帧跑 ACE，按图像与 RAS 时间登记左右手可见、遮挡和置信度，与现有右手在同帧核对。查清原片左手是否实际托瓶或参与接触，再给双臂设置主操作／辅助优先级。报告左右手观测覆盖与输入 `left_goal_frames`，分别给出检测、注册、进入 pair、渲染四步的有效行数。对有证据的手按同坐标跑并渲染左右轨迹。
>
> **4. Chairbottle 从第一帧连续跑到最后一帧。** 覆盖 F0–591 的桌面→木椅→白椅和原片里能确认的重抓。用独立桌椅/瓶身锚，按同帧核实 c2w/w2c、右手坐标的旋转行列式、相机横向、世界重力、底盘 yaw 与夹爪的进爪轴符号，检查首处翻转来源。原已有全段失败版可当诊断，上一轮后半段可当物理参考。完成配准再使用同一世界叠黑红，逐帧核对整段路径、首程持物绕障和每次承重后的开爪，用同一模拟进程连续回放。
>
> **5. 交付与回归。** 用 7 号历史资源确认原路径仍可复现，按同一入口在一条留出长片验证。每个样本给 1 部规范 MP4、三份审计文件、代码改动和可复现命令。按上表独立判定，写明哪里已看到手、哪里有轨迹、哪里实际夹起/搬运/落座。对 456 优先交逐级差异证据，再给候选结果。轨迹来源、符号或配准未证实的样本保留明确的 BLOCKED 记录。把结果放在项目各样本的 `runs/` 下。

## dgx56 起步命令

下列命令使用已存在的入口。运行用新的输出目录，并从当前运行的 manifest 记录实际配置和时钟。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
bin=/home/linzhengan/miniconda3/envs/sam3/bin
run7=examples/pickplace7-mobile-grasp/regression-7.O6rrIV/refined_replay
input456=examples/456483158-mobile-grasp/runs/stage0-consolidation-v1/stage0/stage0_trace.npz
red456=examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/multicontact_trace.npz
sha256sum "$input456" "$red456" "$run7/verdict.json"
"$bin/ffprobe" -v error -select_streams v:0 -show_entries stream=nb_frames,avg_frame_rate "$run7/source_and_sim.mp4"
git status --short
# 读取原回归证据，输出到新的运行目录；该命令不重跑物理。
report=examples/pickplace7-mobile-grasp/runs/retarget-acceptance/archived7_audit.json
mkdir -p "$(dirname "$report")"
"$py" scripts/analysis/audit_pickplace_trace.py "$run7" --out "$report" --require-pass
```

ACE 已有本机代码和两个检查点。检查源视频投影模型；有真实针孔标定时用 K-given，鱼眼先用原模型去畸变并记录像素映射。以下命令为针孔标定入口，`ACE_PY` 和 `PINHOLE_JSON` 指向实际推理环境和源片标定文件。

```bash
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
src=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4
ace=/cto_studio/linzhengan/mano_ws/ACE-Ego-Hand
out="$repo/examples/egoexplore/ep4/runs/ace-bimanual"
cd "$ace"
"${ACE_PY:?set ACE Python}" infer_video.py --video "$src" --camera "${PINHOLE_JSON:?set source pinhole calibration}" \
  --opt options/ace_ego_hand_k.yml --ckpt checkpoints/ace_ego_hand_k.pt --out "$out"
```

通用四视图复用 `scripts/stage0_render.py` 与 `scripts/compat/render_source_and_sim.py`，沿用 `examples/egoexplore/video_to_r1/merge_agile_contact_windows.py` 的源帧和物体 ID 规则。物理回放用 `examples/r1_multicontact/replay_multicontact.py`，轨迹报告用 `scripts/compat/unified_trajectory_report.py`。参考 `docs/agent3/stage0/20_stage0_tracking_and_acceptance.md` 的实际复现命令。

