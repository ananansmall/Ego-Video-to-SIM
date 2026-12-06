# Agent 3-6 双桌水杯测试例 · 加宽公共回放

2.60 m 双桌上的 Agent 3 执行、Agent 5 交付和 Agent 6 同指令复现记录在本页。Agent 4 的已验收增强使用近桌版本。[四个 Agent 的测试总入口](../REPORT.md#agent-3-6-双桌水杯测试例)

本页历史测试从已给定的夹爪目标开始。从合成 3D 手部关键点生成目标的完整试验见[新版双桌回放](../../hand-input-cup-20261204/REPORT.md)。

## 加宽公共回放与复现命令

以原双桌任务为对照，把两张桌子的中心距从 1.30 m 增至 2.60 m，保留杯模型、杯身碰撞代理和局部夹取目标。底盘先在前桌站位完成夹取，确认离台后原地转身，再沿 Y 轴走到后桌站位。两臂从镜像驻停姿态起步，前 12 行保持起手目标。抓取和放置时沿用上一帧解、关节限位和步长护栏。

旧版本 F49 的偏差起于源搬运重规划。它沿用起抓时的底盘朝向，并用杯体 XY 推导底盘位移。带底盘航点的公共重放改用 `--follow-base-route`，以同一时间进度分别重采样底盘 SE(2) 和杯体轨迹。末段延续重采样后的目标工位，避免在释放留白时切回默认朝向。首次加宽轨迹在重采样后超过 3° 每控制行的转向上限。把转身段从 116 个源行加长到 140 个源行，保留几何路线。旧版 F148 的承重授权进入卸力预备阶段，F155 才累积到 49 个稳定子步，原片随后结束。种子回合现在可在有已确认夹持、离台、目标支撑和释放意图时进入有界续跑。

首次完整物理对照使用 `package-retimed`，pair SHA-256 为 `e91eabd9dee191a2b807d6cf1ab2a96baff85a8bb3a2de49245da5ca97102938`。底盘实测转 **179.995°**、净移 **1.100 m**，峰值抬升 **259 mm**，无提前搬运、自碰或碰桌。开场前 0.5 s 的底盘位移为 **0 mm**，右臂最大变化 **0.00085°**，空闲左臂全程最大关节变化 **0.192°**。原公共版前五行右臂曾变动 **5.07°**。右臂在低位仍有较大肘弯，躯干软姿态验收仍超原记录限值。

F423 承重授权，F425 实测打开并清除指垫接触。此时杯轴倾斜 **4.79°**。首个连续独立支撑窗口内，杯心移动 **16.85 mm**，超过原 **5 mm** 放稳阈值。F462 观察到右指垫再次擦碰杯身，此回合保持放稳失败。后续回归保持场景、pair 和门控一致，核对落座姿态、卸力和撤离间隙。

[全局与右腕 GIF](public-turn-v2/public-run/overview_and_wrist.gif) · [实测移动与关节](public-turn-v2/public-run/motion_summary.json) · [逐帧判定](public-turn-v2/public-run/verdict.json) · [撤离接触](public-turn-v2/public-run/post_release_object_contacts.json)

从仓库根目录执行，设置 `R1_PY`、`PINK_PYTHON` 指向项目环境，生成输入时为 R1 解释器提供匹配的 Pinocchio。固定原夹爪和物体几何，输出选用新的批次目录。
```bash
fixture=pipeline/agent3/test/cup_tables
out=outputs/experiments/front-rear-cup-wide/rerun-01
"$R1_PY" "$fixture/widen_fixture.py" "$fixture" "$out/fixture"
"$R1_PY" pipeline/agent3/test/checks/cup_r1_prepare.py "$out/fixture" "$out/package"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --record-issued-drives --config configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics"
"$R1_PY" "$fixture/show_public_turn.py" "$out/package" "$out/physics"
```

#### 最终回放 · 降下双肘的起手姿态

首个加宽版本虽然能移动，开场的两肘都比肩高约 233 mm。把腕部直接做笛卡尔插值改到低位会进入另一 IK 分支，导致接近跳变和失抓。最终版先固定双臂低位驻停，再在关节空间平滑接到可达的预抓构型，用 FK 生成接近段腕目标。接触之后的手、杯、底盘参考和支撑与首个加宽版本逐元素一致，源帧编号仅随接近段增加 16 行。使用更平的承重落座和缓慢开爪，以实测杯体与桌面净空继续撤腕。

| 物理读数 | 最终值 |
|---|---:|
| 桌心距 / 底盘净移动 / 实际路径长 | 2.60 m / 1.100 m / 1.108 m |
| 实际转角 / 杯最高离初态 | 179.997° / 265.70 mm |
| 初始两肘相对肩高 | 约 −344 mm |
| 首次双指接触时右肘几何弯曲 / 肩到腕距离 | 28.27° / 613.31 mm |
| 空闲左臂最大关节变化 / 开场半秒底盘漂移 | 0.045° / 0 mm |
| 承重授权 / 实测打开 / 撤腕后 1 s 验收起点 | F453 / F461 / F462 |
| 独立后桌承重 / 杯心范围 | 250 个物理子步 / 0.0050 mm |
| 提前搬运、自碰、碰桌、撤离后重新接触 | 均为 0 |

肘部几何弯曲为肩到肘与肘到腕方向的夹角，用实测关节做 URDF FK，直臂为 0°。首个加宽版抓取姿态为 49.77°、肩到腕 574.31 mm。最终版达到本次物理任务指标。躯干实测峰值 15.76°、20.51°、14.76°，前两个超过原 QA 参考；最小实测机械余量为 −0.0075°，所以仍保留完整质量门控的失败记录。双手同时操作待单独回归。

旧近桌和失败版均保留。最后一组 package-joint-bridge 由上面的命令及目前的 widen_fixture.py 直接生成。独立放稳检查沿用 5 mm。另将前一个释放版本的实测落姿及速度放回同材质空桌，首秒静置范围只有 0.179 mm；在完整回放中，F444 和 F445 尚有单指冲量，独立支撑窗口从真正撤离后开始。

[最终 GIF](public-turn-v2/public-joint-bridge/overview_and_overhead.gif) · [四视图](public-turn-v2/public-joint-bridge/four_views.mp4) · [头部](public-turn-v2/public-joint-bridge/robot_head.mp4) · [右腕](public-turn-v2/public-joint-bridge/robot_wrist.mp4) · [实测关节与底盘](public-turn-v2/public-joint-bridge/motion_summary.json) · [FK 姿态对照](public-turn-v2/public-joint-bridge/posture_fk.json) · [物理判定](public-turn-v2/public-joint-bridge/verdict.json)

**Agent 5、6。** 本回合 491 个控制行共 13,175 个 250 Hz 子步。HDF5 保存初态、实际下发的位置与速度目标、驱动属性、关节与杯体实测状态和接触冲量，读回 74/74。独立 PhysX 场景逐子步回放同一驱动，23 个关节及杯姿偏差均为 0，支撑冲量差为 0，10,468 个双指接触子步一致。视频使用相同的控制行顺序，从仿真实测状态渲染，单独保存。

[HDF5](public-turn-v2/public-joint-bridge/issued_drive_episode.hdf5) · [读回](public-turn-v2/public-joint-bridge/issued_drive_readback.json) · [驱动记录检查](public-turn-v2/public-joint-bridge/issued_drive_capture_check.json) · [独立逐步物理比对](public-turn-v2/public-joint-bridge/issued_drive_replay_comparison.json)

沿用上方复现命令生成 physics 目录，然后从仓库根运行以下命令。
```bash
trace="$out/physics/multicontact_trace.npz"
replay="$out/same-drive-replay"
episode="$out/issued_drive_episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/check_issued_drive_trace.py "$trace"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$out/package" "$trace" "$replay"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build \
  "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py check \
  "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode" "$out/readback.json"
"$R1_PY" pipeline/agent6/test/checks/compare_issued_drive_replay.py "$episode" "$out/comparison.json"
```
