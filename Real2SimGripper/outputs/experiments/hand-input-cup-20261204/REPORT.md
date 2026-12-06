# 双桌水杯 · 从手部 3D 输入到物理回放

这是 Agent 3–6 的合成场景验收。前后桌中心距 2.60 m，右手取杯、转身搬运到后桌，左臂执行驻停。原[加宽版](../agent3-station-20261203/cup-tables/REPORT.md)直接读取夹爪目标。本次从 431 行合成 3D 手部关键点启动，场景尺寸、杯子的 6DoF 参考轨迹和动作阶段由测试场景给定。

## 输入与交接

1. 测试输入记录米制世界坐标下的手腕、中指掌指关节、拇指掌指关节及拇食指尖。保留完整 [手部输入](fixture/hand_landmarks.npz)、[场景几何](fixture/geometry.json)和输入哈希。
2. Stage 0 用掌轴、指尖中点和指尖间距求夹爪目标与开口。测试夹具从物体位置和手方向生成工位及底盘参考，再求一个低位驻停到预抓的 60 行关节接近段。接近段在源行表标记为 -1。后续 431 行对应各手观测行。把拇指尖挪 6 mm 后，目标中点移动 3 mm，开口变化 6 mm。[映射检查](hand_mapping_check.json) · [执行包和输入哈希](package_receipt.json)
3. 本夹具的交接由手部捏合和释放的开口变化生成抓放事件，保留物体和支撑 ID。本轮的接触标签和物体轨迹来自合成场景，未调用视频观测或 AGILE。Stage 2 加载本次新 pair，按既有接触策略及 Pink 进抓取窗，确认实际离台后执行底盘路线。发布的 pair 哈希与回放加载哈希一致。[交接检查](physics/pair_handoff_check.json) · [逐行交接](physics/pair_handoff_frames.csv)
4. 本轮 Agent 4 复用原始几何作为零变更对照。同一双桌任务已有 [距离与高度变体](../mobile-station-matrix-20261204/REPORT.md)。本轮手部输入的变体、双手协同以及真实视频手部观测留待单独测试。

生成入口对误传已含夹爪位姿的文件返回错误，检查过不会留下半生成执行包。原本的夹爪目标基线重新生成后，pair 与已发布文件逐字节一致。

## 实测结果

| 检查项 | 本次读数 |
|---|---:|
| 回放控制行 / 250 Hz 物理子步 | 491 / 13,261 |
| 底盘净移动 / 实测转向 | 1.09959 m / 179.992° |
| 双指接触 / 确认持物搬运 | 388 / 293 行 |
| 杯子最大抬升 | 267.12 mm，相对初态 |
| 承重授权 / 实际开爪 / 撤腕清空 | F457 / F464 / F465 |
| 后桌独立承重 / 杯心位移范围 | 1.000 s / 0.005953 mm |
| 提前搬运、机器人碰支撑、自碰 | 均为 0 行 |
| 关节实测最小余量 | 0.0226°，F479 |
| 躯干三段实测峰值 | 16.22° / 20.49° / 15.75° |

实测完成抓放和同指令回放。躯干在规划中使用软代价（硬投影调用 0 次），前两段超出记录中的 12° / 16° 姿态 QA 参考。放置终点相对目标的 XY 误差为 21.94 mm。完整训练验收保留此差距。[物理判定](physics/verdict.json) · [移动与放稳指标](physics/motion_summary.json) · [逐帧 trace](physics/multicontact_trace.npz)

[全局与顶视 GIF](physics/overview_and_overhead.gif) · [四视图 MP4](physics/four_views.mp4) · [独立头部](physics/robot_head.mp4) · [独立右腕](physics/robot_wrist.mp4)

Agent 5 读回 74/74。HDF5 保留原始手部 NPZ、手部关键点和源行对应。Agent 6 从初态按实际下发驱动重放 13,261/13,261 个子步，关节、杯位姿及支撑冲量差均为 0，双指接触子步计数一致。[HDF5](a5a6/issued_drive_episode.hdf5) · [手部来源](a5a6/hand_input_provenance.json) · [读回](a5a6/readback.json) · [复跑比对](a5a6/agent6_comparison.json)

## 复现

从仓库根运行。按照[单卡手册](../../../docs/agent3/SINGLE_GPU.md)设置 R1_PY 和 PINK_PYTHON，生成关节接近前确认 R1 解释器能加载与其 Python 版本匹配的 Pinocchio。每次使用新的输出目录。

```bash
fixture=pipeline/agent3/test/cup_tables
out=outputs/experiments/hand-input-cup/rerun-01
"$R1_PY" "$fixture/make_cup_hand_fixture.py" "$fixture/geometry.json" "$out/fixture"
"$R1_PY" pipeline/agent3/test/checks/cup_r1_prepare.py "$out/fixture" "$out/package" \
  --hand-input "$out/fixture/hand_landmarks.npz"
"$R1_PY" "$fixture/check_hand_input.py" "$out/fixture/hand_landmarks.npz" \
  "$out/package" "$out/hand_mapping_check.json"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics" \
  --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
  --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik \
  --record-issued-drives --config configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics"
"$R1_PY" "$fixture/show_public_turn.py" "$out/package" "$out/physics"
```

同指令回放和 HDF5 从本轮新生成的执行包与实测 trace 读取。

```bash
trace="$out/physics/multicontact_trace.npz"
replay="$out/a5a6/replay"
episode="$out/a5a6/issued_drive_episode.hdf5"
"$R1_PY" pipeline/agent6/test/checks/check_issued_drive_trace.py "$trace"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$out/package" "$trace" "$replay"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build \
  "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode"
"$R1_PY" "$fixture/embed_hand_provenance.py" \
  --episode-hdf5 "$episode" --hand-input-npz "$out/fixture/hand_landmarks.npz" \
  --paired-targets-npz "$out/package/paired_targets.npz" \
  --generator "$fixture/make_cup_hand_fixture.py" \
  --source-label fixture/hand_landmarks.npz --sidecar "$out/a5a6/hand_input_provenance.json"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py check \
  "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode" "$out/a5a6/readback.json"
"$R1_PY" pipeline/agent6/test/checks/compare_issued_drive_replay.py "$episode" "$out/a5a6/agent6_comparison.json"
```
