# Agent 6 · 相机标定、时序与 Sim2Real

核对相机安装和时序，再独立重发控制指令。 [运行命令](#从已交付-hdf5-重发同一组控制指令) · [阶段职责与交接](../plan/deepplan/agent6_sim2real.md)

## 调用效果与验收

### 通过示例 · 独立仿真指令重放

双桌杯从 HDF5 独立重发 13,257 个子步，关节、物体与接触回读一致。GIF 显示对应的原仿真。 [原证据](../../outputs/experiments/cup-waypoint-motion-20261204/a5a6/hdf5-direct-replay.json)

![Agent 6 通过示例 · 独立仿真指令重放](../../outputs/showcase/agents/agent6/success.gif)

### 失败或拒收示例 · 释放时机头看不到纸盒

HOI4D 在实际释放区间 0/23 行看到纸盒像素。 [原证据](../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/episode-audit/carry-gaze-matched.json)

![Agent 6 失败或拒收示例 · 释放时机头看不到纸盒](../../outputs/showcase/agents/agent6/failure.gif)

[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

## 到哪里看验收结果

[成功](../../pipeline/agent6/test/success/README.md) · [失败与拒收](../../pipeline/agent6/test/failure/README.md)。分别记录相机挂载、物体入镜与接触可辨性。

从 Agent 5 接收有实际状态、时钟、单位、关节顺序及有效掩码的 episode，从设备侧接收独立标定和已录日志。先核对同一姿态下头相机的光轴和左右指垫的 FK。当前可复现的是模型侧计算。[实现](../../pipeline/agent6/test/checks/r1_camera_yaw.py) · [仿真侧第一视角实测](../../outputs/experiments/mobile-iteration-20261203/REPORT.md#为什么相同任务的两种第一人称画面差别很大)

## 从仓根核对名义安装

~~~bash
python3 pipeline/agent6/test/checks/r1_camera_yaw.py
~~~

脚本仅读仓内 R1 URDF，系统 Python 即可。给 torso_joint4 加 10° 时，预计光学 yaw 改变 10°、pitch 变化约 0°。这是名义安装的方向检查。原片视线是否对齐、瓶子是否入画和实机外参分别需要同帧观测。

## 交给执行 Agent

> 先复现 URDF 结果，列出硬件端还缺的型号、头部与右腕内外参、静态 TF、控制及采集时钟、单位和开口标定。有已录空载 R1 日志后，冻结一段标定和另一段留出数据；用相同动作比较 FK、光轴、命令到实测的延迟、夹爪宽度和底盘位姿。按首个偏离时刻报告方向、单位和幅度，把有测量支持的范围交给 Agent 4。缺设备日志时交付缺项清单和采集要求；实机评分等现场验证之后再填。实机执行另由现场负责人授权。

[标定步骤、现场依赖和分级验收](../plan/deepplan/agent6_sim2real.md)

有移动 episode 时，可逐行从 HDF5 的 `state/q_actual`、关节名和 `state/base_world_se2` 独立计算 URDF 两条相机安装链，再与 `vision/T_world_{head,wrist}_sapien` 比较。它检查仿真记录的坐标约定，数值容差 0.01 mm / 0.001°。旧视频使用不同安装时会给出失败帧。真实安装残差仍需设备标定。

~~~bash
"${R1_PY:-python3}" pipeline/agent6/test/checks/check_episode_mounts.py "$ep/episode.hdf5"
~~~

从同一物理运行取 episode 和分割 CSV，两者共享执行行、物体及相机。先核对相机安装，再检查画面是否覆盖任务物体。CSV 有 trace 哈希时与 HDF5 对照，老记录则核对逐帧像素投影和深度。按接触、搬运、释放和片尾续跑分别报告，缺少原片外参单独登记。

~~~bash
"${R1_PY:-python3}" pipeline/agent6/test/checks/check_episode_mounts.py "$episode"
"${R1_PY:-python3}" pipeline/agent6/test/checks/check_task_view.py "$episode" "$visibility_csv" "$run/coverage.json"
~~~

## 从已交付 HDF5 重发同一组控制指令

下面的命令复核仓库根目录下的早期双桌杯对照。当前机头与撤腕回合的实际文件、判定和整段复现入口见[最终双桌杯报告](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md)。执行器读取 `r1-public-issued-drive-v1` HDF5 的初态和驱动，校验命令摘要、时钟、关节顺序以及 pair 和场景指纹，再用 SAPIEN 按 250 Hz 执行。读取原始 `multicontact_trace.npz` 的用法也保留。 [执行器](../../pipeline/agent6/test/checks/replay_issued_drive.py) · [双桌杯原回放](../../outputs/experiments/cup-waypoint-motion-20261204/REPORT.md)

~~~bash
ep=outputs/experiments/cup-waypoint-motion-20261204
run=$(mktemp -d)
p="${R1_PY:-python3}"
"$p" pipeline/agent6/test/checks/replay_issued_drive.py \
  "$ep/package" "$ep/a5a6/issued_drive_episode.hdf5" "$run/replay"
"$p" pipeline/agent5/test/robotwin/issued_drive_episode.py build \
  "$ep/package" "$ep/physics/multicontact_trace.npz" \
  "$run/replay/issued_drive_replay.npz" "$run/episode.hdf5"
"$p" pipeline/agent6/test/checks/compare_issued_drive_replay.py \
  "$run/episode.hdf5" "$run/comparison.json"
~~~

第一条命令只需冻结包与指令 HDF5。后两条将新复跑与原始证据重新组装并逐子步比对。用 `replay_receipt.json` 查实际读入的文件及其摘要，用 `comparison.json` 查关节、物体位姿和支持接触的差异。换用新抓放数据时，先确认 Agent 3 该次物理抓放成功、Agent 5 按该次 trace 导出。复现仿真实验和实机验收分别登记。

Agent 5 通过 `attach` 交付的合并 HDF5 可直接作为上面回放命令的第二个输入。执行器会核对根观测组与子步组的身份，然后恢复初态、执行保存的动作。[HOT3D 直接复跑证据](../../outputs/experiments/observed-hand-object-20261204/neighbor-ik-ab/physics-b/unified-episode-check.json)
