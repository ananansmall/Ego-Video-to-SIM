# Agent 4–6 评测口径与当前证据

本轮从已有轨迹和实验资产开始。Agent 4 使用桌面 7 的冻结输入，Agent 5 使用上游药瓶任务，Agent 6 使用 R1 模型及后续现场日志。三项可独立启动，均可跳过 Agent 1–3。完整移动五样本的结论仍由[原验收流程](../agent_acceptance.md)负责。

| 工作 | 已经实际执行 | 本轮能判断什么 | 下一项缺口 |
|---|---|---|---|
| A4 仿真增强 | 7 号三个摩擦种子共六次物理回放，另两次同轨迹光照渲染；456 从实测开爪位姿跑三种支撑布局 | 摩擦影响释放，灯光改变同帧成像；移开椅子后末秒承重从 250/250 变为 0/250，同移盒子后恢复 | 完整换房间重新规划、留出条件的闭环成功率；[光照与布局报告](../../../outputs/experiments/agent4-20261203/REPORT.md) |
| A5 外部评测 | 固定版上游调度器分别生成 clean 和 randomized 药瓶任务排程，单卡各一个 job | 调度器接受任务、配置、具身动作布局和示例适配器。计分回合数为 0，成功率记 N/A | 补任务资产与求解依赖，先跑官方专家，再为待测策略配置真实 checkpoint |
| A6 Sim2Real 准备 | 使用本仓 R1 URDF 离线计算零位与躯干 +10° 的相机光轴 | 验证模型内轴向和角度单位；模型水平朝向变化 +10°，俯仰变化 0° | 发布输入中未找到独立 R1 实机遥测。实机标定、控制延迟、夹爪响应和真实抓放均待测 |

## A4 · 实测值和评分门槛分开保存

F42、F96 是某回合的**观测帧号**。评价比较的是夹持→离台→搬运→承重→开爪的顺序，以及接触、滑移、位移、时长等物理量。按动作进度对齐，不要求别的视频在这些帧发生事件。冻结的 `training_data_pass` 与离线审计结论分别保存。改阈值产生新的审计报告，原命令、轨迹和历史标签保持可追溯。[回放原判定](../../../examples/tabletop/7/replay_frozen.py) · [逐帧评分实现](../../../test/tabletop/audit_pickplace_trace.py)

| 指标 | 如何量 | 本次对照口径 |
|---|---|---|
| 离台与高度 | 搬运区间内，双指有实测接触、其余接触冲量均不高于 1e−6 N·s；取这些行中物体最低点相对取物支撑顶面的最大高度 | 本轮报告高度，另示范 20 mm 离线门槛。台面世界 Z 从 7 号冻结几何读取；其他工位必须使用对应支撑面。高度门槛默认关闭 |
| 搬运滑移 | 相对初始搬运帧，实测物体在指垫坐标系内的位置最大偏移；同时保留转角 | `--carry-slip-mm 10`，单位 mm；双指持续性、碰地和碰家具分别核验 |
| 承重后开爪 | 授权前 3 帧逐帧检查竖直冲量、双指接触与家具碰撞；对照授权和实际双指开口，不以首次碰盘代替承重 | 报告首次承重授权、首次实测开爪、是否过早开爪。该项保持物理事件语义 |
| 独立支撑时长 | 从开爪以后按物理子步统计，到片尾连续只由指定支撑承载的时间；另报首次独立支撑后的丢失和指爪再接触 | 正式对照采用 `--support-s 1`。另以 0.5 s 复核历史短窗。片尾仅见 0.532 s 时，严格门槛未通过，后续行为未知 |
| 漂移 | 开爪后的最后 15 帧，各帧物体位置距最终位置的最大三维距离；同时输出开爪至片尾的最大位移 | `--drift-mm 3` 用于末 15 帧。没有实测开爪时，开爪后漂移记 null。旧 verdict 仍可能有整段末 15 帧漂移，两种量不要混用 |

**本批次的现象。** 3 个默认组使用相同冻结输入，实测 trace SHA 相同，只算一条独立基准。三个扰动种子的倍率是实验采样值，没有实物摩擦标定。下表用 mm、秒和源帧，严格口径通过数为 0/6；这六条只覆盖一段视频，不能推算跨任务成功率。[逐回合证据与阈值](../../../outputs/experiments/deepplan-eval-20261202/tabletop-audit.json)

| 回合 | 抬升峰值 mm | 搬运滑移 mm | 实测开爪 | 最终连续独立支撑 s | 开爪后末 15 帧漂移 mm |
|---|---:|---:|---|---:|---:|
| 默认，三个种子相同 | 115.55 | 0.07 | F96 | 0.532 | 3.801 |
| seed 7，倍率 0.81477 | 116.75 | 0.04 | 无 | 0 | 无数据 |
| seed 17，倍率 0.85440 | 115.21 | 0.86 | F96 | 0.564 | 7.826 |
| seed 27，倍率 0.87970 | 115.41 | 0.05 | F96 | 0.564 | 6.027 |

**可以立刻改门槛重算。** 仓内附上面各回合的物理 trace 和逐帧表。在仓根执行，使用现有 R1 Python 或带 NumPy/SciPy 的解释器，不需要 GPU。先固定评价条件，调高阈值得到的对照单独命名。对于倾斜、台阶或运动支撑，本测试的水平面 Z 定义需换成局部接触面距离。

~~~bash
set -eu
p="${R1_PY:-python3}"
batch=outputs/experiments/tabletop7-friction.nnzytu46/tabletop-7/7
surface=$("$p" -c 'import json; print(json.load(open("inputs/tabletop/7/frozen/package/geometry.json"))["supports"]["table"]["center"][2])')
out=$(mktemp -d)
"$p" test/tabletop/test_release_score.py
"$p" test/tabletop/audit_pickplace_trace.py "$batch/baseline" "$batch/perturbed" \
    --pickup-surface-z-m "$surface" --min-lift-mm 20 --carry-slip-mm 10 \
    --support-s 1 --drift-mm 3 --out "$out/audit.json"
echo "$out/audit.json"
~~~

历史短窗展示版漂移 2.631 mm；便携版默认复跑为 3.801 mm，本轮三次默认回放复现后者。两份冻结记录都保留。[历史展示版](../../../examples/tabletop/7/verdict.json) · [便携复跑版](../validation/tabletop7-fresh-verdict.json)

## A5 · RoboTwin 到哪一步才有成绩

本轮运行的是 RoboTwin `ea8b211` 的 `scripts/eval_policy.sh multitask` 和其 Python scheduler，分别传入 `demo_clean` 与 `demo_randomized`，使用上游固定 XPolicyLab `fa431ec` 的 `demo_policy`。dry-run 会校验任务及动作配置并排程；日志里的 test_num 是计划回合数，完成数为 0。下载的源码包未带药瓶任务运行资产，demo 策略未加载学习权重。[调度证据](../../../outputs/experiments/deepplan-eval-20261202/robotwin-schedules.txt) · [运行与安装命令](agent5_robotwin_eval.md) · [上游评测入口](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/scripts/eval_policy_multitask.py) · [上游示例策略](https://github.com/XPolicyLab/XPolicyLab/tree/fa431ecd893ee706883e64fe5fe1464ec8cd928d/policy/demo_policy)

**官方药瓶成功条件**是瓶与垫中心在 X、Y 各轴的绝对差均小于 30 mm，瓶的 Z 与 `0.741 m + table_z_bias` 之差小于 5 mm，且双侧夹爪都张开。这是任务专属条件。按官方定义报成功数/有效策略回合数，同时列专家筛除、初始化错误和超时。在另一列报告项目实测承重、开爪后持续支撑与搬运滑移。项目额外加严的门槛不能改变官方成绩。clean/randomized 只有实际 episode ID 对得上才逐对比较。[固定版 check_success](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/envs/move_pillbottle_pad.py#L97) · [专家预筛与评测循环](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/scripts/eval_policy_xpolicylab.py)

## A6 · 先建立模型和真实观测的对应

从仓根运行 `python3 pipeline/agent6/test/checks/r1_camera_yaw.py`。只用标准库，读取 URDF，输出模型哈希、相机位置、光轴和关节增量。名义零位下 zed_link 高 1.5766 m，光轴俯仰 −20.0022°；仅 torso_joint4 增加 10° 时，光轴水平朝向增加 10°。这说明当前**模型内**的躯干偏航方向传到了头相机。实机是否安装在同一位置、同一角度、同一时钟，需要实机独立观测核对。[检查源码](../../../pipeline/agent6/test/checks/r1_camera_yaw.py) · [实测模型输出](../../../outputs/experiments/deepplan-eval-20261202/r1-camera-model.json)

下一次应取得一段有时间戳的 R1 空载运动记录和独立标定，至少包括命令/实际关节、夹爪行程、底盘里程计、头部图像与内外参。用一段估时延、另一段验 P95 平移/转角误差、像素回投误差、丢帧率与控制时差；测量噪声和工位净空给出门槛依据。未取得实机日志时，这些项填“未测”。实机动作在离线结果和现场条件通过后再安排。[详细实机交接](agent6_sim2real.md) · [厂商驱动与传感接口](https://userguide-galaxea.github.io/Product_User_Guide/Guide/R1/Software_Guide/)

## 可借用的开源代码与取舍

| 项目和具体入口 | 本项目采用什么 | 怎么验证可用 |
|---|---|---|
| [ManiSkill 的 PickCube.evaluate](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/tasks/tabletop/pick_cube.py) 与[随机源说明](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/rng.html) | 分别暴露物体是否到位、是否被夹持、机器人是否静止；按回合保存实际采样。该任务的 success 使用到位与机器人静止，R1 放置还要验实际支撑 | 7 号一个接触材料只改一个因素，逐项对比；保留同一基准反复运行的离散程度 |
| [RoboTwin 固定版任务](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/envs/move_pillbottle_pad.py) 与 [XPolicyLab 示范适配器](https://github.com/XPolicyLab/XPolicyLab/tree/fa431ecd893ee706883e64fe5fe1464ec8cd928d/policy/demo_policy) | 用原任务判定与真实策略接口做外部评测。默认双臂具身与 R1 跨工位另列 | 调度、适配器、官方专家、实际策略回合依次登记；最后两项各需要自己的新证据 |
| [SIMPLER 的系统辨识工具](https://github.com/simpler-env/SimplerEnv/tree/eddb5690749a1e34267807c0f7b5eede323918d7/tools/sysid) 与[策略比较工具](https://github.com/simpler-env/SimplerEnv/blob/eddb5690749a1e34267807c0f7b5eede323918d7/tools/calc_metrics.py) | 参考仿真和真实动作配对、先辨识再用留出动作验证的方法。原项目具身为 Google Robot / WidowX；R1 需要自己的标定和数据 | 先验 R1 坐标与时钟，再量同一命令的真实响应。比较多种策略排序时才使用相关性指标 |
| [Kalibr 开源标定工具](https://github.com/ethz-asl/kalibr/tree/1f60227442d25e36365ef5f72cd80b9666d73467) | 支持相机与 IMU 时空标定。相机至 R1 躯干/底盘安装外参、关节零位和指垫工具偏置需测本机 | 换姿态拍标定靶，用留出图像看回投残差；夹爪载荷和台面承重另取独立传感证据 |

**执行顺序。** A4 优先取够 1 秒的释放后物体与指垫回读并定位残余漂移；A5 先补资产、专家，对齐观测动作再评策略；A6 先取得已录遥测和标定。三项分别发布数据可用性、功能检查及任务成绩。
