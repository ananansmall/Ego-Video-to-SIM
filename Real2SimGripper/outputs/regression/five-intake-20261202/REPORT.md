# 五样本输入验收与 Chairbottle 工位读回

本批使用 `configs/mobile/mobile_suite.json` 的五条冻结输入。用同一条 `bash pipeline/run_mobile_suite.sh check` 检查公开仓和恢复授权文件后的输入。后者仅把 ep4 的原片位置指向匹配哈希的文件。两次的场景、pair、Stage 0 和几何哈希均沿用清单。

| 样本 | 公开仓输入 | 恢复授权原片后 | 检查的几何文件数 |
|---|---|---|---:|
| 456 | 通过 | 通过 | 5 |
| Chairbottle | 通过 | 通过 | 8 |
| EgoExplore ep4 | 缺原片 | 通过 | 2 |
| HOT3D 002078 | 通过 | 通过 | 1 |
| HOI4D | 通过 | 通过 | 1 |

公共输入校验失败时返回 2。故意再移去 Chairbottle 视频路径的对照同时报告两条缺片，位于队列后面的 HOT3D、HOI4D 仍完成校验。恢复 ep4 时按[安装说明](../../../docs/INSTALL.md)将经授权的文件放入清单位置，再运行同一命令即可。输入校验的结论仅覆盖文件身份与哈希。

### Agent 5 历史回合复核

使用 `python pipeline/agent5/test/robotwin/check_mobile_episode.py outputs/experiments/chairbottle-episode-20261202/chairbottle/episode.hdf5` 独立解码读回。96 项通过；与[原读回 JSON](../../experiments/chairbottle-episode-20261202/chairbottle/readback.json)逐字节一致。637 行含原片 592 帧和片尾延长 45 行，四路媒体各解码 637 帧。以下均为**执行行号**。

| 工位 | 释放授权 | 实测开爪起点 | 撤腕 | 下一次重抓 |
|---|---:|---:|---:|---|
| 木椅 | 166 | 173 | 178 | 224 |
| 白椅 | 599 | 604 | 605 | 回合结束 |

新增反例验证相邻工位的开爪、先于开爪的撤腕、重抓之后的撤腕不能补记到本次放置。该检查验证 HDF5 和历史 trace 的一致性。恢复初态后重新下发指令的物理复跑留在[交付计划](../../../docs/plan/delivery.md)。

### Agent 3 冻结输入运动学预检

通过输入校验后执行 `bash pipeline/run_mobile_suite.sh preflight 1`。全身 IK 串行渲染 1,621 帧；黑线为冻结指垫目标，红线为 IK 正运动学。每个样本目录含逐帧 CSV、头部和右腕仿真视频。ep4 的含原片合成仅留在获授权的运行端。

| 样本与产物 | 帧数 | 指垫位置 P95 (mm) | 姿态 P95 (°) | 姿态最大 (°) |
|---|---:|---:|---:|---:|
| [456](456/preflight/) | 300 | 1.98 | 15.86 | 178.98 |
| [chairbottle](chairbottle/preflight/) | 592 | 17.88 | 36.27 | 48.65 |
| [ep4](ep4/preflight/) | 310 | 16.50 | 37.10 | 69.42 |
| [hot3d](hot3d/preflight/) | 150 | 4.92 | 22.95 | 26.78 |
| [hoi4d](hoi4d/preflight/) | 269 | 4.64 | 6.70 | 6.95 |

运动学入口全部跑完。456 的毫米级位置误差与接近 180° 的姿态误差同时存在，需定位夹爪轴；Chairbottle 在 592 行中有 178 行的机身代理几何净空为负，任务朝向误差 P95 达 148.40°；先复核世界朝向和底盘站位，再决定是否推进接近轨迹。此量来自运动学代理几何，实际物理接触另测。ep4 优先核对朝向。HOT3D 与 HOI4D 的指垫接触几何仍须在 Stage 1 检验。物理任务成功另按实际加载 pair、物体离台、承重与释放证据判定。

### Agent 5 五个冻结物理回合

本批用同一读取逻辑验证五个旧物理回合。四份新增 HDF5 以释放授权、实际开爪和撤离的执行行配对；Chairbottle 继续使用其原 HDF5。关节顺序由与历史执行代码身份匹配的 R1 加载器恢复，各条均核对 23 轴实测宽度及 10 轴下发索引。[关节顺序来源](joint_names_provenance.json)

| 样本 | HDF5 执行行 | 授权 → 实际开爪 → 撤腕（执行行） | 同源相机注册有效行 |
|---|---:|---|---:|
| [456](456/episode/episode.hdf5) | 300 | 233 → 238 → 238 | 0 |
| [Chairbottle](../../experiments/chairbottle-episode-20261202/chairbottle/episode.hdf5) | 637 | 166 → 173 → 178；599 → 604 → 605（白椅释放位于片尾续跑） | 37 |
| [ep4](ep4/episode/episode.hdf5) | 355 | 322 → 327 → 327，位于片尾续跑 | 0 |
| [HOT3D](hot3d/episode/episode.hdf5) | 150 | 120 → 125 → 126 | 0 |
| [HOI4D](hoi4d/episode/episode.hdf5) | 269 | 146 → 149 → 149 | 0 |

四个新增文件各通过 90 项读回检查。旧 Chairbottle 文件在加入源相机声明校验后通过 98 项。对 HOT3D 仅读回时刻人为延后一帧，导出与独立检查均报错，既有 HDF5 哈希不变。[时序负例](hot3d/episode/negative-pts-one-row.json)

四个新增文件内嵌物理回放的头部和腕部视频，缺测的源相机均标明。ep4 的合成编码为 14.99 FPS，执行视频参考为 15 FPS；355 帧逐帧核对，最大时间差 15.744 ms，每帧仍能唯一对应自己的执行行。HDF5 读回通过仅说明文件、trace、动作与媒体相符。历史 456 有 3 帧机器人碰支撑，HOT3D 有 5 帧；本轮没有用新 pair 执行新的物理轨迹。

**复核命令。** 从仓库根运行。四个新增样本较大的原片合成保存在原归档中；HDF5 和同目录的独立头部、右腕可直接读取。完整媒体复核时，将环境变量 `FIVE_ARCHIVE` 指向已恢复的 `five.0UCtrCjE` 批次目录。还原同次执行的合成后，读回器会核对其哈希、帧数与显示时间。

~~~bash
set -eu
BATCH=outputs/regression/five-intake-20261202
for sample in 456 ep4 hot3d hoi4d; do
    out="$BATCH/$sample/episode"
    cp "$FIVE_ARCHIVE/$sample/execution/physics/source_and_sim.mp4" "$out/source_and_sim.mp4"
    python pipeline/agent5/test/robotwin/check_mobile_episode.py "$out/episode.hdf5"
done
python pipeline/agent5/test/robotwin/check_mobile_episode.py outputs/experiments/chairbottle-episode-20261202/chairbottle/episode.hdf5
~~~

### 456 首次姿态分歧

F127→128 冻结指垫目标转过 **103.666°**，实测运动学 FK 转过 **17.47°**，该帧两者位置相差 6.177 mm。到 F132，位置相差 0.544 mm，姿态相差 178.985°。第一个大跳已在交给 IK 的目标中出现。F127–132 的盒姿均标为补帧，独立盒姿锚点在 F120 和 F135；pair 和冻结轨迹中的盒姿来自同一来源。下一轮先用原片与原生观测确定工具轴，再考虑调整 IK。[六帧逐轴记录](456/preflight/axis-window.csv)

### Agent 1 冻结场景的碰撞来源

按 [Stage 2 建场代码](../../../pipeline/agent3/stage2/replay_multicontact.py#L283-L321) 逐项核对资产和清单哈希。五个操作物体各有网格，通过凸碰撞体参与执行。456 的桌椅和 Chairbottle 的桌、木椅、白椅来自静态碰撞网格。ep4 的工作台、HOT3D 的凳子和桌、HOI4D 的桌子是静态盒。特别地，ep4 的 `small_flask_support_collider.obj` 用于**烧瓶自身**的碰撞。各条的 `scene-assets.json` 记录具体文件、哈希或盒参数。下一步单独验重力、尺度、瓶底实测落座与移走支撑对照。

### Agent 1 · 相同碰撞体的有支撑和无支撑对照

在 5 个样本的 11 个起始或实际开爪姿态分别上移 20 mm，进行 22 次独立 SAPIEN 物理试验。保持原物体姿态、质量、材料和工位位置，用相同初态各运行一次有支撑、一次无支撑。无支撑时 11/11 均在 0.1 秒内下降约 51 mm，拟合重力与 −9.81 m/s² 相符。有支撑时检查最终 1 秒，要求连续 250 子步达到登记的承重比例，三维平移范围不超过 5 mm。转角单列供检查。[命令与物理范围](../../../docs/agent1/agent1_README.md) · [默认地面回归](default-ground-check.json)

| 样本 | 支撑及执行行 | 承重子步 | 末秒三维范围 mm | 相对起始姿态转角 ° | 保留支撑 |
|---|---|---:|---:|---:|---|
| [456](456/support-drop.json) | table @ 0 | 250/250 | 0.000 | 0.55 | 通过 |
| [456](456/support-drop.json) | chair @ 238 | 250/250 | 0.000 | 0.15 | 通过 |
| [chairbottle](chairbottle/support-drop.json) | desk_table @ 0 | 250/250 | 0.000 | 0.29 | 通过 |
| [chairbottle](chairbottle/support-drop.json) | wooden_chair @ 173 | 248/250 | 1.265 | 2.73 | 未过 |
| [chairbottle](chairbottle/support-drop.json) | white_plastic_chair @ 604 | 250/250 | 5.998 | 3.26 | 未过 |
| [ep4](ep4/support-drop.json) | source_black_bench @ 0 | 250/250 | 0.002 | 0.50 | 通过 |
| [ep4](ep4/support-drop.json) | source_black_bench @ 327 | 250/250 | 0.900 | 3.30 | 通过 |
| [hot3d](hot3d/support-drop.json) | stool @ 0 | 250/250 | 0.000 | 2.00 | 通过 |
| [hot3d](hot3d/support-drop.json) | table @ 125 | 250/250 | 0.000 | 0.13 | 通过 |
| [hoi4d](hoi4d/support-drop.json) | table @ 0 | 250/250 | 0.000 | 0.00 | 通过 |
| [hoi4d](hoi4d/support-drop.json) | table @ 149 | 250/250 | 0.000 | 0.39 | 通过 |

4/5 个样本的全部工位通过该项测试。Chairbottle 木椅上有 2 个子步未达到承重比例；白椅持续承重，末秒位移范围约 6 mm。此偏差在物体单独落座时已出现；手臂、底盘和 IK 均未参与。优先对照原姿态静置和 20 mm 落体，评估落姿、支撑表面和接触对该扰动的敏感性。尺度及同帧回投另验。

### Agent 2 · 用 456 冻结关键点重算抓姿轴

F127→128，拇指尖与食指尖间距只有 7.09→7.82 mm，两指连线却转过 78.02°，腕点到两指中点的方向转过 19.87°。用包内关键点重算 SVD 抓姿，F124–132 的旋转与原重定向相符；F127、F128 均处于保护段，未施加 Stage 0 平滑。103.67° 的目标跳变可从交给重定向的手关键点复现。包内处理后的手观测与原片真实手姿仍需独立比较；本轮保留原 pair。[逐帧关键点与轴](456/preflight/hand-keypoint-axes.json)

### 原姿态静置与 20 mm 扰动

`--drop-mm 0` 只取消竖直方向的抬高，保留姿态、碰撞体、材料、零初速、250 Hz 和验收门槛。五条样本的 11 个起始／开爪工位均通过原姿态静置与移开支撑对照。各样本目录的 `support-zero-offset.json` 和 `support-drop.json` 可按同一执行行对比。

Chairbottle 木椅从原开爪姿态静置时末秒有 250/250 个承重子步，三维平移范围在记录精度内为零；抬高 20 mm 再松开时为 248/250 步、1.265 mm。白椅两次均有 250/250 步承重，平移范围从 **1.956 mm** 增至 **5.998 mm**，后者超过冻结的 5 mm 上限。两把椅子都能在原落姿承重。工程上先测释放间隙、放下速度和支撑网格局部接触，再决定是否改站位或几何。该对照测的是落座对竖直扰动的敏感性；没有重规划搬运，也没有训练策略。

### Agent 2 → 3 · 456 闭爪段的朝向对照

在同一份 300 帧冻结输入上，沿用底盘参考、上一帧关节初值、全身 IK、位置和开口。A 重放原指垫目标；B 在夹爪开口饱和的 F125–130 用掌面相对转动推算指垫朝向；C 将两个手观测锚点的指垫朝向变换到各自相机坐标系，在 SO(3) 上插值，再逐帧转回世界。C 只改 F121–134 的旋转。20 个外部指定的手锚点、F120/F135 完整目标、窗口外轨迹及冻结物理 pair 均保持一致。三个视频的黑线为该版目标，红线为运动学 FK；全身 IK 头部使用面向任务的预览，缺少注册相机监督。

| 同一动作进度 | A 冻结 | B 闭爪随掌面 | C 锚点间插值 |
|---|---:|---:|---:|
| F127→128 目标旋转（°） | 103.67 | 152.95 | 2.11 |
| F128 目标到 FK 角误差（°） | 109.19 | 147.90 | 1.73 |
| F132 目标到 FK 角误差（°） | 178.98 | 103.41 | 2.92 |
| F135 同一锚点的 FK 角误差（°） | 82.90 | 19.30 | 5.45 |
| F120–135 最大位置误差（mm） | 7.34 | 6.41 | 0.85 |
| F120–135 最大单步关节变化（°） | 10.00 | 10.00 | 4.21 |
| F120–135 最大躯干分段俯仰（°） | 18.54 | 19.18 | 23.02 |
| 300 帧角误差 P95（°） | 15.86 | 13.54 | 12.78 |

原片能复核手和盒子的相对运动，单目遮挡限制了绕进爪轴旋转的判定。B 的局部跳变更大；C 保持了两端真实输入并明显改善跟随，但优化器选择了俯仰更大的身体姿态。历史执行 pair 在这个窗口内的朝向每步转 4°，与这里的三个目标要分开读。C 留在诊断目录。接入物理前，需独立复核两侧指垫是否仍在同一只盒子的相向夹持面、对象相对抓姿误差及全身余量；沿用原门控实测离台、搬运和释放。

[原片 F120–135 慢放与手部局部](456/orientation-ab/source-hand.mp4) · [A 冻结四视图](456/preflight/stage0_0_replay.mp4) · [B 掌面四视图、头部、右腕及逐帧表](456/orientation-ab/palm/) · [C 插值四视图、头部、右腕及逐帧表](456/orientation-ab/anchor_interp/) · [每步目标旋转和输入哈希](456/orientation-ab/comparison.json)

在仓库根目录激活 R1 环境后复现。下列源帧是本片稀疏手观测的映射，其他片段须提供各自的手观测帧。

~~~bash
set -eu
source pipeline/portable_env.sh
p="${R1_PY:-python3}"
d=$(mktemp -d)
s=inputs/frozen/456
"$p" pipeline/agent2/test/checks/compare_pinch_orientation.py \
  "$s/package/paired_targets.npz" "$s/stage0_trace.npz" "$d/traces" --hand-frames $(seq 0 15 285)
for v in frozen palm anchor_interp; do
  trace="$d/traces/$v.npz"
  if [ "$v" = frozen ]; then trace="$s/stage0_trace.npz"; fi
  "$p" pipeline/agent3/stage0/stage0_render.py --ik-preflight --whole-body --speed .5 \
    --trace "$trace" --package "$s/package" --video "$s/456483158.mp4" --out "$d/$v"
done
~~~

### Agent 6 · 五条仿真回合的标定字段

五条 HDF5 均有对应行的头部、右腕世界位姿和 23 个具名关节的仿真回读，可供离线分析。旧导出缺少两台机器人相机各自的内参、相对挂载连杆的固定变换和实机采集时戳。Chairbottle 的 source_K_px 属于原片相机。仿真回放、原片配准和实机标定各自登记。[逐文件核对](agent6-hdf-fields.json) · [交接计划](../../../docs/plan/deepplan/agent6_sim2real.md)

**456 手锚点来源更正。** 原对照读了较早的 `agile_ras/aligned`。它和正式源共用预测帧号和盒子模型，却用了不同的手和物体位姿文件。此前逐帧拟合得到的 208 / 277 mm 仅描述这个错版对照。以历史包的 `geometry.json` 指向的 `agile_ras_pair_final/aligned` 及登记尺度复算，20 个锚点、每帧 21 个关节，对冻结手点的最大误差为 **0.00015 mm**。这验证了导出到冻结包的坐标计算；单目估计的真实深度仍需独立观测检验。[正式源哈希与复算](456/anchor-source/verified-export.json) · [早版负例](456/orientation-ab/anchor-provenance.json) · [旋转对照不变项](456/orientation-ab/variant-validation.json)

### 456 · 从生产版 AGILE 到 Stage 0 的独立盒姿

用历史包记录的 `agile_camera_scale` 和冻结包中的相机外参直接变换，过程中没有逐帧拟合。源网格按历史尺度烘焙后与 R1 碰撞文件的对应顶点相差不到 0.000001 mm。源盒姿和执行盒姿有不同的含义。接触修正会写入新的 `T_world_object`，同时保留原手点。旧 Stage 0 在 F120、F135 使用了这个执行盒姿，两帧都标记了 `object_observed`。单有锚点帧号无法证明其数值仍来自原片。[历史修正代码](../../../examples/456483158-mobile-grasp/scene_agile/refine_contact_windows.py) · [逐锚点复算](456/anchor-source/verified-export.json)

| 原片锚点 | 执行盒中心偏离源盒中心 | 执行盒姿态偏差 | 源拇指 / 食指尖到源盒三角面的距离 | 原始夹爪闭合中心线穿过源盒凸包 |
|---|---:|---:|---:|---|
| F120 | 240.30 mm | 70.16° | 9.16 / 12.07 mm | 否 |
| F135 | 271.42 mm | 169.10° | 39.94 / 53.41 mm | 否 |

[同帧回投 MP4](456/anchor-source/box-reprojection.mp4) 从左至右显示导出包中的同帧 RGB、AGILE 估计盒、历史执行目标盒。红线为盒子凸包投影，青圈为相同的拇指尖和食指尖，播放包含全部 20 个观测锚点。轮廓重合程度可在图上复核；深度和指垫力需分别验收。旋转平滑候选与原始目标在这两个锚点完全相同，因此两端均保留了闭合轴错位。这里检查的是闭合中心线；实际指垫有宽度，真实抓持仍以接触和载荷回读验收。

新诊断输入仅提供生产源的 20 帧物体估计。公共 Stage 0 在 300 行中记录 20 行观测、280 行无物体观测、0 行填充；夹爪、开口和底盘参考逐值保留。旧 Stage 0 的对象名为 `case`，执行包为 `headset_case`；配置在同片和网格核对后显式映射。该稀疏轨迹用于核验，并未提升为全段物理输入。[输入配置](456/anchor-source/stage0-input.json) · [已验来源的盒姿](456/anchor-source/observed-box-anchors.npz)

在仓库根目录用现有 R1 环境复现。只读取已发布的轨迹时运行第一条 Python 调用即可。重新从归档提取时，将 SCENE_AGILE 指向已恢复的 456 scene_agile 目录，再运行第二条。

~~~bash
set -eu
source pipeline/portable_env.sh
p="${R1_PY:-python3}"
b=outputs/regression/five-intake-20261202/456/anchor-source
run=$(mktemp -d)
"$p" pipeline/agent3/stage0/stage0_trace.py --config "$b/stage0-input.json" --out "$run/stage0"
"$p" pipeline/agent2/test/checks/audit_agile_anchor_source.py \
    "${SCENE_AGILE:?}/agile_ras_pair_final/aligned" "$SCENE_AGILE/regression-456.3DnRGB/refined" \
    inputs/frozen/456/package --frame-stride 3 --verify-source "$b/production-export.json" \
    --object-track-out "$run/observed-box.npz" --overlay "$run/projection.mp4" > "$run/audit.json"
~~~

**最早能定位的改写。** 比较历史接触修正前后的 286 帧，保存的手点和相机旋转、平移逐值相同。盒子在 **F0** 就为落在桌面被调整了 **8.76 mm、31.86°**；夹爪执行目标相对原手重定向从 **F43** 开始偏离。在 [refine_contact_windows.py](../../../examples/456483158-mobile-grasp/scene_agile/refine_contact_windows.py#L199) 可看到先用桌面支撑姿态设置起始盒姿，持物阶段再用夹爪姿态推算执行盒姿。历史物理回读在 F120–135 每一行均有双侧接触标记，两个法向力字段在这段都为零；该 trace 没有逐接触点坐标。这个历史回放说明执行目标与执行场景可产生接触；新的源盒轨迹仍需自己的抓持证据。[前后数组差分](456/anchor-source/paired-refinement-diff.json) · [历史物理逐帧表](456/anchor-source/historical_physics_frames.csv)

### Agent 3 · 五条夹爪目标与物理回读分层检查

冻结 Agent 1 与 Agent 2 输入。对同一历史回合的加载 pair 验 SHA、对齐所有物理行与源帧、区分片尾续跑。五包均完成几何交接和逐行对照。此轮重算位置与旋转差，沿用已记录的动力学。下表仅统计原片时间段内有双侧接触标记的行；每列取各自 P95，数值不能相加。接触标记指至少一个物理子步两指都接触，整段夹稳和持续承重仍要看子步与滑移。

| 样本与逐帧表 | 全部回放行 / 纳入统计行 | 原始重定向→冻结执行目标 mm / ° | 活动目标→下发关节 FK mm / ° | 下发 FK→仿真实测夹爪 mm / ° |
|---|---:|---:|---:|---:|
| [456](456/mapping-execution/layers.csv) | 300 / 165 | 296.36 / 108.24 | 48.64 / 1.00 | 13.97 / 1.51 |
| [Chairbottle](chairbottle/mapping-execution/layers.csv) | 637 / 511 | 未保存原始字段 | 28.76 / 10.15 | 7.97 / 1.05 |
| [ep4](ep4/mapping-execution/layers.csv) | 355 / 295 | 未保存原始字段 | 226.13 / 14.42 | 33.21 / 2.95 |
| [HOT3D 002078](hot3d/mapping-execution/layers.csv) | 150 / 93 | 8.57 / 1.89 | 47.09 / 2.93 | 17.42 / 1.37 |
| [HOI4D](hoi4d/mapping-execution/layers.csv) | 269 / 124 | 27.00 / 18.51 | 34.57 / 18.83 | 17.56 / 1.06 |

第一列误差用包内同帧双目标差表达几何调整幅度；源手真值和物体相对抓姿准确度另验。活动目标从 trace 的 target_pair 与原物体参考反推，下发 FK 来自实际发给机器人的关节配置。ep4 需要先在大误差帧核对重规划目标、下发限速及时间对应关系，再确定 IK 的贡献。其历史包缺少预计算的 T_pad_object，本次用同帧 inv(T_world_pad) × T_world_object 还原；有独立保存该字段的包继续用原值。下一次新生成的执行 pair，须同时保留接触调整前目标、使用的物体轨迹和执行目标，便于逐段复核。

[Chairbottle 第一次取放三帧图](chairbottle/mobile-execution-three-frames.jpg) 取自同一物理回合，渲染视频哈希与 compose 记录一致。F42 和 F110 均有双侧接触和搬运放行，物体相对原支撑的净空分别为 108.6、68.3 mm。F178 已满足木椅释放授权、底盘停稳且双侧接触解除。[同回合视频与 HDF5](../../experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

在仓根激活项目 R1 环境后按样本复现。输入包、trace 和输出表路径由调用者传入。

~~~bash
set -eu
p="${R1_PY:-python3}"
out=$(mktemp -d)
for s in 456 chairbottle ep4 hot3d hoi4d; do
  ep=outputs/regression/five-intake-20261202/$s/episode
  if [ "$s" = chairbottle ]; then ep=outputs/experiments/chairbottle-episode-20261202/chairbottle; fi
  "$p" pipeline/agent3/test/checks/compare_carry_layers.py \
    inputs/frozen/$s/package/paired_targets.npz "$ep/evidence/multicontact_trace.npz" "$out/$s.csv"
done
~~~

### 右手身份与 456 尺度敏感性

456 的同片 ViDiHand2 记录为左手 0/300、右手 300/300 个有效帧；生产 AGILE 导出的元数据并未给出独立的手侧真值。456 与 Chairbottle 的执行 pair 均无第二只手的目标，历史下发关节索引对应右臂 6 轴及躯干 4 轴。右夹爪出现双指接触标记的执行行分别为 165/300、523/637，左夹爪均为 0 行（Chairbottle 包含片尾续跑）。这能确认这两份仿真记录的主抓手。外部配图或其他六例需核对各自的原帧和视角。[456 源片检测](../../../docs/plan/validation/456-final/vidihand2/inference_summary.json) · [R1 关节绑定](../../../pipeline/agent3/stage2/replay_multicontact.py#L104)

同一只盒子冻结网格的物体系尺寸为 46.97 × 23.08 × 43.83 mm。按 R1 碰撞指垫标定，最大内开口约 96.9 mm。在原始目标朝向下，F120/F135 所需跨过的投影宽为 44.19/44.49 mm。将盒子以自身包围盒中心放大到 1.2 倍时，宽为 53.02/53.39 mm；闭合中心线到凸包的最短距离从 18.24/54.69 mm 变为 13.72/49.81 mm，两次仍然错开。若按 Stage 0 全场景等比缩放的约定同步缩放盒子、手部目标和相对位置，1.2 倍时两项距离变为 21.88/65.63 mm。后者是对统一变换的几何复算。机器人可达性会随相对工位尺寸改变，需要另跑 IK。这里使用无限长闭合中心线，未模拟指垫厚度、摩擦与动力学。[三档几何结果](456/anchor-source/object-scale.json) · [R1 开口标定](../../../pipeline/agent3/stage2/large_range_track.py#L1667)

~~~bash
b=outputs/regression/five-intake-20261202/456/anchor-source
"${R1_PY:-python3}" pipeline/agent3/test/checks/check_object_scale.py \
  inputs/frozen/456/stage0_trace.npz "$b/observed-box-anchors.npz" \
  inputs/frozen/456/package/scene_assets/case_metric.obj --frames 120 135 --scales 1 1.1 1.2
~~~

固定底座物理对照可用 HOI4D 的右手纸盒片段作为候选。历史 base_reference_se2 恒定，但回读的底盘 X/Y 跨度约 186/117 mm。实施时将底盘在规划器及执行器中固定于同一实测可达站位，再从同一初态比较原重定向与仅在确认接触窗修正的抓姿/开口。逐步记录两侧指垫载荷、真实离台、盒系滑移、承重后开爪、独立放稳和恢复初态后重放已下发指令。尺度统一使用独立标定值；若需要评估尺度，把它单列为试验变量。
