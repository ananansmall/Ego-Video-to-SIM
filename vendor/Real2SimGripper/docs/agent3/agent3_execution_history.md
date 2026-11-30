# Agent 3 · 五个样本跑全 Stage 0、1、2

[Stage 0 重定向与跟随](stage0/20_stage0_tracking_and_acceptance.md) · [Stage 1 接触窗写入 pair](stage1/README.md) · [Stage 2 渲染与验收记录](stage2/21_retarget_render_acceptance.md)。历史阶段记录中的候选门槛按对应版本解释，现行规则见下方阶段合同。

[三路交接](../workflow/agent_handoffs.md) · [阶段合同](../workflow/mobile/contract.md) · [数据格式](../data/format.md)

**底盘与局部交互按阶段执行。** 到位停稳才进入近场抓取，闭爪和抬稳时保持同一站位。确认双指夹稳且物体真实离开原支撑后才进入持物搬运。两站之间持续闭爪并维持物体系抓姿，底盘与机械臂用连续全身 IK 协同跟随携物轨迹。到放置或重抓工位后以底盘实测确认停稳，再下放、承重开爪、撤手或重抓。交局部交互窗内的底盘目标和实测 XY／偏航，报告实际漂移。历史 456 的 F80–241 持物搬运与 F242–245 承重开爪是可直接参考的序列。 [456 物理回归](../../examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/RUN_REPORT.md) · [原片与四视图](../../examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_replay/source_and_sim.mp4)

核心交付是五个样本从同源输入到实际抓放的整条可复现流程。可用官方数据先起跑。五条分别接入 Agent 1 的物理场景与 Agent 2 的真实交互窗，各自验证和修复当前卡点。已有诊断记录可直接用于定位。

Stage 1 入执行前检查夹爪实测最大内距、候选夹持方向上的工件宽度和进爪余量。原尺度姿态超宽时，先找物体上另一个可达且有接触依据的抓取面。原尺度无可行抓姿时，可创建显式的均匀缩放副本，按对象局部坐标同步更新显示与碰撞网格、接触锚点和夹爪目标，重新确定物体落座高度与动力学参数。缩放版从一致的 Stage 0 输入和 pair 开跑，保存原对象尺寸、缩放系数与原点，单列验收，详见 [尺寸适配接口](../workflow/mobile/contract.md#夹爪尺寸适配)。

五个样本共用一张验收表，各列为样本、Stage 0、Stage 1、Stage 2 跟随、Stage 2 物理、首个断点和证据。每阶段逐项按 [统一验收表](../workflow/mobile/contract.md#agent-3-统一验收表) 给出 `PASS`、`FAIL` 或 `BLOCKED`。先验 Stage 0 源帧与坐标，再验 Stage 1 的真实窗口和可夹性，最后用同一候选做 Stage 2。某条缺件时完成其余样本，给出缺件及责任归属。

**当前姿态策略。** 公共 R1 执行入口固定使用躯干倾角、摆动和连续性软代价，贯穿主 IK、站位与抓放重解、回接。下发只按机械关节限位及步长限速。实测按原 `[12,16,18]°` 验收并记录超限。历史的 `--consistent-torso` 已从当前 CLI 删除。 [参数与生效入口](../data/parameters.md#生效入口与历史配置)

**入口和归档。** 当前移动抓放从 `pipeline/video_to_r1.py` 调用 `pipeline/agent3/stage2/replay_multicontact.py`。历史 `archive/test-runs` 的命令、配置及 trace 成套保留，复现旧结果与验证当前入口分别建运行目录。`examples/456483158-mobile-grasp/replay_mobile_grasp.py` 的独立入口和 `scripts/compat/cb_large_range_sim.py` 的旧 CLI 仍含旧姿态策略，保留作历史对照。公共 Stage 0 和 Stage 2 从后者复用机器人场景构建函数。 [公共执行入口](../../pipeline/video_to_r1.py) · [当前 R1 runner](../../pipeline/agent3/stage2/replay_multicontact.py)

**文件索引。** 在仓库根运行 `python3 scripts/maintenance/organize_r1_workspace.py` 预览。需要保存时使用 `--output docs/archive/WORKSPACE_INDEX.md` 生成新的 Markdown。索引按阶段列入口、文档、成功证据、实际回放判定和旧启动命令，现有目录可继续用原链接核对证据。 [整理脚本](../../scripts/maintenance/organize_r1_workspace.py)

对每条分别设置已冻结的 `VIDEO`、`STAGE0`、`RETARGET` 和 `WINDOWS`。先生成 Stage 0、Stage 1 的可验产物。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
FC="$PWD/examples/r1_multicontact/runs/five-case-review"
mkdir -p outputs/stage2
OUT="$(mktemp -d "$PWD/outputs/stage2/${CASE:?set sample}.XXXXXXXX")"

"$PY" pipeline/agent3/stage0/stage0_render.py --trace "${STAGE0:?set frozen trace}" \
  --package "${RETARGET:?set independently verified input package}" \
  --video "${VIDEO:?set source video}" --out "$OUT/stage0"
"$PY" pipeline/video_to_r1.py --video "$VIDEO" --out "$OUT/full" \
  --handoff-stage0 "$STAGE0" --retarget-package "$RETARGET" \
  --contact-windows "${WINDOWS:?set bound contact-window results}" \
  --stages merge_pair
"$PY" pipeline/agent3/stage0/stage0_render.py --stage 1 --trace "$STAGE0" \
  --package "$OUT/full/pair" --video "$VIDEO" --out "$OUT/stage1"
```

确认 Stage 1 后在同一运行目录做物理和审计。以下入口采用当前软姿态执行策略，历史诊断保留原始收据。

```bash
CFG="${STAGE2_CFG:?set verified Stage 2 config}"
RUNNER="$PWD/pipeline/agent3/stage2/replay_multicontact.py"
sha256sum "$CFG" "$OUT/full/pair/paired_targets.npz" > "$OUT/stage2-inputs.sha256"
"$PY" pipeline/video_to_r1.py --video "$VIDEO" --out "$OUT/full" \
  --handoff-stage0 "$STAGE0" --retarget-package "$RETARGET" \
  --contact-windows "$WINDOWS" --runner "$RUNNER" \
  --runner-args="--config $CFG --contact-policy --speed 0.5" --stages physics audit
```

五份历史诊断输入的 Stage 0 都在 `$FC/round4/<sample>/stage0-firstpass-v1/stage0_trace.npz`，样本目录为 `456`、`ep4`、`hot3d`、`hoi4d`、`chairbottle`，源帧与对应诊断包已核对。456 和 ep4 的诊断包在 `$FC/round13/<sample>/pair`，HOT3D 在 `$FC/round12/hot3d/B/pair`，HOI4D 与 Chairbottle 在 `$FC/round6/<sample>/stage1-r2/pair`。如需复现旧物理，用 `--package <历史包> --stages physics audit`。正式 Stage 1 接入当轮核对后的窗口。

- **Stage 0。** 五条验证相机、手、物体、观测掩码和统一米制重力框架。HOT3D 的同帧数据从 `/cto_studio/linzhengan/dataset/hot3d/train_aria/clip-002078.tar` 读取。冻结源帧、重定向和物体轨迹，逐条交整段三维回放。
- **Stage 1。** 用官方手物证据先形成几何接触候选包。几何来源可做执行基线，AGILE 和 4D-HOF 分别登记。接上 Agent 2 的真实窗口后，比对源帧与对象 ID，验证 Stage 0 哈希、窗外逐帧一致、50 mm 接缝与目标净空。候选目录通过总入口的 `--handoff-stage0`、`--retarget-package`、`--contact-windows` 传入，并执行 `--stages merge_pair physics audit`。
- **Stage 2。** 五条依次验两个实际指垫受力、物体脱离起始支撑、搬运时保持物体系姿态、目标承重后实测开爪、撤手独立放稳。登记本轮配置实读的 50/40 mm 物理门值及每次判定。从官方轨迹和整姿态下的碰撞网格检查物体底面净空。先复现 HOT3D 的空标签用例。用起始实际接触或已验收的物体／支撑几何锁定本次抓取的原支撑 ID。移动段按该 ID 读取卸载和净空，放置按独立的目标支撑读取承重。补一个原支撑未卸载就不准搬运的负例以及空标签后仍可正确确认真实离台的正例。将待修的位姿、双指接触、基座、碰撞或驱动首断点定位到源帧。在窗口内附目标、IK、下发和物理回读。真实持物与离台同时达标才记搬运。没有实际承重释放和放稳，判部分完成。
- **交付。** 按 456、ep4、HOT3D、HOI4D、Chairbottle 五行交付，不以另一个样本替换缺件样本。每个阶段附同源三维 MP4、逐帧 CSV、输入哈希、代码版本与复现命令。Stage 2 导出一份带完整场景的左原片／右四视图、独立机身第一视角和右腕，标明黑线为 Stage 0 指垫目标、红线为物理实测。验收报告将数据准备、各阶段实际跑通与物理通过分别登记。


## 五样本逐阶段验收

此表以五份实际冻结 Stage 0、对应 pair 和既有物理回读重新核对。Stage 0 的帧轴、文件和三维回放是五条均已验证的部分。全阶段结论仍分别核对轨迹证据、交互窗口与物理结果。表中的未通过或缺证据保留到更新后的对应阶段出具同源结果为止。

| 样本 | Stage 0 原重定向 | Stage 1 局部交互与最终 pair | Stage 2 跟随与物理 |
| --- | --- | --- | --- |
| **456** | F0–299 冻结齐全，手 300/300，盒子有 20 个观测锚。黑线和原开口与最终 pair 保存的 retarget 字段完全相同。独立盒姿的同帧米制注册与携物段连续性需复核。 | **已定位输入错误。** Stage 0 与 manifest 哈希一致，F45–248 以外三项不变。走廊内改了 197 行盒姿，旧 pair 在 F143 低于在途净空门，F146 穿桌。恢复盒姿需追溯同源独立观测。 | **A 的离台、搬运、撤腕与独立支撑已实测。** 冻结场景的新 A 消除 42 帧碰支撑，继续保持 517/517 子步独立支撑，撤腕净位移 136.34 mm。末态与椅面可承重目标差 2.10°，与旧 pair 仍差 20.13°。F66 的机械关节读回仍有极小越界，源轨迹保真未过。B 在 F143 受几何输入阻断。 |
| **ep4** | F531–840 冻结齐全。手 248/310 观测、62 帧补齐，只有 4 个物体深度锚。检查抓放关键帧的手、物、支撑与工具轴，整体映射质量仍待核实。 | **交互证据缺。** Stage 0 同源绑定、F550–840 外 19 行逐元素一致。实际是几何走廊，改了 291 行物体位姿，缺按原片确认的短窗及其 AGILE 产物。 | **同源对照尚未通过。** 最新零接触 pair 310 帧、双指 0 帧、碰台 291 帧。冻结正例在最新公共执行器恢复了真实离台和承重后开爪，开爪后的放稳仍失败。 |
| **HOT3D 002078** | F0–149 手、物体观测均 150/150，物体 6DoF 进入候选时逐行保留。Stage 0 渲染用右臂 IK 的诊断有 115/150 行超其报告阈值，需分开核实腕轴映射与全身可达性。 | **候选有改动，正式交接失败。** 几何网格抓姿 B 有 115 行指垫和 93 行开口与 Stage 0 不同，manifest 未绑定 Stage 0，也无正式窗口。 | **诊断失败。** 严格 50/40 mm 回放从实测找到原支撑 stool，双指仅 4 帧，未确认离台。 |
| **HOI4D 纸盒** | F31–299 冻结齐全，手 269/269，当前包只标 2 个直接盒姿观测，余 267 行填补。接触与搬运阶段的对象参考观测质量仍待验证。 | **空窗透传已验证，交互缺证据。** 指垫、开口和物体 269 行原样传入，有源片接触锚 F56/F174，缺可执行的优化窗。 | **诊断失败。** 历史 269 帧物理仅 3 帧双指，盒底相对原支撑最高约 26.3 mm，未达到 50 mm；同支撑放回的释放逻辑需验证。 |
| **Chairbottle** | F0–591 冻结齐全，手 592/592，物体 40/592 直接观测。旧冻结 F209→210 为 63.42 mm；修复平滑边界后新候选降为 45.75 mm。 | **空窗透传已验证，交互缺证据。** 592 行指垫、开口和瓶姿原样传入，继承 Stage 0 跳变。已有原片首抓、木椅释放、重抓和白椅释放的时间证据，缺正式短窗产物。 | **底盘绕行已验，完整物理未过。** 最新同源复测 592 帧无支撑碰撞，木椅与白椅固定工位停稳标记完整，仍无双指持物并有 12 帧腕臂自碰。接触目标与连续全身可达性仍需分别验证。 |


456 和 ep4 各有单独冻结的历史物理正例。ep4 的扩展回放在 F827 授权、F828 实测开爪，F829–857 有 1.936 s 连续独立支撑，机器人碰支撑 0 帧。从已有结果看，物理执行链在该冻结输入上曾成立。当前 310 帧诊断载入的是另一个 pair，仍要回归。 [456 历史验收](../success/456/README.md) · [ep4 冻结物理证据](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L1385)

五条历史联合诊断的实读净空门均为 0/0 mm。456 严格 A/B 和 HOT3D 严格诊断另列。当前五条中的公共结构验证已经完成，完整阶段验收仍为 0/5。Stage 0 的渲染 FK 只是给定底盘参考下的右臂诊断。正式 Stage 2 的全身可达性、实际下发与物理照常单验。


两个公共执行边界也可从当前包和代码核对。HOI4D 的 269 行都绑定 table，并在 F175 有显式开口请求，现有释放候选筛选却排除了目标支撑等于原支撑的情况。同面抓放必须以不同的事件及承重时序区分。Chairbottle 在木椅 F156 和白椅 F576 都有开口请求，需验证第一次撤离后锁存抓姿能为真正的第二次抓取重新建立。这两项是后续共用入口的回归条件，当前归档物理在更早阶段就中断。 [当前释放候选条件](../../examples/r1_multicontact/replay_multicontact.py#L1103)

[五条物理回读与输入身份](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/round16_readback.json) · [原有分样本验收](round16_and_resources.md#五样本为什么失败) · [统一判据](../workflow/mobile/contract.md#agent-3-统一验收表)

## 当前优先解决的公共执行问题

**开题中的核心工作是从同源交互任务生成可执行移动操作。** 统一执行器应把视频的局部交互锚点、底盘和全身连续运动，以及实际夹持与承重反馈接在同一条执行时间轴。用已有场景、真值或冻结输入可以优先验 Agent 3。用 [456 的历史物理结果](../success/456/README.md) 给出可验证的正例，用 [7 号的无承重负例](../success/pickplace7/README.md) 验证释放判据。

已核对两处共享断点。两个样本的读回与配置哈希见 [独立复核 JSON](../../archive/test-runs/stage2/agent3-gate-readback.2ztHWyzW/gate_readback.json)。

| 层 | 修复前回读 | 对应改动 |
| --- | --- | --- |
| 站位、停稳与实际下发 | 旧版静止计算取计划底盘轨迹，闭爪门看 XY 到位。456 软候选锁定期下发 XY／偏航步长峰值均为 0。F165 实测单帧 XY 移动 20.91 mm，与下发差 55.96 mm。复用本轮静止阈值 8.84 mm 和原读取时序，用下发前已有的实测位置重算相同两帧窗，24 个锁定帧的停稳标签与实测判定不符，最大实测窗位移为 F176 的 31.50 mm。 [原 trace](../../archive/test-runs/stage2/softfix-B/multicontact_trace.npz) · [输入与配置哈希](../../archive/test-runs/stage2/softfix-B/input-hashes.txt) | 按几何和 IK 提前到可达站位。以实际 XY／偏航和连续静止判据确认站位后，才推进接近、闭爪或下放。等待期间保持局部交互锚点和动作进度，超时逐窗报断点。 [停稳判断实现](../../examples/r1_multicontact/contact_replay_policy.py#L8) |
| 原支撑、离台与带物阶段 | 旧版卸载判据要求相邻源帧支撑 ID 相同且非空。HOT3D 002078 历史诊断有 45 帧双指接触，相关源行支撑 ID 全为空。按支撑体单独读取的物理冲量显示原支撑为 stool，F0 起有荷载，首次双指前累计冲量 6.56 N·s，table 通道一直为零。原支撑可以从接触证据确认，而空标签会阻断旧版卸载判定。 [HOT3D 原 trace](../../archive/test-runs/stage2/regress-HOT3D/multicontact_trace.npz) | 每次抓取锁存经初始物理接触或几何验收确认的原支撑，并随同一对象读卸载和净空。将下一工位支撑另外绑定给释放。读不到原支撑证据时停在对应阶段。 [当前离台实现](../../examples/r1_multicontact/replay_multicontact.py#L1018) |

共享审计现已逐帧导出底盘下发目标、下发步长、仿真实测步长和实测对下发偏差。旧字段 `premature_transport_rows` 表示锁定期间仍有较大的计划步进，审计输出称为 `unreleased_plan_motion`。报告以对应锁定帧的下发与实测核实运动。 [审计代码](../../examples/r1_multicontact/audit_contact_replay.py#L57) · [复核 JSON](../../archive/test-runs/stage2/agent3-audit.qZgD1i9y/contact_replay_audit.json) · [逐帧 CSV](../../archive/test-runs/stage2/agent3-audit.qZgD1i9y/contact_replay_frames.csv) · [现有 A/B 数据](../data/parameters.md#456-软姿态诊断快照)

联调顺序采用同一条共享入口。先冻结 pair 和生效配置，同时用 456 物理正例的动作顺序与 HOT3D 的跨空支撑标签验证上述两处断点，再按同样代码验 ep4 和 HOI4D 的执行可达性以及 Chairbottle 的重抓。五条都过逐阶段验收才登记整体通过。7 号使用已有历史证据，当前无需重跑。每个运行写独立目录，从实测发布碰撞、停稳、夹持、净空、滑移、承重开爪及撤手后的放稳数据。

### 共享执行器现行实现

- 抓取和放置使用各自固定的站位目标。闭爪前核对实际 XY、偏航和最近约 0.1 秒的实测位移。等待站位时保持上一可行臂命令。轨迹按原源帧走，耗尽当前片段时仍需报告到位失败。
- 每次抓取锁存有承重冲量的原支撑。净空以实测承重点与旋转后的物体碰撞体最低点计算。搬运前核对持续双指、实际卸载和配置净空，搬运中接触或净空失效会锁住底盘。双指保持时可在原地恢复净空，并在搬运时将预计低于保持净空的腕部目标适当提高。
- 目标支撑按手物包的放置意图核对。指定支撑连续承重且底盘实测停稳后才发开爪命令。下发、夹爪实测开口、撤手及最终放稳分别记证据。释放后下一次抓取重新锁存起始支撑。

[物理执行入口](../../examples/r1_multicontact/replay_multicontact.py) · [停稳和开口策略及自检](../../examples/r1_multicontact/contact_replay_policy.py) · [数据回读与字段](../data/format.md#stage-2-记录物理回读)

### 共享改动的物理复核

严格 456 固定同一 pair 和同一 soft Bstrong 配置，离台／保持门仍为 50/40 mm。只保留最终复跑证据作为默认查看入口。

| 456 复跑 | 双指接触帧 | 有物理放行的搬运下发帧 | 物体水平净移 | 机器人碰支撑帧 | 椅面承重 / 释放 |
| --- | ---: | ---: | ---: | ---: | --- |
| Round 16 严格基线 | 67 | 30（旧计划步进口径） | 31.60 mm | 67 | 0 / 0 |
| 实测停稳与原支撑版 | 211 | 40 | 4.73 mm | 42 | 0 / 0 |
| 加入净空保持与恢复 | 67 | 52 | 462.32 mm | 42 | 0 / 0 |

中间版 F143 的实测净空从 42.91 mm 落到 28.69 mm，下一帧底盘按门锁住，但双指仍持物。最终版在 F143–155 触发 13 次腕部净空纠正，继续运输到 F155。F155 实测物体系平移滑移达到 38.31 mm（以首次放行帧为参考），F156 双指接触为 0，搬运下发停止。椅面承重全程为零，保持关闭；当前执行断点为搬运中的实测失夹。下发冻结行 XY／偏航步长最大值均为零。 [456 最终 verdict](../../archive/test-runs/stage2/agent3-physical-gates-updated.iBEAyplF/456/verdict.json) · [逐帧审计](../../archive/test-runs/stage2/agent3-physical-gates-updated.iBEAyplF/456/contact_replay_frames.csv)

HOT3D 严格回放在源支撑标签为空时记录原支撑 `stool`，双指只有 4 帧，未确认离台。此处下一次验夹姿及保持接触。移除目标承重、偏航未到位、底盘在静止窗口中往返、承重后允许张开均有自检。现有两条复跑缺一次真正的承重释放，还需物理正例验新开爪链路。 [HOT3D verdict](../../archive/test-runs/stage2/agent3-physical-gates.SoNkublg/hot3d-B/verdict.json)

复现时用同一份冻结配置和新输出目录。HOT3D 只替换成 `round12/hot3d/B/pair` 并沿用本次严格配置。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
PAIR="$PWD/examples/r1_multicontact/runs/five-case-review/round13/456/pair"
CFG="$PWD/archive/test-runs/stage2/resource-hot3d.E03F2KTV/456-softfix-Bstrong.config.json"
OUT="$(mktemp -d "$PWD/outputs/stage2/shared-gates-check.XXXXXXXX")"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2   "$PY" examples/r1_multicontact/replay_multicontact.py "$PAIR" "$OUT"   --config "$CFG" --contact-policy --speed .5
"$PY" examples/r1_multicontact/audit_contact_replay.py "$PAIR" "$OUT"
```


### 本轮收口

主管线继续采用「米制场景和手物观测 → Stage 0 冻结原重定向 → Stage 1 局部手物交互 → Stage 2 全身移动与物理闭环」。本轮结论是**交接方向成立，当前串接及物理结果仍待联合验收**。已验证的范围如下。

| 阶段 | 本轮得到的证据 | 仍需验证 |
| --- | --- | --- |
| Stage 0 | 冻结 pair 与物理 trace 的源帧、哈希可对账。 | 作为从原片生产 pair 的一轮完整验收，仍需使用同次场景、手物观测和原重定向产物。 |
| Stage 1 | 456 复用了有冻结 Stage 0 绑定的历史包，登记 F45–242 为一个包含首抓、持物和释放的走廊。HOT3D 复用了空窗几何基线。 | 将原片确认的抓取、放置和重抓短窗与中间搬运规划分开。分别核对窗内改动、窗外保真和算法来源。现有两个包可做 Stage 2 诊断对照。 |
| Stage 2 | 已实跑实测停稳、原支撑锁存、净空放行和失夹停运。停稳及承重开爪策略自检通过。 | 在同一入口取得一段夹稳搬运、目标承重、实测开爪及撤手后独立支撑的完整物理正例，再跑五样本的全阶段验收。 |

Luna 在服务器独立核对了 456 两版 trace 和实际加载的 pair，哈希一致。停稳与开口策略及循环释放两项自检通过。两版实际搬运结果仅用于诊断，净空恢复版 F155 超过 10 mm 持物滑移门，F156 双指接触归零，椅面承重仍为 0。[同输入逐帧证据](../../archive/test-runs/stage2/agent3-physical-gates-updated.iBEAyplF/456/contact_replay_frames.csv)

Luna 按源帧对比了输入 pair 和最终下发 FK。F153 和 F154，执行器加载的 `T_world_pad` 分别步进 27.59 mm／1.79° 和 27.61 mm／1.79°，而最终下发 `command_pad_fk` 分别步进 55.96 mm／21.09° 和 88.00 mm／33.27°。这两次下发变化先于 F155 的滑移超线和 F156 的失夹。现有记录能定位放大的位置及先后关系，仍需单因素对照确认究竟由净空纠正、IK 分支变化或其它执行差异引起。

**执行层下一次设计验证集中在持物轨迹生成。** 从稳定夹持时刻锁存真实的物体系夹爪变换，以物体路径生成腕部目标。把净空、站位和携物避碰放在同一段连续规划里，执行中的纠偏沿该段连续限速。当前净空纠正直接重算逐帧腕部目标，并从上一帧实测手物位姿计算相对变换。该实现已用于诊断，物体系抓姿一致性和平滑切入／退出仍须明确验收。到放置站位后以实测停稳推进下放，承重达到规定时序后才开爪。继续用同一 pair、配置与物理条件对照目标、计划 FK、下发和实测，在通过前保持 50/40 mm 门值。



### 连续携物对照口径

456 固定物理 pair 指纹 `0f6b29f4…cb88bb`、soft Bstrong 配置、源帧 F0–299、20 s 物理时长。原输入 `base_reference_se2` 全段为同一站位，物体参考平面净移约 936 mm。旧执行的最终下发底盘平面净移仅 2.71 mm。因此连续携物对照须验证实际底盘到达放置工位，不能只用非零底盘下发帧数判定搬运。 [冻结 pair 清单](../../examples/r1_multicontact/runs/five-case-review/round13/456/pair/agile_pair_manifest.json)

- **基线**。首次携物放行 F104，以 F103 帧末的实测物体系抓姿作为固定参考。在 F104–155 的放行区间测得最终指垫下发步进 P95／最大为 **43.51／88.00 mm**、**9.70／33.27°**。相对该锁存参考的最大滑移为 **42.58 mm**，首次越过 10 mm 在 F155。末态目标 XY 误差 542.73 mm，椅面承重、释放和独立放稳均为零。 [基线 trace](../../archive/test-runs/stage2/agent3-physical-gates-updated.iBEAyplF/456/multicontact_trace.npz) · [同口径基线审计](../../archive/test-runs/stage2/carry-audit-baseline.VF6KPSZy/contact_replay_audit.json)
- **放置接缝**。按 F103 实测物体系抓姿和末帧目标物体位姿合成的腕部目标，与旧 pair 末帧腕部目标相差约 81.78°。候选需持续用同一抓姿生成下放目标，并在实测释放后才接回空爪轨迹，接受与冻结参考的同源误差审计。
- **参考轨迹检查**。用冻结 456 的实测拾取姿态和对应目标椅面位姿生成 109 行携物与 30 行下放的参考序列。锁存抓姿贯穿两段，携物参考最小净空 52.37 mm，参考指垫最大步进 16.28 mm／1.38°，底盘参考净移 0.938 m，进入下放后固定。此组数值来自规划参考，联合 IK 下发和物理闭环结果另验。[参考生成与自检](../../examples/r1_multicontact/contact_replay_policy.py)
- **离线联合 IK**。同一段参考通过现有 R1 全身 IK 联合求解，首行初值使用相对底盘参考的偏移。得到底盘规划净移 0.938 m，指垫 FK 最大步进 16.28 mm／1.46°，目标到 FK 的全段 P95 误差 7.34 mm／3.51°。离线结果仅验证可达性和规划连续性，碰撞、滑移和真实开爪由物理 trace 验收。[离线联合 IK 数据](../../archive/test-runs/stage2/carry-audit-baseline.VF6KPSZy/offline-wbc-feasibility.json)
- **释放请求回归**。放置承重判定可接收并锁存原片明确的开爪请求。同一动作状态中的开口回落不取消请求，仍要满足指定支撑的连续荷载和双指条件。循环门自检已覆盖同状态开口及无承重条件；真实物理释放仍在候选验收范围内。[循环门与自检](../../examples/r1_multicontact/cycle_gate.py)
- **接入状态**。主执行器在实际获准搬运后读取上一帧实测手物位姿，锁存 `live_carry_object_to_pad`，以同一段物体路径联合重解底盘和腕部。逐帧审计独立用同一物理观测复算锚点，可检出运行中重新锁定抓姿。接口、编译及策略自检已通过，候选是否完成持物、停稳下放、承重释放以新物理 trace 为准。
- **候选复核**。按同样定义报告实际承重、离台、持续双指、底盘实测站位、下发 FK 步进、锁存后的物体系滑移、真实目标荷载、开爪和撤手后的独立放稳。携物区间覆盖到实际放置，单独列失夹后一帧以确认门控动作。
- **验收顺序**。冻结输入不变，以离台 50 mm、保持 40 mm 和滑移峰值 ≤10 mm 验携物。指定椅面承重后实测开爪，撤手后独立支撑 ≥1 s。456 达到完整闭环后，五条统一执行回归。


#### 同一 pair 物理对照

Luna xhigh 在 dgx56 完成 456 的整段物理对照。冻结 pair、配置、源帧、回放速度与基线一致。候选实际生效为 50 mm 离台和 40 mm 搬运保持净空，躯干走软代价，回放记录硬姿态投影 0 次。

| 同一输入 | 实测底盘平移（放行区间） | 下发指垫步进最大值 | 固定物体系滑移峰值 | 椅面承重／释放／放稳 |
| --- | ---: | ---: | ---: | --- |
| 连续携物前（F104–155） | 0.61 mm | 88.00 mm／33.27° | 42.58 mm | 均未发生 |
| 连续携物首版（F104–218） | 937.45 mm | 16.27 mm／1.38° | 0.0156 mm | 均未发生 |

候选在 F104 从 F103 帧末的实测手物变换锁存抓姿，锚点与独立复算一致。放行区间物体水平实测净移 938.49 mm，双指仍夹住盒子。F218 下放使相对**原桌面**的净空降为 38.23 mm，F219 起搬运门同时冻结底盘与腕部。最终腕部仍保持冻结高度，F299 原桌面净空为 37.64 mm，椅面冲量全段为零。候选还有 42 帧机器人与支撑碰撞，完整物理验收为 FAIL。 [输入与代码指纹](../../archive/test-runs/stage2/carry-456-physics.810e5b8c/input.sha256) · [候选逐帧证据](../../archive/test-runs/stage2/carry-456-physics.810e5b8c/physics/contact_replay_frames.csv) · [候选 verdict](../../archive/test-runs/stage2/carry-456-physics.810e5b8c/physics/verdict.json)


本次全段实测指垫对冻结 pair 的 P95 误差为 **310.26 mm／85.54°**，对实际下发 FK 为 **15.16 mm／5.21°**。持物稳定说明新参考在该段可执行。原片保真仍要分别核对 Stage 0、Stage 1 和 Stage 2 执行参考，当前两端插值产生的携物计划及尾段等待都可能改变同源跟随。上述全段指标仅作诊断，正式跟随仍按已核实的交互窗与窗外分开评分。 [四层轨迹审计](../../archive/test-runs/stage2/carry-456-physics.810e5b8c/physics/contact_replay_audit.json)

公共执行器需要把到位停稳与下放变成显式推进条件。保持 50/40 mm 门用于确认离台及带物通行。到下一工位后，等待同一实际下发站位的停稳回读，冻结底盘，继续用物体系抓姿下放。接下来以目标支撑连续承重判定开爪，撤手后按物理时间查独立放稳。复跑先核对该阶段切换是否消除冻结，之后才按统一门槛判定是否启动五条回归。


#### 原物体路径保形重定时 A/B

Luna xhigh 在 dgx56 使用同一冻结 456 pair（`0f6b29f4…cb88bb`）和 Bstrong 配置（`330a087f…b937`）。A 保留起点到落点的两端插值，B 保持冻结 pair 的物体 6DoF 几何路径，只改变进度。两版共用停稳、固定底盘下放与承重授权规则，保持 50/40 mm。基线黑线来自绑定的冻结 Stage 0，源帧、指垫和开口与 pair 的原重定向字段逐元素相同，红线用各版物理实测指垫。

**B 的路径预检。** 以冻结物体网格随逐帧 6DoF 变换后的最低顶点计算底高，在该顶点 XY 对实际桌面碰撞网格垂直求交。F142、F143 的实测几何参考净空分别为 +46.84、+32.32 mm，F143 首次不满足在途 40 mm。F146、F150 已分别低于桌面 11.17、69.07 mm，桌面求交约 z=0.780 m。盒子中心在这些帧仍为约 (−0.0501, 0.2319) m。本 pair 的直接观测标记仅 20/300 行，F150 虽带观测标记，但它的最终盒姿与冻结 Stage 0 不同。历史合并清单在 F45–248 改写过物体路径。该结果归入冻结执行输入的几何冲突，原片重建误差另行验证。 [冻结 pair 清单](../../examples/r1_multicontact/runs/five-case-review/round13/456/pair/agile_pair_manifest.json) · [实际支撑与物体几何](../../examples/r1_multicontact/runs/five-case-review/round13/456/pair/geometry.json)


**物理对照结论。** 两版完成 300 帧、15 Hz 回放和 250 Hz 物理，runner 指纹相同（`99ee4664…d7ed`），实际加载 pair、配置、场景资产和 Stage 0 哈希一致，接触探针 trace 逐字节相同（`35f94537…a8018f16`）。两版报告实读 `50.0 / 40.0 mm`。B 实施的是冻结参考逐行半速推进，可执行前缀未改几何。该前缀没有覆盖需要在线自适应调速的完整路径。

| 指标 | A · 现有两端插值 | B · 冻结物体路径、半速 |
| --- | --- | --- |
| 双指抓起、离台 | 与 B 一致，F103 物体系锚点，F104 开始携物 | 与 A 一致 |
| 在途实测底盘净移 | 937.32 mm，F104–212 | 2.81 mm，F104–142 |
| 在途下发指垫最大步进 | 16.27 mm／1.38° | 14.15 mm／1.81° |
| 在途固定锚点滑移峰值 | 0.0156 mm | 0.0136 mm |
| 首个放置或搬运断点 | F213 实测底盘停稳后开始下放，F238 右指碰椅，F247 后失去双指，F256 起碰地 | F143 参考净空不足 40 mm，停止推进冻结物体路径，底盘保持在桌边，未进入横向搬运与放置 |
| 目标承重后开爪与独立放稳 | 椅面只有零散冲量，夹中承重 0 帧，开爪 0，独立放稳 0 | 未到目标工位，三项未发生 |
| 联合验收 | FAIL | BLOCKED（冻结参考几何） |

**对齐口径。** 起夹和离台阶段 F0–103，底盘、关节下发、夹爪、物体和双指接触回读逐元素一致。共同抬升 F89–103 的黑红指垫距离 P95 均为 384.67 mm，黑线到冻结执行 pair 的距离已为 382.91 mm，实测到下发为 6.76 mm。差距在这次更换携物参考以前已存在。两版共同发过的 F104–142 可按同源参考行对照，黑红 P95 为 A 773.98 mm、B 950.66 mm。此时 A 已横移约 231 mm，B 仍在桌边，后续搬运没有共同的空间进度。表中的跳变和滑移按各自放行的在途区间取样，B 无完整搬运及落座数据，不能据此排名两种算法。A 从 F213 到首次碰椅前，实际下发底盘位置不动，实测 XY 漂移峰值 4.86 mm。

**下发接缝还有独立失败。** A 在 F233 切入放置标记并锁运输时，下发 FK 单步达到 **99.05 mm／27.47°**，先于 F238 的首次碰椅。全段最大单步发生在 F247，为 **331.20 mm／50.66°**。B 阻断后底盘下发保持固定，但 F233 同一源帧仍触发固定站位分支，腕部重新下发 **13.28 mm**，开爪未授权。本轮 B 的安全前缀几何与阻断条件得到验证，阻断后的腕部保持还存在公共状态切换问题。

- **A 成品**。[左原片右四视图 MP4](../../archive/test-runs/stage2/carry-456-A-endpoint.99ee4664/physics/source_and_sim.mp4) · [逐帧审计](../../archive/test-runs/stage2/carry-456-A-endpoint.99ee4664/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/carry-456-A-endpoint.99ee4664/physics/verdict.json) · [执行命令和环境](../../archive/test-runs/stage2/carry-456-A-endpoint.99ee4664/run.json)
- **B 成品**。[左原片右四视图 MP4](../../archive/test-runs/stage2/carry-456-B-reference.99ee4664/physics/source_and_sim.mp4) · [逐帧审计](../../archive/test-runs/stage2/carry-456-B-reference.99ee4664/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/carry-456-B-reference.99ee4664/physics/verdict.json) · [执行命令和环境](../../archive/test-runs/stage2/carry-456-B-reference.99ee4664/run.json)
- **同源逐帧对照**。保留物理秒数、黑红 XYZ、下发指垫步进和物体系滑移。两段 MP4 均逐帧解码核对 300 帧，B 从 F143 显示阻断。 [共同源帧 CSV](../../archive/test-runs/stage2/carry-456-B-reference.99ee4664/physics/ab_common_source_rows.csv)

两版均未通过完整抓放，五样本回归未启动。本轮确定的后续断点是 B 的冻结物体轨迹几何，以及两版的放置状态切换、A 的下放连续性和夹爪对椅面的净空。


#### 456 盒姿的写入谱系

冻结 Stage 0 到最终 pair 的原重定向指垫和开口逐元素保留。执行用盒姿在登记走廊 F45–248 内有 197 行改写，首次明显变化在 F79（平移 2.39 mm）。F150 仍标为有观测，最终盒姿却与冻结 Stage 0 相差 966.78 mm／122.64°，因此该标记只能表示源观测存在，不能作为最终执行盒姿未经改写的证据。

F150 的盒中心在绑定 Stage 0 为 (0.170, 1.161) m，在历史 Round 6 为 (0.128, 1.234) m，均已离开桌面所在 XY 范围。Round 8 走廊改写后变为 (−0.050, 0.232) m，落回桌面范围内。Round 8 的 `T_world_object` 与 Round 13 最终包 300 行完全相同，穿桌问题已在 Round 8 的执行包中出现。后续站位转换保留了这段盒姿。 [Round 8 物体和站位清单](../../examples/r1_multicontact/runs/five-case-review/round8/456/round8-wf/pair/agile_pair_manifest.json) · [最终 pair 清单](../../examples/r1_multicontact/runs/five-case-review/round13/456/pair/agile_pair_manifest.json)


原片逐帧查看显示，F104 手持盒仍在白桌区域，F125 移到桌角，F143 和 F150 已持盒来到椅侧。F180 仍持盒，F210 在椅面近处，F242 手撤离且盒留在坐垫上。可核对动作顺序和桌椅相对位置，具体的盒底高度和 6DoF 仍采用独立同帧证据。 [原片](/cto_studio/linzhengan/3d_ws/456483158.mp4)

独立 `paired_refined` 与历史成功包的 F0–285 相机外参、原手变换及盒子网格哈希一致，可以逐帧与原片核对。该独立盒姿自身的几何说明已登记首帧盒底低于桌面 17.15 mm、尾帧低于椅面 11.15 mm，而且 F286–299 无该轨迹的直接覆盖。恢复需复核同帧观测和支撑，分别保存观测层与执行参考，保留有证据的路径与缺帧标记。 [独立姿态几何记录](../../examples/456483158-mobile-grasp/scene_agile/paired_refined/geometry.json) · [原片接触与离台证据](../../examples/456483158-mobile-grasp/runs/f75-source-evidence-20261117/README.md)


**独立观测的恢复边界。** 旧 AGILE 缓存有 100 组 RGB、SAM3 物体掩膜、MoGe 深度及相机系跟踪姿态。抽验 13 组，同源解码匹配到 `source_frame=3×采样行`，像素平均绝对差 0.68–1.11。盒姿原始回投在 F105、135、150 可在原片中核对，但原始独立轨迹在 F75–140 中，与已实测离台的 F103 盒姿平移最接近的是 F90，仍差 **277.46 mm／88.7°**，不能直接接到已验起夹。MoGe 与 RAS 内参和逐帧米制深度都需复核。用同一物体掩膜读取 RAS 深度，F120 的世界 Z P10–P90 为 **0.337–0.936 m**，F135 为 **0.008–0.191 m**，与原片仍手持盒子的状态不符。这批深度在搬运转场混入了背景，缺的是能核验的动态盒姿，而掩膜和原片可用。保持原包并暂缓发布恢复候选。 [缓存采样口径](/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/seq_ef3r/ef3r_source.json) · [RAS 深度和标定](../../examples/456483158-mobile-grasp/scene_agile/full-scene-dev.tYpPDq/ras-output-v3)


#### 456 到位与连续下放的控制器对照

Luna xhigh 使用旧冻结 pair `0f6b29f4…cb88bb`，同一 runner `12b38cbc…e558`、同一配置 `330a087f…b937`、同一接触探针 `87719146…e6d9e`。两版实读离台 50 mm、在途保持 40 mm。**该对照隔离验证控制器，独立盒姿恢复未发布。** A 仍为两端插值，B 仍为冻结物体路径半速，在 F143 阻断。

| 项目 | 修订后 A | 修订后 B |
| --- | --- | --- |
| 真实放行及滑移 | F103 实测净空 52.37 mm，F104–212 放行在途，底盘净移 937.32 mm、滑移峰值 0.0156 mm | F104–142 放行，底盘净移 2.81 mm、滑移峰值 0.0136 mm |
| 实测到位和连续下放 | F213 工位实测停稳后沿固定抓姿下放，F233 进入放置门不再重解腕部。F233 下发 **25.45 mm／2.01°**（旧 99.05 mm／27.47°），F247 下发 **1.19 mm／0.25°**（旧 331.20 mm／50.66°） | F143 阻断后有单次 11.91 mm 净空保护。F144–299 指垫下发不变，F233 步进 0，放置和下放全程未触发 |
| 夹爪碰椅 | 旧 F238 右指先碰椅，新回放该接触消失。仍有 42 帧早期碰桌、机械关节限位微小越界 | 未到椅面 |
| 椅面承重后开爪 | F257–259 夹持中实测椅面冲量 **0.04612／0.08416／0.04288 N·s**，均超过同帧门值。F259 授权，F269 实测开爪清离 | 无承重、无开爪 |
| 独立放稳 | F269–273 连续完整支撑 **83/250 子步，0.332 s**。F274 开始中断，F275 双指重新接触，单指下发开口从 F270 的 28.59 mm 降到 F275 的 21.92 mm。独立窗口末位姿对落点 XY 相差 16.78 mm、姿态 20.05°，未满足 1 秒和姿态判据 | 未执行 |

修订将放置状态绑定实际底盘到位和驻停，并保持连续下放解。合法下放时的目标荷载继续参与开爪门控。已阻断的路径保持禁放。原故障接缝和碰椅在同一配置对照中消失，后续的放稳断点移到开爪后。末段开口跟随旧命令回闭，腕部还未退出物体邻域。下一次应把承重开爪、撤离期间保持张开、再次明确接触才闭合接成连续状态。

A/B 的源帧 F0–103 实测盒姿、指垫、底盘、关节下发和双指接触子步计数逐元素相同。后续只比同源参考行 F104–142，B 在桌边没有共同的横向搬运进度，无法比较两版完整搬运和放置。视频黑线是冻结 Stage 0，红线是物理实测指垫，B 从 F143 显示阻断。两版各三路 MP4 逐帧解码得到 300 帧、15 fps。两版均未通过完整阶段验收，五样本回归未启动。

- **A**。[左原片右四视图](../../archive/test-runs/stage2/carry-456-controller-only-A.12b38cbc/physics/source_and_sim.mp4) · [逐帧回读](../../archive/test-runs/stage2/carry-456-controller-only-A.12b38cbc/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/carry-456-controller-only-A.12b38cbc/physics/verdict.json) · [物理和输入](../../archive/test-runs/stage2/carry-456-controller-only-A.12b38cbc/run.json) · [渲染命令](../../archive/test-runs/stage2/carry-456-controller-only-A.12b38cbc/physics/render.json)
- **B**。[左原片右四视图](../../archive/test-runs/stage2/carry-456-controller-only-B.12b38cbc/physics/source_and_sim.mp4) · [逐帧回读](../../archive/test-runs/stage2/carry-456-controller-only-B.12b38cbc/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/carry-456-controller-only-B.12b38cbc/physics/verdict.json) · [物理和输入](../../archive/test-runs/stage2/carry-456-controller-only-B.12b38cbc/run.json) · [渲染命令](../../archive/test-runs/stage2/carry-456-controller-only-B.12b38cbc/physics/render.json)

[300 帧共同阶段和同源行对照](../../archive/test-runs/stage2/carry-456-controller-only-ab.12b38cbc.csv)



**F120–150 恢复候选实测。** 保持同一米制盒网格和原有时序，用六个同帧物体掩膜拟合一个共享刚体变换，另外五帧独立评分。受预算限制的三种起始方向中，训练最优候选的五帧平均轮廓 IoU 从 **0.388 到 0.434**，三组拟合旋转两两相差 **110–157°**。有轻微回投改善，但姿态无法唯一确定。没有把这个候选写入最终 pair，也没有抬高或重画路径。可靠动态深度和跨帧姿态歧义仍是 B 的输入问题。 [六个拟合帧与五个留出帧的同帧证据](/cto_studio/linzhengan/mano_ws/AGILE/test/runs/stage2/recovery456_hull_20261127_b41e2c/summary.json)

## Stage 0 补帧、平滑和正确输入对照

已确认 Chairbottle 的 F209→210 在原包为 42.22 mm，旧冻结后变成 63.42 mm。旧平滑把 F209 往自由运动段内部拉了约 21.2 mm，F210 为自由段固定端点，紧邻 F211 起的接触保护区。应平滑自由段并让修正值向固定端点平滑减小。逐帧原观测、源帧与交互锚点保留。

短手部缺口用两端原观测，按实际源时间对位置线性插值、对姿态做最短弧 SLERP，再在自由段做轻量平滑。补帧审计字段为 `stage0_gap_interpolated`，原 `hand_observed` 保持。只处理有双端、同物体且不跨保护窗的缺口，最大两端间隔默认沿用共享平滑窗 0.4 s。较长缺口或两端缺失仍按原有证据处理。夹爪开合、物体独立轨迹和底盘参考继续用原字段，物体转场的米制注册另验。

**源帧与执行采样。** 如果两端轨迹可靠，只是相邻采样跨度大，可以在执行时间轴插入间点，同时按实际关节、底盘和腕部速度需要延长该段，用浮点源时标关联原帧。单纯在相同总时长内多插点，不能降低原动作的实际速度。普通运动段检查黑线到处理参考、参考到下发、下发到仿真实测的位置和姿态误差；按相同动作进度比较。接触窗另查夹持面几何、实际开口、双指接触和支撑力。50 mm 接缝与物理 50 mm 离台是两个独立检查。


同一共享配置重跑了五份 Stage 0，冻结旧资产保持原样。表中的数值是源帧相邻指垫目标步进，属于轨迹诊断。

| 样本 | 旧→新最大平移步进 | 其他结果 |
| --- | ---: | --- |
| 456 | 49.52→49.52 mm | 保护窗照常保留，F126–130 有姿态异常，需先查轴与同帧观测 |
| ep4 | 51.13→52.40 mm | 短缺口 F534–538 已按两端观测补齐；另有未解决的平移和姿态步进 |
| HOT3D | 66.47→42.71 mm | F120/121 的姿态步进仍超该阶段的报告阈值 |
| HOI4D | 31.41→31.41 mm | 保护区覆盖全段，轨迹保持原样 |
| Chairbottle | 63.42→45.75 mm | 固定端点保持原位，全段最大姿态步进 16.29°。平移步进 P95 从 18.89 到 19.10 mm，改善集中在最大跳步 |

[五份冻结和逐帧产物](../../archive/test-runs/stage0/short-gap-20261127)


Chairbottle 新 Stage 0 四视图与腕视角逐帧核对均为 592 帧。用当前同一右臂求解入口复算旧新冻结轨迹，给定底盘下，位置误差中位数 4.67→3.96 mm，P95 219.94→237.28 mm，姿态 P95 42.53→42.52°。F203–214 的位置 P95 114.75→114.56 mm。全段 577/592 行指垫目标逐元素相同，新的最大误差出现在未改目标的 F566–569。这里同时受逐帧 IK 初值和站位可达性影响。平滑接缝已修，后半段的跟随仍须用全身 IK 和实测控制回读验证。 [新 Stage 0 四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/render/stage0_replay.mp4) · [旧冻结同入口 FK](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/fk-old/reachability_record.json) · [新冻结同入口 FK](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/fk-new/reachability_record.json) · [五条独立测试报告](../../archive/test-runs/stage0/short-gap-20261127/stage0_verification.json)

**正确输入的场景执行对照。** 冻结原输入、正确模型与支撑碰撞，先把完整物理正例单独跑通，用以验证仿真、控制器和撤离。随后只替换被测的重建观测或 retarget，用同一执行入口量偏差，定位是输入、Stage 0 的平滑、Stage 1 的局部交互，还是 Stage 2 的执行出错。旧版 456 与带长尾的 ep4 提供物理对照。正式冻结轨迹先走 `pipeline/agent3/stage0/stage0_freeze.py`，再经 `pipeline/video_to_r1.py --handoff-stage0 <冻结轨迹>` 接 Stage 1。当前公共视频入口直接导出原始 Stage 0 时仍需显式执行这一步。


### 正确输入与保持开爪的实际物理复验

隔离对照继续用 456 冻结 pair `0f6b29f4…cb88bb`、相同网格和支撑碰撞、`330a087f…b937` 配置。A、B 同一 runner `2ab1a84f…b51cac25` 和同一探针参数，离台／在途门实际读回 50/40 mm。保持开口在实际授权开爪时锁存。撤离后的再次闭合需要 manifest 内单独标注的可信抓取／重抓窗、同物体、同支撑和底盘已停稳。456 旧包没有这样的新窗，本次验证的是旧尾段不得回闭。

- **A 确认物理支撑。** F259 承重授权，F269 实测开爪并清离。F269–299 的 517 个物理子步均由椅面独立支撑，约 2.068 s。其中首 250 子步无夹爪接触、无重抓、无机器人碰椅，物体位置包络 0.0018 mm。同一每指开口下发 26.27 mm 保持到结束，上一版 F275 的回夹消失。腕部开爪后最大只动 4.65 mm，指垫到物体中心约 34.83→31.84 mm，当前证明的是物理脱离接触后的独立支撑。完整主动撤腕还缺空间拉开，末态相对冻结目标旋转误差 20.05°，前段有 42 帧碰桌及微小机械限位越界。
- **B 保持负例。** 冻结参考于 F143 触发 40 mm 门，未下放、释放或开爪，仅有一次边界保护。两者后半程没有共同的实际横向搬运进度，使用同源帧查看分歧，不用 B 支撑为空当作跟随指标对照。

[A 物理读回与放稳](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/verdict.json) · [A 物理命令](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/run.json) · [B 阻断读回](../../archive/test-runs/stage2/carry-456-release-latch-B.2ab1a84f/physics/verdict.json) · [B 物理命令](../../archive/test-runs/stage2/carry-456-release-latch-B.2ab1a84f/run.json)


两版源帧 F0–103 的实际盒姿、指垫、底盘、关节下发和双指接触相同，探针 trace 同一 SHA `8a123817…5596f`。六个新视频逐帧解码均为 300 帧、15 fps。黑线使用本次 pair 已绑定的原 Stage 0，红线为物理实际指垫，B 从 F143 标明阻断。 [A 左原片右四视图](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/source_and_sim.mp4) · [B 左原片右四视图](../../archive/test-runs/stage2/carry-456-release-latch-B.2ab1a84f/physics/source_and_sim.mp4) · [A/B 同进度、同源行及阻断 CSV](../../archive/test-runs/stage2/carry-456-release-latch-ab.2ab1a84f.csv)

此处完成了固定真实场景下的开爪和独立支撑验证。完整视频路径跟随、非任务碰撞、显式撤腕和落姿仍待达标，联合五条回归未启动。


## 平滑、求解与物理跟随分层对照

Stage 0 平滑作用在冻结前的 `T_world_pad` 指垫位置和姿态，并按源时间插补可证实的短缺口。Chairbottle 本轮源轨迹到新冻结指垫目标的平移修正峰值 9.75 mm，底盘和物体轨迹逐元素未变。在 F566–569，目标、平滑修正（0 mm）和底盘参考均不变，目标指垫高度约 0.358 m、目标与给定底盘的 XY 距离约 0.616 m，已有的右臂试算误差约 257 mm。约 237 mm 的全段 P95 量的是给定底盘参考下目标到 IK 正运动学的误差。它发生在物理下发之前，旧试算的底盘是按源帧给定的路径（XY 总净移约 2.124 m），所以还须另做真正固定底盘与联合求解的对照。 [相同入口的 Chairbottle FK](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/fk-new/reachability_record.json)


Stage 2 另有一层按求解后的底盘 XY 和关节计划做平滑的选项。456 A 的固定配置已开启该选项，verdict 记录 149 个处理行；计划会做 FK 检查，持物状态切换后的下发还会执行连续跟随、限速或按实测重解。该计数不能解读为最终下发每行都采用平滑结果。末端目标的平滑、关节命令的平滑、改变执行时长是三个独立动作。 [指垫平滑的位置](../../scripts/stage0_freeze.py#L95) · [Stage 2 计划平滑](../../examples/r1_multicontact/replay_multicontact.py#L674)

456 旧 A 的位置误差分层实测如下。均为同源行的位置 P95，四列各自计算，数值不相加。阶段切换和几何碰撞仍单独判定。

| 456 A 区间 | Stage 0 黑线→Stage 1 pair | Stage 1 pair→最终下发 FK | 最终下发 FK→实测红线 | 黑→红 |
| --- | ---: | ---: | ---: | ---: |
| F48–89 近桌区间 | 355.39 mm | 9.36 mm | 23.17 mm | 349.70 mm |
| F104–212 实际持物通行 | 1001.14 mm | 367.17 mm | 3.85 mm | 760.69 mm |
| F213–268 停稳及下放 | 99.75 mm | 345.52 mm | 6.28 mm | 345.44 mm |
| F269–299 开爪保持 | 0.00 mm | 456.58 mm | 0.78 mm | 456.69 mm |

这份 A 物理对照使用修订过的抓放参考和端点插值携物。F104–212 规划 FK 对当时 pair 的位置和姿态 P95 分别约 0.19 mm、0.22°，实际下发与计划求解后的参考有明显分化。实测对下发的姿态 P95 为 0.61°。即使忽略时间，把每个搬运行的红点和整条黑线的任意已采样黑点取最近距离，P95 仍为 328.05 mm。这项几何诊断说明仅改变进度无法解释旧 A 的黑红差距。源黑线与红线的大差距包含 Stage 1 或执行阶段主动换目标，而实测跟随下发的差距要单列。Chairbottle 预定对照保持同一 Stage 0 目标：若换全身 IK 后目标到下发误差降，检查站位与连续求解；若下发已接近目标而实测仍滞后，核对速度约束和局部延时。原片回投、物体深度可信度与接触窗几何另有独立验收。 [456 A 物理与输入清单](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/run.json) · [原逐帧物理轨迹](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/multicontact_trace.npz)


**456 A 落姿的角差来源。** 用锁存的实测抓姿从下发指垫 FK 反推盒子目标。F267 尚持物时，物体实测相对原目标姿态约 3.05°，下发反推结果约 3.01°。F269 开爪后物体相对目标转到 20.05°，同期指垫实测对下发旋转误差约 0.29°。接触后的盒子着座轴接近世界竖直。相对目标旋转约为世界旋转向量 (−1.41,19.82,2.65)°。在原目标和实际落点各取 3×3 个椅面网格射线，实际承重面 z 约 0.5782 m，测得局部法向倾斜仅 0.12–0.50°。旧原目标的着座轴约倾 20°，与近水平的承重面不一致。修正候选应分开登记原目标与可承重姿态，沿椅面法向建立落座几何并保留有依据的平面朝向，然后分别报对两种参考的角误差。 [冻结场景碰撞定义](../../examples/r1_multicontact/runs/five-case-review/round13/456/pair/geometry.json) · [开爪前后实测](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/multicontact_trace.npz)


**456 A 进爪碰桌的来源。** 对旧 trace 的实际与下发关节分别做碰撞模型 FK，在各右指和相机碰撞顶点的 XY 对实际桌网格求交。F48、F52、F60 的右指 2 下发最低间隙约 **−2.43、−22.03、−33.46 mm**，实测约 **−0.03、−0.06、−0.06 mm**。F52 相机下发低点约 −0.47 mm。F75 两指实际已在桌面附近，下发仍低约 1.57/2.21 mm。说明驱动在请求会穿入支撑的姿态，PhysX 接触将实测挡住。应先约束抓前进爪的扫掠几何，同时保留实际可用的夹持面与闭合条件。 [原物理碰撞连杆明细](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/support_collision_links.json)

### 456 A 同一场景的进爪、落座与撤腕复验

同一冻结 pair `0f6b29f4…cb88bb`、配置 `330a087f…b937`、碰撞几何和端点搬运方式。候选代码 `b5c97d67…1b51606`，用实际支撑几何修正进爪指垫净空，落座对准场景网格的承重面，F269 实测清离后以实际腕姿连续接回撤离动作。两个选项在同一次接触探针中关闭。两次探针的实际指垫、物体、底盘、关节下发与双指接触数组逐元素一致。最终物理各为 300 源帧、250 Hz、20 s。 [输入与代码哈希](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/inputs.sha256) · [复现物理](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/run.sh) · [复现渲染](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/render.sh)

| 物理读回 | 原 A | 新 A |
| --- | ---: | ---: |
| 机器人碰支撑 | 42 帧 | 0 帧 |
| 峰值离台净空 | 53.03 mm | 52.48 mm |
| 50/40 mm 离台／在途门 | 50／40 mm | 50／40 mm |
| 承重授权、实测开始开爪、清离 | F259／F269／F269 | F267／F268／F269 |
| F269–299 独立支撑 | 517/517 子步，2.068 s | 517/517 子步，2.068 s |
| 撤离段腕点到盒中心距离 | 34.83→31.84 mm | 37.42→171.04 mm |
| 末态对冻结旧盒姿 | 20.05° | 20.13° |
| 末态对椅面几何目标 | — | 2.10°，XY 14.15 mm |

新 A 前段指垫净空修正作用于 51 行，最高 53.71 mm，按同一探针的桌面、指形和实测接触推导。未抬升场景或更改对象初始位姿。F269 后实测腕点净撤出 136.34 mm、路径长度 145.92 mm，张开保持到 F299，无回夹或机器人碰椅，独立支撑首秒位置包络 0.00168 mm。在途 F106–213 净空最小 47.83 mm，抓姿相对滑移峰值 0.0138 mm／0.0232°。撤腕重基准目标到实际指垫位置和姿态 P95 为 6.44 mm／1.05°。椅面约束给出的目标比旧目标旋转 19.99°。2.10° 衡量可承重落姿，原始 20.13° 保留为源参考误差。详细准入和碰撞由同次实测 trace 判定。 [原 A 读回](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/verdict.json) · [新 A 读回](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/physics/verdict.json) · [新 A 物理 trace](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/physics/multicontact_trace.npz)

新 A 的严格全链验收仍未通过。F66 右臂第 5 关节下发 −1.657928533 rad，仍在原限位内。实测 −1.658100367 rad，低于 −1.6581 rad 的下限约 0.000021°，按原判据记录失败。新 A 的搬运仍沿已验证的端点物理对照路径。F104–212 的下发到实测位置 P95 仅 4.12 mm，黑线到红线却为 778.76 mm。保留两种误差说明当前执行了不同路径。真实盒子源轨迹与旧倾斜目标的保真问题尚在。456 B 不补造缺证据的盒姿，本轮没有继续 B 或联合五条。 [456 原 A 左原片右四视图](../../archive/test-runs/stage2/carry-456-release-latch-A.2ab1a84f/physics/source_and_sim.mp4) · [456 新 A 左原片右四视图](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/physics/source_and_sim.mp4) · [456 新 A 独立右腕](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/physics/robot_fpv.mp4) · [456 同源帧及实际阶段进度 CSV](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/same_source_progress.csv)

### Chairbottle 新 Stage 0 · 固定底盘和连续全身 IK

两版在 SAPIEN 各回放 592 源帧和 9,866 个物理子步，15 fps，仿真时间 39.464 s。共用同一冻结 Stage 0 指垫、瓶姿、场景、开口和源帧，关闭第二遍关节平滑以隔离底盘方案。A 给定第一帧站位。B 用同一 Stage 0 的底盘路径作参考，在 XY 2 cm 与偏航 5°范围内联合求解。A 与 B 使用同一固定版 runner。两版均为空交互窗的跟随诊断，未验证抓放。 [输入清单](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/ab_setup.json) · [执行代码快照](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/runner_snapshot/runner_snapshot.json)

| 同源动作进度，位置／姿态 P95 | A 固定底盘 | B 连续全身 IK |
| --- | ---: | ---: |
| Stage 0 → 计划 FK | 386.00 mm／66.94° | 16.57 mm／8.91° |
| Stage 0 → 最终下发 FK | 727.45 mm／84.13° | 98.14 mm／24.22° |
| 最终下发 FK → 实测 | 17.24 mm／2.34° | 2032.50 mm／4.25° |
| 黑线 Stage 0 → 红线实测 | 725.28 mm／84.07° | 2032.40 mm／24.35° |

A 的底盘下发 XY 最大偏移 0.00025 mm、实测最大漂移 4.59 mm，固定站位的可达范围不足。B 在 F0–93 没有机器人碰支撑，底盘 XY 下发和实测偏差 P95 为 4.80 mm。F94 `base_link` 首碰 `desk_table` 时底盘差从 F93 的 2.2 mm 增到 13.8 mm，F125 达 298.8 mm。B 后续共 498 帧碰支撑、22 帧自碰，底盘末帧离下发 1.50 m。F566–569 的全身 IK 计划只差约 5.22 mm，实测指垫对下发却差约 1.52 m，主要是底盘在错误位置。B 在碰桌之前另有下发的分支接缝。F45 从近场锁定切回跟随时，Stage 0 仅走 0.13 mm、计划 FK 对目标差 16.22 mm，最终命令 FK 单帧却走 188.97 mm，目标到命令差 166.08 mm，实测对命令差 39.84 mm。这里应由实际上一帧状态开始连续回接，确认整段指垫扫掠后再给必要的执行时间。整个对照的仿真实测未通过。主 IK 的障碍球来自闲置左夹爪，该求解调用未消费桌椅碰撞网格来检查底盘扫掠。下一步是带底盘外形的避碰路线上提前到站，保留物体与腕部路径并在可达站位重解。该段换采样密度仍会沿原路径碰桌，因此该比较没有以降速替代路径修正。 [A 物理读回](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/A_fixed/replay/verdict.json) · [B 物理读回](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/B_wbc/replay/verdict.json)

六份 MP4 均已逐帧解码为 592 帧、15 fps。两版按 F0–591 同源行匹配，黑线是冻结 Stage 0 指垫，红线是物理实测指垫。 [A 固定底盘左原片右四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/A_fixed/replay/source_and_sim.mp4) · [B 全身 IK 左原片右四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/B_wbc/replay/source_and_sim.mp4) · [A 右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/A_fixed/replay/robot_fpv.mp4) · [B 右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/B_wbc/replay/robot_fpv.mp4) · [逐帧 A/B CSV](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/ab_per_frame.csv) · [分层指标 JSON](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/ab_metrics.json)

## 先验底盘路径与实测关节回接

移动操作先用源 3D 指垫、物体及支撑接触选各工位的可达 `SE(2)` 站位。以真实桌椅碰撞网格和按世界偏航旋转的 R1 碰撞足迹规划站间路径，逐段检查扫掠、平移和偏航步长。按原动作进度分配这条路径的时间，留实际停稳所需时间。再沿通过预检的底盘路径求腕臂与躯干。局部交互锁住底盘，持物和离台达门后才放行搬运，实测到站停稳才下放或重抓。速度跟随不够时，延长可行路径的局部执行时间并用浮点源帧映射记录进度。每步保存所规划、实际下发与仿真读回三份底盘路点。

### Chairbottle 近场退出隔离物理 A/B

用同一冻结 Stage 0、旧 B 底盘参考、真实场景与 F0–93 源行，在 250 Hz 物理中隔离验证锁定退出。不开选项时，关节、指垫与底盘读回和历史长片前缀逐元素相同。在 `--measured-lock-rejoin` 下从上一帧实测关节暖起，沿下发底盘重解，继续用原机械限位和每帧关节速度限位。加入以已规划的关节姿态为参考的软代价后，消除了仅暖起版 F90–92 的三帧右指与躯干自碰。最终候选前缀支撑碰撞、自碰均为零。

| F45 回接与位置误差 | 旧下发 | 实测关节暖起并带姿态代价 |
| --- | ---: | ---: |
| 腕点最终命令步进 | 188.97 mm | 6.38 mm |
| Stage 0 到最终下发 FK | 166.08 mm | 79.05 mm |
| 最终下发 FK 到实测 | 39.84 mm | 4.58 mm |
| Stage 0 到实测 | 132.29 mm | 80.50 mm |

局部回接的跳变已受控，F45 仍有约 80.5 mm 的源跟随误差，连续回接之后仍需解决工位站姿与接近目标的可达关系。这是同输入等时 A/B 前缀，未跨入旧路线 F94 的碰桌区，也未验抓放。视频黑线是同一冻结指垫目标，红线是 SAPIEN 实测，各文件均解码为 94 帧、15 fps。 [改前左原片右四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-posture.jHAUmYOb/render/before/source_and_sim.mp4) · [改后左原片右四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-posture.jHAUmYOb/render/after/source_and_sim.mp4) · [改后独立右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-posture.jHAUmYOb/render/after/robot_fpv.mp4) · [前缀 A/B 数值](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-isolation.UZe6uDm4/prefix_ab_metrics.json) · [姿态代价复验](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-posture.jHAUmYOb/rejoin_metrics.json) · [复现命令](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-posture.jHAUmYOb/run.sh)

### Chairbottle 预规划底盘的全段物理验证

用源场景的桌、木椅和白椅 PhysX 网格，以及 R1 底盘、轮和转向模块碰撞体的实际尺寸，得到桌→木椅 0.898 m、木椅→白椅 1.439 m 的底盘路径。在世界 SE(2) 中以 2 mm 平移和 1° 转角间距预检足迹，两段各自最小投影净空 18.98／17.49 mm。通过 A* 并做可见线段缩短，按同一源片的底盘参考弧长为路线节点排时间。下发参考每轴最大 12.78 mm、偏航每行最大 3°，木椅 F146–228、白椅 F565–591 使用固定站位。保留 Stage 0 的腕点、瓶姿、夹爪开口、手侧和源时钟，采用同样的半速物理取样。当前公共执行器的持位门仍会延迟部分底盘命令，最大参考到实际下发偏差 37.60 mm。 [足迹规划预检](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/route_preflight.json) · [逐帧规划底盘](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/planned_world_se2.csv) · [定时与原行](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/timing.json) · [输入哈希](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/inputs.sha256) · [物理](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/run.sh) · [渲染](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/render.sh)

| 同源 592 帧，P95 或末态 | 旧全身 IK | 预规划底盘及实测关节回接 |
| --- | ---: | ---: |
| Stage 0 → 计划 FK 位置／姿态 | 16.57 mm／8.91° | 117.17 mm／44.15° |
| Stage 0 → 最终下发 FK 位置／姿态 | 98.14 mm／24.22° | 328.29 mm／63.15° |
| 最终下发 FK → 实测位置／姿态 | 2032.50 mm／4.25° | 22.43 mm／3.45° |
| Stage 0 黑线 → 实测红线位置／姿态 | 2032.40 mm／24.35° | 328.95 mm／63.05° |
| 底盘下发到实测 XY | 2023.05 mm | 3.45 mm |
| 底盘末帧 XY 下发到实测 | 1497.45 mm | 1.86 mm |
| 机器人碰支撑／自碰 | 498／22 帧 | 0／11 帧 |

250 Hz 回读保持两道实际净空门 50/40 mm。底盘几何绕行在本次全段通过了实际家具碰撞检查。木椅 F150–168 底盘实际误差小于 2 mm，连续回读的窗口漂移约 0.05 mm，然而 `station_ready` 内优化器相邻下发约 0.03–0.06 µrad 的偏航变化大于其绝对浮点等值检查，停稳标志仍是假。木椅重抓窗 7/7 行读回底盘停稳，腕点目标到下发位置 P95 仍是约 165 mm。白椅实际到站虽准，物体未在夹爪中，无法验承重开爪。

本轮仍无双指持物、离台、承重释放，原有躯干与机械限位均有越界。自碰发生在右指与躯干，集中于 F182–184、F207–214。全段腕部偏差以可达性、姿态和执行目标为主。自碰区和 37.60 mm 路由被暂锁的区间分别保留现场证据，未把这些几何或门控问题用降速掩盖。下一步固定站位指令的数值一致性和近场扫掠净空必须一起验，才有条件对安全且确实滞后的子段局部延时。 [旧物理](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/B_wbc/replay/verdict.json) · [新 250 Hz 物理](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/physics/verdict.json) · [新物理原始 trace](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/physics/multicontact_trace.npz) · [旧四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/physics-ab/B_wbc/replay/source_and_sim.mp4) · [新四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/physics/source_and_sim.mp4) · [新右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/physics/robot_fpv.mp4)

**固定站位数值复测。** 同一 pair、配置、路线与 runner，复测只把底盘优化器偏离已规划点的数值范围固定在 1e−9 m／1e−9 rad 内，低于既有站位等值检查，所有物理停稳门及 50/40 mm 不变。木椅 F150–168 的停稳从 0/19 到 19/19，F222–228 维持 7/7，白椅 F570–591 从 13/22 到 22/22。底盘 XY 下发对实测 P95 3.44 mm、末帧 1.87 mm，仍无家具碰撞。完整路线 F45 最终命令腕点步进由旧版 188.97 mm 降到 14.11 mm，下发到实测 3.25 mm。全段的位置 P95 分别为 Stage 0 到计划 117.08 mm、Stage 0 到最终下发 328.39 mm、下发到实测 20.96 mm、黑线到红线 328.79 mm。仍有 12 帧腕臂自碰、双指接触 0 帧，停稳的正例不能视为有效交互的正例。 [复测量化对照](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/precision_comparison.json) · [复测 250 Hz 读回](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/physics/verdict.json) · [复现命令](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/run.sh) · [同源逐帧分层 CSV](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/before_vs_planned_same_source.csv) · [复测左原片右四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/physics/source_and_sim.mp4) · [复测独立右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-station-precision.74lkKupB/physics/robot_fpv.mp4)

**跟随滞后的局部限速复测。** 从停稳复测中选了两段下发已经接近参考、实测仍滞后且无机器人碰撞的区间 F239–240、F582–583。每个入帧的 250 Hz 插值子步加倍，腕点参考、底盘参考、物体、grip 与源行逐元素未变，额外执行时间 0.264 s。四帧最终下发腕点只变动最多 0.022 mm。两段下发到实测误差分别从 37.19／39.05 mm 降到 19.49／3.03 mm，以及从 33.37／30.09 mm 降到 18.03／4.97 mm。全段下发到实测 P95 为 19.93 mm，黑线到红线仍是 329.00 mm。仍有 12 帧自碰、双指持物为零，自碰区未降速。该局部时钟仅用于隔离验证，未写入主配置。视频统一按同源行播放，本次总仿真时长见逐帧时间。 [局部延时对比](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/local_clock_comparison.json) · [三版同源分层 CSV](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/same_source_layered_comparison.csv) · [局部延时四视图](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/physics/source_and_sim.mp4) · [局部延时右腕](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/physics/robot_fpv.mp4) · [复现命令](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/run.sh)

### 456 A 搬运源盒姿证据复核

本轮保留已经验收的末段 A 物理。重新核对了 300 源帧和缓存身份。FoundationPose 每三源帧有一个相机系候选，没有逐帧可信度。首个离台后采样 F105 的缓存网格轮廓 IoU 是 0.580，质心差 9.8 px。历史 RAS 同世界候选的 F105 与 A 的 F103 实测盒姿仍差 411.59 mm／67.29°，且缓存网格与物理固定网格三轴尺寸相差约 1.31 倍。F108 已出现明显独立的同帧投影退化，缓存网格 IoU 0.359、固定网格 0.286，质心差约 47.3 px。F117 的缓存网格 IoU 约 0.024、质心差约 115.5 px。F120 起还有前述动态深度污染与姿态多解。

现有数据不能发布一条可复现的同世界米制 6DoF 搬运参考。冻结 A 从实际椅面承重后撤腕并独立支撑 2.068 s 的既有正例继续保留。本轮未重画或端点插值，未发布新 pair，也未运行缺少源证据的 456 reference carry。 [独立源姿态审计](../../archive/test-runs/stage2/source-pose-audit456.20261127-xhigh/source_pose_audit.json) · [300 源帧证据表](../../archive/test-runs/stage2/source-pose-audit456.20261127-xhigh/source_pose_by_frame.csv) · [保持放稳及撤腕的 A 仿真](../../archive/test-runs/stage2/carry-456-geometry-withdrawal.bohBCp3K/physics/source_and_sim.mp4)

## ep4 公共交接分段验收

保留 `pipeline/video_to_r1.py` 统一入口。排错时每次只从一个边界接入验证过的冻结产物，并为结果写明源帧、对象、坐标和哈希。三个边界可分别复现。

| 边界 | 可独立核对的交付 | ep4 同源证据 |
| --- | --- | --- |
| 注册与腕部重定向 | 源帧、米制世界、左右手观测与掩码、物体和支撑、R1 工具轴、两指目标开口。先核原片回投，再核手与真实碰撞面的相对距离。 | 两个执行 pair 初始瓶姿与碰撞几何相同。F531 零接触版指垫目标低于台面 222 mm，且逐元素来自注册后的原手目标。和历史物理正例的指垫相差 312 mm／179°。历史正例含物体锚定抓姿，不能用作逐帧手部真值。 |
| 接触窗到可执行 pair | 窗绑定对象、抓放角色、源帧与独立证据。单验接近、两指开口和第一抓取机会，再验窗外一致。 | F545 两份的瓶姿相同，历史正例和零接触版的指垫到瓶碰撞表面分别 15.2 mm、340.0 mm。当前走廊来得更晚。F558 指垫接近约 19.7 mm，每指仍开约 47.2 mm。对生成几何以满权重计算的对齐统计，不能替代同帧观测或双指物理证据。 |
| pair 到物理读回 | 独立比较目标、计划 FK、最终下发 FK 和实测。在相同源进度核双指、离台、到站、实际承重、开爪和独立支撑。 | 公共入口的仅 package 运行现会先创建输出目录。旧执行器实测夹起后拒绝同一支撑上的放回事件。修复后按实际持物、离台和恢复承重处理同一支撑，并保留冻结搬运路径。 |

[手和瓶的源记录](../../examples/r1_multicontact/runs/five-case-review/round4/ep4/world_registration.json) · [历史冻结 pair 及命令](../../examples/r1_multicontact/runs/five-case-review/round2/regression-ep4/RUN_COMMANDS.md) · [公共入口回归自检](../../test/pipeline/run_summary_smoke.py) · [旧执行器拒绝同台放回的真回放日志](../../archive/test-runs/stage2/ep4-positive-public.20261127-xhigh/physics.log) · [当前零接触对照的物理 verdict](../../archive/test-runs/stage2/ep4-zero-contact-public.20261127-xhigh/physics/verdict.json)

### 同台抓放修复与释放后隔离

冻结正例 A 用 `package-extended`，pair `3ecd142a…03bd4`。零接触 B 用 `snapshot_r13pair`，pair `2f476c2a…ac755`。场景几何逐字节相同。公共入口按历史参数 `--contact-policy --speed 0.5`，两者 (F531–F840) 同源比较，A 的 17 行物理续跑长尾只用于放稳，左原片停在 F840。历史正例的 0/0 mm 配置只作为兼容复验，未作为 50/40 mm 正式通过计入。

| 试验 | 物理读回 |
| --- | --- |
| 原最新入口 / A | 确认真离台后，错误排除同台释放事件，程序中断。 |
| 允许同台 / A | 312 帧双指、真实离台，开爪仍失败。F825 到落点时瓶仍悬约 11 mm。 |
| 同面落座加实测关节连续重解 / A | 282 帧双指、267 行搬运、0 帧碰支撑，F827 承重授权，F828 实测开爪。首秒仅 246/251 子步是独立支撑，瓶位置跨度 46.68 mm。 |
| 对照使用原撤腕重基准 / A | 实测开爪仍是 F828，首秒 224/251 子步独立支撑，位置跨度 120.72 mm，未通过。 |
| 张爪后固定腕部和底盘驱动目标 / A | 开爪前瓶姿逐元素相同，首秒位置跨度 7.85 mm。F829 检测到 5 个机器人接触物体子步，F837 又有 10 个，固定期仍会与瓶接触。 |
| 沿实测进爪反方向撤离的隔离候选 / A | 物理探针首秒位置跨度 3.79 mm，但独立承重不连续。正式第二遍位置跨度 38.79 mm，未通过，候选未接主流程。 |

真承重释放已重新出现，后处理仍有放稳、撤离与限位问题。现阶段冻结正反例有利于把失夹、场景承重和接触后的撤离分开定位。用户指定在公共交接验证完成后才重测 HOT3D 和 HOI4D，本轮未跑两条，也没有运行 7 号。 [连续重解读回](../../archive/test-runs/stage2/ep4-positive-continuous.20261127-xhigh/physics/verdict.json) · [静止开爪隔离](../../archive/test-runs/stage2/ep4-postrelease-hold.JN3Y8JVR/physics/verdict.json) · [撤离方向隔离](../../archive/test-runs/stage2/ep4-retreat-axis.0avfO8x7/physics/verdict.json) · [连续重解四视图](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/continuous/media/source_and_sim.mp4) · [解析历史冻结 pair 的展示脚本](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/prepare_known_pair_overlay.py)

### 同源 A/B 交付

当前 runner 两侧均以 `--contact-policy --speed 0.5 --evidence-withdrawal-rejoin` 从同一公共入口独立执行并审计。最新版 B 和更早的 B 物理 trace 完全同一 SHA `a30f487c…e7ccc`，因此复用其已验收视图。黑线统一使用 B 的冻结 Stage 0 观测衍生参考，红线为物理实测。A 的冻结 pair 来自历史物体锚定抓姿，和黑线有意分开记录。A 最后 17 行只看物理仿真续跑，左侧停在真实原片的 F840。两版按共同的 F531–840 比较。

| 位置／姿态误差 P95 | 冻结 A | 零接触 B |
| --- | ---: | ---: |
| Stage 0 到 pair | 399.56 mm／175.87° | 220.93 mm／166.45° |
| 计划 FK 对当时求解参考 | 2.34 mm／0.29° | 133.05 mm／11.40° |
| pair 到最终下发 FK | 6.44 mm／0.59° | 205.45 mm／21.31° |
| 最终下发到实测 | 18.73 mm／2.04° | 334.88 mm／31.41° |
| Stage 0 黑线到实测红线 | 403.23 mm／174.93° | 351.88 mm／169.18° |

B 的第一个异常已在 F531 注册手部目标中出现，F532 起部分前段观测行又经 Stage 0 平滑改动，但 F531 本身不由平滑产生。Stage 1 先在 F550 改瓶姿，F551 起改指垫与开口，首个历史抓持窗口已经过去。A 证明冻结抓姿可以恢复起夹和释放。固定开口诊断仍探测到瓶子滚回手指附近，不能把放稳失败统一归因于跟随慢。这个结论应另外验开爪后的手物净空与同一落姿的独立支撑。

[A 四视图](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/withdrawal/media/source_and_sim.mp4) · [B 四视图](../../archive/test-runs/stage2/ep4-zero-contact-public.20261127-xhigh/physics/source_and_sim.mp4) · [A 右腕](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/withdrawal/media/robot_fpv.mp4) · [源手、瓶和 pair 逐帧交接 CSV](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/source_hand_bottle_pair_layers.csv) · [F531–840 同源 CSV](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/same_source_layers.csv) · [放稳续跑 CSV](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/settle_tail_only.csv) · [最新版 B 物理和命令](../../archive/test-runs/stage2/ep4-negative-current.MU8GRgrd/run.sh) · [视频解码检查](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/decoded_video_check.json)

## 报告入口

- [当前失败说明与精简交付](round16_and_resources.md#五样本为什么失败) · [磁盘占比和运行资源](round16_and_resources.md#磁盘盘点)

- [五样本总报告](../../examples/r1_multicontact/runs/five-case-review/REPORT.md)
- [Round 15 五样本读回](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L71)
- [统一验收表](../workflow/mobile/contract.md#agent-3-统一验收表) · [参数及其生效状态](../data/parameters.md)

每次运行保留各自的 `REPORT.md` 和逐帧产物，五行阶段状态更新到同一个五样本总报告。每行标明当前 run、pair 哈希和首次失败或缺件。

### ep4 实测落姿、开爪清离和手物交接复测

本次冻结 A 的 `3ecd142a…03bd4` pair、物体碰撞体、台面、所有开爪前指令和 250 Hz 时间轴。B 保留原有零接触读回用于交接对照。公共回放在 IK 前运行 `pair_handoff.py`，检查源帧、米制刚体变换、对象和支撑 ID、开口、观测掩码和 pair 身份，另逐帧写出指垫中心到真实凸碰撞面的距离、盒形支撑顶面下的深度和相对重定向位移。几何量用于定位首次失配。双指接触和机器人净空仍由碰撞几何和物理读回验收。审计保留了两份资产的注册凭据。A 缺关联 Stage 0 和原片的 manifest 哈希，B 有完整对应哈希。 [公共检查代码](../../examples/r1_multicontact/pair_handoff.py) · [A/B 交接审计](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/pair-handoff-audit/ep4_handoff_layer_audit.json) · [310 共同源帧的交接逐帧表](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/pair-handoff-audit/ep4_handoff_layers_531_840.csv)

B 的首帧 F531 指垫目标低于台面 222 mm。该帧注册后手目标、Stage 0 和最终 pair 的指垫目标逐元素相等。F532 最终下发和 pair 已差 322 mm。F550 的 pair 到下发 514.52 mm、下发到实测 417.05 mm，也是第一次碰台和实际跟随误差首次超过 100 mm 的帧。B 共 291 帧碰支撑，双指接触为零。冻结 A 的下发到实测全段峰值约 61.37 mm；A 的黑线是相同的观测衍生 Stage 0，A 的 pair 是历史物体锚定目标，二者之间的差值衡量参考轨迹变化。在接触检测与配准未复核前，单纯平滑或调控制器无法恢复 B 的首抓。

冻结 A 的正常回放在 F827 获承重开爪授权，F828 实测清离。此时瓶子实际 XY 速度为 107.4 mm/s、角速 190.0°/s，直立轴偏约 15.2°。第一处开爪后重碰在 F829 第 5 个 4 ms 子步，右夹爪第二根手指 `right_gripper_finger_link2`。同一接触持续第 5–8 个子步，合计冲量约 0.00482 N·s。复测候选按实际瓶体、开口手指、台面碰撞形状和瓶速度比较短程撤离方向，保留底盘及前缀，以前一帧实测关节解连续回接。候选在独立运行目录，未接公共默认流程。 [冻结 A 复现命令](../../archive/test-runs/stage2/ep4-release-telemetry.llRUdMMw/run.sh) · [碰撞逐子步证据](../../archive/test-runs/stage2/ep4-release-telemetry.llRUdMMw/physics/post_release_object_contacts.json) · [避碰撤腕复现命令](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/run.sh) · [撤离间隙候选](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/physics/swept_withdrawal_candidates.jsonl)

**无机器人落姿复测。** 仅加载冻结 A 的 40 g 动态瓶体、真实凸碰撞体、原支撑及地面，使用同一 SAPIEN 接触材质、重力和 250 Hz。放置时的瓶姿完全取自回读，在同一姿态下分别设置零初速和回读的实际速度。实际速度两支均翻倒。下表的三维位置跨度取 1 秒内包络对角线，支持计数取全部 250 子步。

| 起始实测状态 | 初速 | 起始／末态倾角 | 三维位置跨度 | 有台面承重 |
| --- | --- | ---: | ---: | ---: |
| F827 承重授权 | 零 | 3.78°／7.56° | 1.07 mm | 250/250 |
| F827 承重授权 | 实测 | 3.78°／103.11° | 42.58 mm | 250/250 |
| F828 开爪清离 | 零 | 15.19°／103.07° | 43.03 mm | 249/250 |
| F828 开爪清离 | 实测 | 15.19°／102.70° | 67.47 mm | 250/250 |

可见该场景支撑能够承载接近直立且静止的瓶体。F827 开爪授权时实测瓶子 XY 速 188.2 mm/s、角速 251.4°/s，有承重也仍在滚动。F828 清离时的瓶姿连零初速对照都不能自持直立。下一次公共改动应在瓶的预期支撑面坐实后检查瓶姿、线速度和角速度，再逐步卸掉指爪夹力，持续观察瓶底承重和姿态，实际清离后沿可用净空撤腕。验收延续原有位置、时间与碰撞门槛。 [落姿对照复现命令](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/run_landing_alone.sh) · [落姿对照 250 Hz 证据](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/landing_alone_steps.csv) · [落姿对照小结](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/landing_alone_summary.json) · [有机器人的逐帧释放状态](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/release_layers.csv)

| 同一冻结 A 的实测 | 基线 | 几何选向撤腕 |
| --- | ---: | ---: |
| 实测开爪清离 | F828 | F828 |
| 之后手指重新碰瓶的子步 | 4 | 0 |
| 首 1.004 秒独立承重子步 | 246/251 | 250/251 |
| 首 1.004 秒瓶的三维位置跨度 | 46.68 mm | 41.06 mm |
| 机器人碰支撑／自碰帧 | 0／0 | 0／0 |
| 同源 310 帧下发到实测位置／姿态 P95 | 17.61 mm／1.46° | 17.61 mm／1.46° |
| 放稳验收 | FAIL | FAIL |

解除指尖重碰后仍有 41 mm 位移，F833 已翻倒。撤腕解决了指尖重碰，瓶子在清离时的倾角和速度仍让放稳失败。复现沿用历史兼容配置，50/40 mm 正式验收口径未改。两版实测第三段躯干都达到 18.67°，高于 18° 验收值，实测机械关节最小裕量也为 −0.00118°。等 ep4 已有稳定释放证据再运行 HOT3D 和 HOI4D，7 号本轮未运行。 [逐帧分层误差](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/same_source_layers.csv) · [基线四视图](../../archive/test-runs/stage2/ep4-common-comparison.otOAj5Wk/continuous/media/source_and_sim.mp4) · [撤腕四视图](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/comparison_render/media/source_and_sim.mp4) · [撤腕独立右腕](../../archive/test-runs/stage2/ep4-swept-withdrawal.CQWa0Vm8/comparison_render/media/robot_fpv.mp4)

### 50/40 mm 下的连续慢放与平稳开爪

ep4 全部对照复用冻结 A 的 `3ecd142a…03bd4` pair、同一瓶体碰撞、台面以及 250 Hz 动力学。严格基线和候选都从公共 `pipeline/video_to_r1.py` 进入，配置只加入离台 50 mm 和搬运保持 40 mm。候选通过 `--settled-release` 开启，其探针和接近抓取沿用基线。

第一版只增加落座物理子步和逐步卸力，F832 实测线速 1.4 mm/s、角速 2.4°/s，但瓶倾约 13°，未开爪。第二版尝试在已经承重后回正，F839 起右指 2 碰台，共 19 行，未清离。这两组证据决定了第三版把姿态对齐放到落座接触前。第三版按冻结物体路径和实测瓶系抓姿求腕部目标，以碰撞体底面限制下放速度。台面实际承重后逐步减小夹持力，等瓶姿与 250 Hz 速度读回稳定才放行渐进开口。随后以碰撞几何选向撤腕，实测腕部撤出 74.0 mm。整个序列持续推进。两版下发和读回在 F816 的落座接近段首次分开。F819–835 物理子步加倍是本次数据触发的结果，代码没有样本名或固定源帧。总物理时间从 21.820 s 增到 22.956 s，增加 1.136 s。 [第一版逐帧](../../archive/test-runs/stage2/ep4-settled-release.4dbeOlHW/release_same_progress.csv) · [第二版碰台证据](../../archive/test-runs/stage2/ep4-settled-release-v2.03WdVQLi/physics/support_collision_links.json) · [公共回放代码](../../examples/r1_multicontact/replay_multicontact.py) · [撤腕选向代码](../../examples/r1_multicontact/release_clearance.py)

| 同一 ep4 源进度 | 严格基线 | 慢放、落座、卸力、撤腕 |
| --- | ---: | ---: |
| 已确认搬运行数 | 267 | 267 |
| 承重授权／实测开爪清离 | F833／F834 | F832／F835 |
| 清离时瓶身倾角／最终倾角 | 11.70°／102.19° | 3.91°／1.01° |
| 独立承重验收窗口 | 1.000 s，250/250 子步 | 1.068 s，267/267 子步 |
| 验收窗口瓶位置跨度 | 40.257 mm | 0.332 mm |
| 实测碰支撑／自碰 | 0／0 帧 | 0／0 帧 |
| 开爪清离后再次碰瓶 | 0 | 0 |
| 独立放稳 | FAIL | PASS |
| 最终下发到实测腕部位置／姿态 P95 | 17.93 mm／2.04° | 17.61 mm／1.73° |
| pair 到最终下发位置／姿态 P95 | 13.06 mm／0.56° | 36.92 mm／6.79° |

慢放版 F834 已以 0.392 N 指爪力上限安定，瓶线速 0.7 mm/s、轴倾 2.60°，随后渐进开口。清离后直到仿真结束共 401/401 子步均为独立台面承重。两版加载身份和 50/40 门均已核对。慢放版仍有既有的第三段躯干峰值 18.67°、机械关节最小裕量 −0.00118°，故此处 PASS 范围为物理放稳。终端腕部为完成落座和撤离而偏离冻结 pair，具体误差见同进度轨迹分层。黑线用同一冻结 Stage 0，红线是实测，旧 A 中物体系引导 pair 和 Stage 0 之间的关系不变。原片 F531–840，后 17 行只验物理结尾，左侧原片停在 F840。 [同进度位置与姿态误差 CSV](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/same_source_layers.csv) · [读回速度、冲量、开口逐帧 CSV](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/release_same_progress.csv) · [严格基线 verdict](../../archive/test-runs/stage2/ep4-strict-50-40.PMU2eA5w/physics/verdict.json) · [慢放版 verdict](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/physics/verdict.json)

[基线左原片右四视图](../../archive/test-runs/stage2/ep4-strict-50-40.PMU2eA5w/comparison_render/media/source_and_sim.mp4) · [基线右腕](../../archive/test-runs/stage2/ep4-strict-50-40.PMU2eA5w/comparison_render/media/robot_fpv.mp4) · [慢放左原片右四视图](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/comparison_render/media/source_and_sim.mp4) · [慢放右腕](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/comparison_render/media/robot_fpv.mp4) · [慢放复现命令](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/run.sh) · [同次输入哈希](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/input-hashes.txt)

### 同入口回归

ep4 放稳通过后，HOT3D 和 HOI4D 使用同一公共物理入口、同一 runner、`--contact-policy --speed 0.5 --settled-release` 与同一 50/40 mm 配置，从冻结 pair 开始。案例输入有各自的哈希。HOT3D 为既有网格抓姿 B，HOI4D 为既有 269 行 pair，后者仅有两个物体观测锚点。两条只验证已有输入进入同一物理执行链。7 号本轮未运行。

**HOT3D。** F0–149 共 150 行，F40–48 有 9 帧双指接触。双指接触时碰撞体底部未超过支撑面，实际放行搬运 0 行。F0 右腕相机连杆已碰凳面，全片有 50 帧达碰支撑判据。末段慢放和开爪未触发。Stage 0 到 pair 的位置 P95 为 17.03 mm，pair 到下发 999.67 mm，下发到实测 111.88 mm，说明当前执行目标严重偏离 pair。本例未验到抬升和独立放稳。 [四视图](../../archive/test-runs/stage2/hot3d-settled-release-regression.5br6IFDr/comparison_render/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/hot3d-settled-release-regression.5br6IFDr/comparison_render/media/robot_fpv.mp4) · [逐帧误差](../../archive/test-runs/stage2/hot3d-settled-release-regression.5br6IFDr/layers_same_source.csv) · [物理结果](../../archive/test-runs/stage2/hot3d-settled-release-regression.5br6IFDr/regression_readback.json) · [复现命令](../../archive/test-runs/stage2/hot3d-settled-release-regression.5br6IFDr/run.sh)

**HOI4D。** F31–299 共 269 行，首个双指接触在 F97，合计 2 帧，双指接触时碰撞体底部未超过支撑面，实际搬运 0 行。单次碰支撑是 F31 右指 1 碰桌。末段慢放和开爪未触发。Stage 0 到 pair 的位置 P95 为 0 mm，pair 到下发 109.06 mm，下发到实测 13.52 mm，主要偏差出现在执行指令生成。该次冻结 pair 只复现了短时接触。 [四视图](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/comparison_render/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/comparison_render/media/robot_fpv.mp4) · [逐帧误差](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/layers_same_source.csv) · [物理结果](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/regression_readback.json) · [复现命令](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/run.sh)

当前可验收的改动是 ep4 落座、卸力和撤腕。两条回归仍需在抓取、支撑避碰和真实抬升先过门后，才有跨样本的释放验收证据。

### 抓取站位、腕部净空与真实离台回归

保留 ep4 冻结 A、已通过的释放 trace 和原视频。公共入口继续用原 50/40 mm 配置，使用同一个 `--acquire-clearance --settled-release` 配置运行两个冻结 pair。`--acquire-clearance` 是独立开关，ep4 保留历史参数。新逻辑使用抓放状态内的累计开口变化识别闭爪，等固定站位实测驻停才下发闭爪；接触保持通过原双指子步门后，依据实际握持位姿在原站位向上抬，底盘仍须等实际净空通过 50 mm 才放行，运输保持 40 mm。净空来自实际 R1 相机、两指碰撞包络及原支撑碰撞面。姿态在原躯干约束内求解，原站位够不到时使用既有站位范围重新搜索。 [公共回放](../../examples/r1_multicontact/replay_multicontact.py) · [工具净空](../../examples/r1_multicontact/release_clearance.py) · [冻结 ep4 入口与源镜像哈希](../../archive/test-runs/stage2/acquire-continuity.sWb85xkm/ep4-preserved-source.sha256) · [原 50/40 配置](../../archive/test-runs/stage2/ep4-strict-50-40.PMU2eA5w/physics_gates.json)

**HOT3D 原因和物理结果。** 基线 F0 平面底盘实测仅差下发 0.69 mm／0.05°，右腕相机却直接碰凳，随后逐步缩小的开口因没有固定到站事件而卡在 39.42 mm。第一版加了起手净空、实际站位、闭爪和离台，F41 净空超过 50 mm 并开始携物，仍有相机闭爪时碰凳和放置时碰桌。第二版从物体和两处支撑算出抓姿需上移 24.07 mm，固定在物体系，同一配置消除了这些碰撞。第三版的约束站位验证确认 HOT3D 原站位可达，因此保留原站位，物体、腕和各关节回读逐元素等于第二版。

HOT3D 最终 94 帧双指接触，F41 在双指接触下净空超过 50 mm，F42 放行搬运，实际调度 61 行。搬运净空最小 45.44 mm、峰值 60.94 mm，支撑碰撞和自碰均 0。F124 承重授权、F127 清离，固定验收窗内 267/267 子步独立承重、1.068 s 位置跨度 0.000215 mm，直至结束合计 401 子步。整体执行有两个剩余差距。接缝和搬运选自物理路径，pair 到实际下发的全段位置 P95 仍 625.41 mm，下发到实测 P95 10.31 mm。另有关节实测最小裕量 −0.001453°，原机械门仍判 FAIL。 [旧版与最终逐帧对照](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/hot3d/grasp_comparison_frames.csv) · [最终 verdict](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/hot3d/physics/verdict.json) · [同物理轨迹四视图](../../archive/test-runs/stage2/acquire-clearance-v2.w2hyVnpp/hot3d/comparison_render/media/source_and_sim.mp4) · [同物理轨迹右腕](../../archive/test-runs/stage2/acquire-clearance-v2.w2hyVnpp/hot3d/comparison_render/media/robot_fpv.mp4) · [复现命令](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/hot3d/run.sh)

**HOI4D 原 109 mm 的定位。** 基线 F97–98 短暂双指接触后，F99 进入底盘锁定和固定站位重解。当帧 pair 到计划仍 6.3 mm，pair 到真实下发 FK 跳到 124.4 mm，且开口实际卡在 41.06 mm，未收到原 33.19 mm 的闭爪量。前两次公共改动消除了 F31 碰桌并实际下发 33.19 mm，固定站位腕仍高出目标约 140 mm，没有双指接触。F55 读回物体的抓姿做固定站位、累积躯干限位下的独立约束数值求解，原站位残差 64.98 mm，允许范围内搜索到 3.28 mm 的候选，判明需要选站而非只切换跟踪权重。 [数值探针](../../archive/test-runs/stage2/acquire-clearance-v2.w2hyVnpp/hoi4d_station_check.txt) · [原始逐帧](../../archive/test-runs/stage2/hoi4d-settled-release-regression.S5t4THIz/layers_same_source.csv) · [第二版未离台的逐帧读回](../../archive/test-runs/stage2/acquire-clearance-v2.w2hyVnpp/hoi4d/grasp_comparison_frames.csv)

**HOI4D 物理离台复测。** 公共站位选择在 F55 将原站位残差从 69.52 mm／14.87° 降到 8.99 mm／4.65°，选择相对原站位 `[-0.10,+0.20] m`。F60 实测固定到站，F61 首次双指接触，F69 双指持物时底部首次离台超过 50 mm，F70 开始搬运。实际下发搬运 97 行、148 帧双指接触、全程 0 支撑碰撞。第一份通过离台的运行触发了末段慢放，仍停在物体未落座。物体系审计发现相同 `support_id` 跳过了实测抓姿锁定，F75 首次相对滑移大于 10 mm，最大 39.17 mm。启用同一新策略时，同桌上的不同位置也沿实际抓姿搬运。 [离台通过复测逐帧证据](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/hoi4d/grasp_comparison_frames.csv) · [无物体系锚的物理审计](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/hoi4d/physics/contact_replay_audit.json) · [ep4 327 帧 8 个实测数组逐元素相等](../../archive/test-runs/stage2/acquire-station-v3.MeGJrInF/ep4-compat/identity_check.json)

**同桌实测抓姿与净空恢复。** HOI4D 使用 F69 的物体系夹姿进入后续搬运，首段 32 行有实测姿态锚。相对姿态滑移至多 0.13°，位置滑移至多 10.05 mm，低于不锁锚版本实测的 39.17 mm。F101 实际盒底净空 39.916 mm，F102 停底盘。一次按名义锚的恢复只有约 44 mm 实测净空，没有达到重新起运的 50 mm。后续公共恢复逻辑保持底盘锁定，依据实际物体姿态和实际腕姿计算抬升，不用原抓姿预测代替物理净空。分别复用同 pair／50/40 mm／速度下已执行探针的逐字节缓存，新的正向物理回放重新执行。 [名义锚恢复逐帧和净空](../../archive/test-runs/stage2/acquire-live-anchor-v4.Ga18z5QB/hoi4d-cached-probe/grasp_comparison_frames.csv) · [同桌锚物理审计](../../archive/test-runs/stage2/acquire-live-anchor-v4.Ga18z5QB/hoi4d-cached-probe/physics/contact_replay_audit.json) · [探针校验](../../archive/test-runs/stage2/acquire-live-anchor-v4.Ga18z5QB/hoi4d-cached-probe/reused-probe.sha256)

带实测净空恢复的最终代码再次回放 HOT3D。8 项实测和下发数组逐元素等于已解码的视频对应物理版本，仍有 1.068 s／267 子步独立放稳。 [最终代码 HOT3D 身份对照](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/hot3d/identity_check.json)

**最终 HOI4D 实测。** F101 净空 39.916 mm 后停止搬运。用读回的盒底和腕姿重新求解上升，F102–104 净空依次恢复到 42.493、48.342、52.769 mm，F105 才重新放行底盘。实测搬运下发 76 行，盒子净水平位移约 153 mm，全程零机器人支撑碰撞和自碰。F149 开始驻停下放，F166–179 启用慢放。F177 承重授权、F179 实开清离，之后 267/267 子步独立承重，1.068 s 内位置跨度 2.260 mm，物理放稳 PASS。原来 F99 的 pair 到下发从 124.44 mm 降到 34.98 mm，全片 P95 从 109.06 降到 83.86 mm，下发到实测 P95 为 14.87 mm。搬运期间最大相对滑移仍 31.32 mm，第三段躯干峰值仍 20.72°，所以原动作保真和完整躯干门未通过。样本级参数、支撑几何、冻结 pair 与 50/40 mm 验收未改。 [黑红四视图](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/comparison_render/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/comparison_render/media/robot_fpv.mp4) · [逐帧站位、净空和误差](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/grasp_comparison_frames.csv) · [同源分层误差](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/layers_same_source.csv) · [物理判定](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/physics/verdict.json) · [复现命令](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/run.sh)

冻结 ep4 保持原样。HOT3D 和 HOI4D 的物理抓放链均有通过验收的记录，完整同源跟随和硬姿态要求分别留下验收差距。两条最终运行同一公共入口和同一 50/40 mm 配置，沿用之前已运行的各自对应探针。未运行 7 号。

### IK、下发与物理跟随分层排查

公共回放以数值最小二乘逐帧求底盘、躯干和手臂。执行层在 250 Hz 下对子步插值，向 SAPIEN/PhysX 关节驱动写位置及速度目标。手臂的刚度和阻尼为 2400／150，底盘为 35000／3000。接触、底盘驻停、离台和承重读回决定状态切换。 [关节驱动配置](../../examples/r1_multicontact/replay_multicontact.py#L550) · [每子步位置和速度指令](../../examples/r1_multicontact/replay_multicontact.py#L2098) · [全身 IK 求解器](../../scripts/large_range_track.py#L563)

从四份冻结 trace 重建全身规划参考。文件内 `target_pair = inverse(pad) @ reference`，此次无新座面姿态改写，因此由 `scene_supported_reference @ inverse(target_pair)` 恢复 `pad`。阶段内临时回接、净空修正和撤腕目标没有独立保存为姿态序列，直接以实际最终下发的关节和底盘计算出的 FK 作执行边界。旧 verdict 的 `ik_plan_to_command_fk` 实际计算冻结 pair 到最终下发 FK；下表将两者分别列出。P95 各自对逐帧距离计算。 [排查脚本和数据](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/check.py) · [摘要](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/summary.json)

| 样本和区间 | 源参考到内部规划参考 P95 | 内部规划参考到下发 FK P95 | 下发 FK 到实测 P95 |
| --- | ---: | ---: | ---: |
| HOT3D 搬运 F42–102 | 508.39 mm | 1.58 mm | 8.14 mm |
| HOI4D 搬运许可 F70–148 | 68.14 mm | 30.49 mm | 7.11 mm |
| ep4 全 327 物理行，含续跑 | 0.00 mm | 71.75 mm | 17.35 mm |

HOT3D 全段源 pair 到下发 P95 为 625.41 mm。携物开始时，默认端点模式按实测抓姿和落点生成带净空的端点轨迹，并替换后续规划参考。F149 下发到实测只差 1.61 mm，源 pair 到下发差 698.54 mm。物理轨迹执行与原动作同进度对齐有不同验收结果。 [端点参考生成](../../examples/r1_multicontact/contact_replay_policy.py#L60) · [替换后续规划参考](../../examples/r1_multicontact/replay_multicontact.py#L1559) · [HOT3D 逐帧](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/HOT3D-frames.csv)

HOI4D 旧版 F99 首次锁底盘，原参考到 IK 计划残差 6.26 mm，原参考到最终下发 124.44 mm，实际下发到实测也有 80.24 mm 的局部瞬态。当前版 F99 的内部参考相对原参考改了 34.90 mm，内部参考到下发 0.14 mm，下发到实测 7.22 mm。当前全段原参考到下发 P95 83.86 mm。躯干越限集中在启动 F31–44 的 14 帧，F31 第三段下发与实际都是约 20.08°，超 18°。回放全身规划默认允许高残差时尝试躯干姿态放松，首帧直接从计划初始化，此时抓取锁定后的下发姿态约束尚未介入。固定 F31 同一站位和规划目标做独立数值重解，仅 URDF 机械边界时位置残差约 0 mm，硬限定 12°／16°／18° 后 14.41 mm，带规划余量 9°／11°／13° 时 75.33 mm。该单帧局部解说明当前站位下跟随与躯干约束存在实际冲突，需要前置验证接近段。 [HOI4D 逐帧](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/HOI4D-frames.csv) · [旧版逐帧](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/HOI4D-old-frames.csv) · [固定站位限位对照](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/hoi4d-initial-feasibility.json)

ep4 下发累计躯干角未越硬门，F551–552 实测第三段达到 18.32°／18.67°，对应下发约 13°。这是离台切换附近的实际动态偏差，和 HOI4D 初始化越限属于两个位置的故障。两帧有关节单源帧步进达到配置 10° 上限，适合用时间插值和关节加速度作为后续对照。此次查因只读冻结回放，额外运行了 HOI4D 单帧数值 IK。 [ep4 逐帧](../../archive/test-runs/stage2/ik-layer-audit.IsZ4kQFP/ep4-frames.csv)

### 历史对照：起升切换重定时与同源携物路径

2026-11-28 在 dgx56 用三份已冻结的 pair 做前后对照。校验 loaded pair SHA、源帧和源 pad 逐元素一致。保持 250 Hz、50 mm 首次离台和重新放行、40 mm 在途持物净空。下放仍需实际驻站，在途净空通过后才切换；下放中允许为落座而低于 40 mm，开爪仍由实测承重放行。

- `--carry-path source` 以冻结物体轨迹为携物参考，将实测拾取与标定落点接到两端。按实际拾取时的物体系抓姿生成夹爪目标，并用碰撞体底面保证携物净空。原 `endpoint` 仍为默认。 [携物参考](../../examples/r1_multicontact/contact_replay_policy.py#L44) · [下放切换](../../examples/r1_multicontact/replay_multicontact.py#L1594)
- 历史 A/B 曾用 `--consistent-torso` 将累计躯干俯仰包络用于规划、固定站位重解和下发。相关脚本、视频与数值仅说明当时使用的代码与配置。当前复跑从本文顶部的公共入口启动。
- `--smooth-lift` 由双指接触与支撑卸载触发，在搬运放行前开始重定时。以五次时间律同时插值底盘与关节，限制速度、不移动已解位置端点。物理 trace 记录新增的 4 ms 子步。只在确认离台后才开始重定时的对照会漏掉 ep4 F550 过冲，延后开爪的候选也缺少 1 秒余量。最终 ep4 在 F548–553 增加 288 子步，约 1.152 秒，实际搬运仍由原门控授予。 [触发](../../examples/r1_multicontact/replay_multicontact.py#L1398) · [下发子步](../../examples/r1_multicontact/replay_multicontact.py#L2088)

| 样本 | 同源对照 | 物理结果 | 仍待验收 |
| --- | --- | --- | --- |
| HOT3D | 同一搬运 F42–102 内，源 pad 到内部参考 P95 从 508.39 降至 228.12 mm，内部参考到下发从 1.58 增至 22.56 mm，下发到实测从 8.14 增至 22.34 mm | 61 行实际搬运下发，锚点最大滑移 1.03 mm，落点误差 1.76 mm，F128 清离后独立承重 267 子步、1.068 s，位置跨度 0.00032 mm，支撑碰撞零 | 全段源到下发 P95 625.41 → 642.21 mm，F72 实测最小关节余量 −0.003584°，严格关节门未过 |
| HOI4D | 启动 F31–44 躯干越限 14 → 0 帧，第三段峰值 20.72° → 17.92°，整段下发到实测 P95 14.87 → 13.30 mm | 79 行实际搬运下发，F149 净空 42.53 mm，驻站后 F150 开始下放，F179 清离后独立承重 267 子步、1.068 s，位置跨度 0.0030 mm，支撑碰撞零 | 源到下发 P95 83.86 → 94.81 mm，抓姿最大滑移 29.11 mm，落点误差 65.48 mm，F58 实测最小关节余量 −0.000032° |
| EgoExplore ep4 | 上版 F551–552 的实测躯干超限消失，第三段峰值 18.67° → 16.46°，整段下发到实测 P95 17.35 → 13.20 mm | 268 行实际搬运下发，零支撑碰撞和计入门槛的自碰，F840 承重授权、F844 清离，之后独立承重 251 子步、1.004 s，位置跨度 0.103 mm。机械关节与躯干验收均通过 | 规划仍出现被门控锁住的未放行底盘请求。保留冻结放稳版做后续回归 |

`premature_transport_rows` 是被执行门拦住的规划大步请求数，和实际下发位移分开读。三条均完成 SAPIEN 物理抓放及独立支撑验证。整体源轨迹保真度、严格关节门和抓姿滑移仍应按上表分别验收。

| 样本 | 改前四视图／右腕 | 改后四视图／右腕 | 同源逐帧／物理判定 |
| --- | --- | --- | --- |
| HOT3D | [原片与四视图](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/hot3d/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/hot3d/aligned_media/media/robot_fpv.mp4) | [原片与四视图](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hot3d-source-hard/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hot3d-source-hard/aligned_media/media/robot_fpv.mp4) | [逐帧](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hot3d-final/aligned_comparison.csv) · [物理](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hot3d-final/physics/verdict.json) · [渲染身份](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hot3d-final/render_identity.json) |
| HOI4D | [原片与四视图](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/comparison_render/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/acquire-measured-rearm-v5.cWgYJSwF/comparison_render/media/robot_fpv.mp4) | [原片与四视图](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hoi4d-seated-hard/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hoi4d-seated-hard/aligned_media/media/robot_fpv.mp4) | [逐帧](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hoi4d-final/aligned_comparison.csv) · [物理](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hoi4d-final/physics/verdict.json) · [渲染身份](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/hoi4d-final/render_identity.json) |
| ep4 | [原片与四视图](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/comparison_render/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/ep4-settled-release-v3.sIvI8S1q/comparison_render/media/robot_fpv.mp4) | [原片与四视图](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/ep4-unload-envelope/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/ep4-unload-envelope/aligned_media/media/robot_fpv.mp4) | [逐帧](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/ep4-unload-envelope/aligned_comparison.csv) · [物理](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/ep4-unload-envelope/physics/verdict.json) |

视频按同一源帧进度对照。黑线为独立 Stage 0 指垫中心，红线为实际物理指垫中心。右腕视频相机刚性挂在右夹爪。实际播放耗时以 trace 的 `sim_time_s` 为准。

复现从 dgx56 项目根目录运行以下命令。脚本校验代码哈希并创建新输出目录，探针引用同源、同配置和已校验的前次物理 trace。当前命令使用 dgx56 的 `embodiedgen` 环境和本轮 SAPIEN 依赖目录。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
r=archive/test-runs/stage2/ik-continuity.jhXbCma4
bash "$r/reproduce.sh" hot3d-final
bash "$r/reproduce.sh" hoi4d-final
bash "$r/reproduce.sh" ep4-unload-envelope
```

[脚本](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/reproduce.sh) · [代码校验](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/final_code.sha256) · [视频解码校验](../../archive/test-runs/stage2/ik-continuity.jhXbCma4/verified_media.json)

### 先验 3D 无交互跟随，再验接触窗和物理携物

2026-11-28 将 ep4 上一轮通过的 `3ecd142a…` 冻结。已核验源包、真实回读、250 Hz 判定、渲染和代码副本。清离后独立承重 1.004 s，机械关节与躯干门通过。 [冻结副本校验](../../archive/test-runs/stage2/ep4-frozen.0xmNitgh/frozen_copy.sha256) · [物理判定](../../archive/test-runs/stage2/ep4-frozen.0xmNitgh/physics/verdict.json) · [黑红四视图](../../archive/test-runs/stage2/ep4-frozen.0xmNitgh/media/source_and_sim.mp4)

#### Stage 0 · 原手重定向到 R1 的 3D 跟随

用冻结 `T_world_pad`，物体用源 6DoF 轨迹单独做可视回放。机器人只做运动学，没有物理子步。黑色为源手重定向指垫中心，红色为实际 R1 模型的运动学 FK。A 的底盘沿用冻结参考，B 允许底盘与右臂、躯干联合优化。比较同帧目标的完整位置和姿态。HOT3D 手与物体均有 150/150 观测。HOI4D 当前包有 269/269 手观测，只有 2/269 个直接物体位姿锚。

| 样本 | 位置 P95 A → B | 姿态 P95 A → B | B 剩余偏差 |
| --- | ---: | ---: | --- |
| HOT3D 002078 F0–149 | 318.10 → 9.50 mm | 136.78° → 47.03° | B 的最大位置误差 12.86 mm，夹爪朝向仍需重解 |
| HOI4D F31–299 | 641.36 → 2.75 mm | 15.44° → 16.08° | 起手 F31／32 仍为 121.65／78.84 mm |

- **HOT3D** [A 原片加四视图](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-fixed/stage0_replay.mp4) · [A 右腕](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-fixed/stage0_wrist.mp4) · [A 逐帧](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-fixed/stage0_frame_errors.csv) · [B 原片加四视图](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-whole-body/stage0_replay.mp4) · [B 右腕](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-whole-body/stage0_wrist.mp4) · [B 逐帧](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hot3d-whole-body/stage0_frame_errors.csv)
- **HOI4D** [A 原片加四视图](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-fixed/stage0_replay.mp4) · [A 右腕](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-fixed/stage0_wrist.mp4) · [A 逐帧](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-fixed/stage0_frame_errors.csv) · [B 原片加四视图](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-whole-body/stage0_replay.mp4) · [B 右腕](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-whole-body/stage0_wrist.mp4) · [B 逐帧](../../archive/test-runs/stage0/no-contact-world.iYJitDNQ/hoi4d-whole-body/stage0_frame_errors.csv)

冻结 Stage 0 和旧 pair 的原始底盘数值逐元素相同。旧预览把 Stage 0 当世界坐标读取，导致与执行语义相比，HOT3D 朝向差 90°，HOI4D 平移差 465.19 mm 且朝向差 90°。上述结果已按同一执行坐标转换重算。HOT3D 的无元数据旧包按一致的原始底盘和源帧证明可使用旧 pair 约定。阶段内的 A/B 仍显示固定参考底盘下的 IK 会造成明显位置残差。HOT3D 的夹爪朝向和 HOI4D 的首两帧仍需在无交互阶段单独解决。 [运动学入口](../../scripts/stage0_render.py#L254) · [视频解码校验](../../archive/test-runs/stage2/path-following.z3pBTrt6/stage0_world_media_verified.json)

#### Stage 1 · 接触窗、物体身份和目标差分

本轮两条冻结输入均为零登记接触窗，仅验收交接性质。HOI4D 的 manifest 绑定 Stage 0，269 帧手目标、开口和物体逐元素等于冻结输入。HOT3D 的历史自定义物体系抓姿在 manifest 中没有 Stage 0 绑定，指垫位置 P95 差 17.03 mm，姿态 P95 差 1.89°，开口 P95 差 3.04 mm。其物体每帧位置原样传入。HOT3D 归入归档抓姿预览，HOI4D 归入空窗基线。正式 Stage 1 验收需要源片接触证据、接触窗、优化结果及窗外一致性。预览转换 R1 相对底盘坐标时同时处理平移和朝向。

- [HOT3D 交接逐帧](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-stage1/stage1_handoff.csv) · [HOT3D 输入身份](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-stage1/stage1_handoff.json)
- [HOI4D 交接逐帧](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-stage1/stage1_handoff.csv) · [HOI4D 输入身份](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-stage1/stage1_handoff.json)

两个 Stage 1 预览用同一运动学入口。HOI4D 预览与修正后的 Stage 0 B 位置和姿态 P95 同为 2.75 mm／16.08°，符合空窗原样传入。HOT3D 归档抓姿预览的 P95 为 9.50 mm／47.03°。

- [HOT3D 归档预览四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-stage1/kinematic-whole-body/stage1_replay.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-stage1/kinematic-whole-body/stage1_wrist.mp4)
- [HOI4D 空窗四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-stage1/kinematic-whole-body-sourcefix/stage1_replay.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-stage1/kinematic-whole-body-sourcefix/stage1_wrist.mp4)
- [Stage 1 视频解码校验](../../archive/test-runs/stage2/path-following.z3pBTrt6/stage1_media_verified.json)

#### Stage 2 · 同一物体路径的物理 A/B

两条都用同一公共入口、冻结 pair 和 `source` 携物方式。实测抓姿接入原物体轨迹，拾取、避碰高度和落座拼接由物理回放处理。B 把底盘／躯干与支撑几何的净空残差加入全身 IK，按已下发指垫 FK 对物理读回的上一帧滞后局部增加子步，保留路径进度和 250 Hz 物理时钟。两条 A/B 均核验 50 mm 首次离台／重放行、40 mm 在途持物。支撑几何代理只用于规划，物理实际碰撞另读。两条 B 在计划上估计的最小底盘／躯干净空分别为 257.1、201.0 mm，本轮缺乏贴障绕行的对照证据。 [净空几何](../../examples/r1_multicontact/contact_replay_policy.py#L117) · [联合代价](../../scripts/large_range_track.py#L998) · [滞后减速](../../examples/r1_multicontact/replay_multicontact.py#L2133)

| 样本 | 共同携物段分层位置 P95（mm） A → B | 物理夹持／落座 |
| --- | --- | --- |
| HOT3D F42–104 | 原 pair 到计划 228.10 → 228.10，计划到下发 23.03 → 23.51，下发到实测 22.28 → 15.42 | 增加 0.160 s，最大滑移 1.028 → 1.001 mm，零支撑／自碰帧，独立放稳 1.068／1.064 s。最终落点偏差 1.76 → 25.76 mm |
| HOI4D F71–149 | 原 pair 到计划 74.93 → 74.93，计划到下发 0.73 → 0.73，下发到实测 11.60 → 11.60 | 增加 0.008 s，最大滑移 30.56 → 29.76 mm，零支撑／自碰帧。A 清离后首秒跨度 5.71 mm，放稳判据失败，B 独立放稳 1.068 s。最终落点偏差 39.10 → 75.66 mm |

两条 A/B 都通过躯干门，机械关节实测最小裕度仍有微小负值。两版的放置误差一起保留，B 作为试验候选。HOT3D 在两版中的同进度物体绝对位置误差 P95 仍约 203–204 mm。源轨迹几何和实测对象的配准、抓姿接缝及净空修正仍需核对，局部减速主要影响执行误差。

**HOI4D 滑移定位。** 上一轮端点基线以 F70 实测盒系抓姿为固定锚。F71 相对漂移 0.45 mm，F100 约 9.12 mm，F103／104 从 9.96 增到 10.22 mm。F104 双指持续 17/17 子步，盒底净空 55.24 mm，腕部下发到实测 5.11 mm。由此可把首个 10 mm 标记识别为持续夹持中的累积漂移。该事件早于 F150 下放和 F177 承重授权。在新 B，授权 F177 已离指定落点 75.70 mm，清离后终值 75.66 mm。落点偏差在开爪前已经形成。后续分别检查夹持面的抗滑能力和下放给到的盒姿。双指子步提供持续接触的证据，摩擦力仍需单独验证。

| Stage 2 | A 物理视频 | B 物理视频 | 逐帧与复现 |
| --- | --- | --- | --- |
| HOT3D | [黑红四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-A/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-A/aligned_media/media/robot_fpv.mp4) | [黑红四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-B/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-B/aligned_media/media/robot_fpv.mp4) | [分层 CSV](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-B/ab_layers.csv) · [判定](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-B/ab_summary.json) · [A 命令](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-A/run.sh) · [B 命令](../../archive/test-runs/stage2/path-following.z3pBTrt6/hot3d-B/run.sh) |
| HOI4D | [黑红四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-A/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-A/aligned_media/media/robot_fpv.mp4) | [黑红四视图](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-B/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-B/aligned_media/media/robot_fpv.mp4) | [分层 CSV](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-B/ab_layers.csv) · [判定](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-B/ab_summary.json) · [A 命令](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-A/run.sh) · [B 命令](../../archive/test-runs/stage2/path-following.z3pBTrt6/hoi4d-B/run.sh) |

[代码校验](../../archive/test-runs/stage2/path-following.z3pBTrt6/code.sha256) · [物理视频解码](../../archive/test-runs/stage2/path-following.z3pBTrt6/stage2_media_verified.json)

### 同一全身 IK 的朝向和起手修复

2026-11-28 用两份已冻结的手、物体和源帧输入重跑。无交互预览沿用原关节限位、每帧底盘 25 mm、偏航 3° 和关节 10° 步长。两个样本使用相同的完整位姿权重、底盘搜索范围和迭代预算。先沿逆序解姿态，从逆序终点提取源首帧站位和关节种子，再沿原序重解。测试时先看同一策略的前向和反向探针，避免按样本选参数。 [共享求解入口](../../scripts/stage0_render.py#L227) · [共同参数探针](../../archive/test-runs/stage0/pose-continuity.k86do1E4/probe.py)

| Stage 0 | 原联合 IK 的 P95 位置／姿态 | 新版 P95 位置／姿态 | 新版最大位置／姿态 | 判定 |
| --- | ---: | ---: | ---: | --- |
| HOT3D F0–149 | 9.50 mm／47.03° | 0.230 mm／0.076° | 20.309 mm／10.306° | 无交互运动学通过 |
| HOI4D F31–299 | 2.75 mm／16.08° | 0.413 mm／0.175° | 9.829 mm／7.376° | 无交互运动学通过，F31／32 位置误差 0.023／0.014 mm |

两条按项目同源跟随口径校核 P95 ≤30 mm／12°、max ≤60 mm／25°，并核验每行机械与步长上界。渲染黑线是冻结指垫目标，红线是同帧 R1 FK。该门描述无交互可达性。场景碰撞、夹持和承重另在物理回放中验收。

- [HOT3D 黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-final/stage0_replay.mp4) · [独立右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-final/stage0_wrist.mp4) · [逐帧误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-final/stage0_frame_errors.csv) · [启动脚本](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-final/run.sh)
- [HOI4D 黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-final/stage0_replay.mp4) · [独立右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-final/stage0_wrist.mp4) · [逐帧误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-final/stage0_frame_errors.csv) · [启动脚本](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-final/run.sh)

#### Stage 1 · 两条原片的原生 AGILE 窗口

HOT3D 源相机 214-1 先用官方 Fisheye624 标定转为针孔。官方物体轨迹与冻结世界之间的刚体注册残差低于 1 µm，右手官方 MANO 与 AGILE 输入顶点的最大数值差约 0.000064 mm。抓取 F26–36 与落座 F110–120 各优化 6 个源采样帧。原片证据帧分别为 F30／34、F112／116。使用同帧 SAM3 物体掩码，手种子取官方 MANO，HOT3D 这一支没有深度损失。两个原生优化都实际执行了接触损失并导出手、物体、相机结果；合入时将手的物体系变化映回冻结轨迹，物体轨迹全段保留。 [相机标定实现](https://github.com/facebookresearch/hand_tracking_toolkit/blob/main/hand_tracking_toolkit/camera.py) · [原片证据](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-source-review.jpg) · [注册和原生差分](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/world_registration.json)

HOI4D 使用同帧 RGB-D、已有米制 PnP 和 HaWoR，分别优化 F52–60、F170–178，每窗 5 个源采样帧，原片锚为 F56、F174。只在实物分割内比较投影箱体前表面与实测深度。F56 中位绝对误差 9.48 → 5.39 mm，深度像素投影覆盖 90.0%，采用原生物体更新。F174 中位绝对误差 8.61 → 26.39 mm，保留深度更吻合的冻结物体姿态，采用原生的手物相对变化。 [原片证据](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-source-review.jpg) · [逐窗深度和选择证据](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/world_registration.json)

| Stage 1 | 窗外指垫／开口／物体 | 改动帧 | 最大边界单步 | 夹持几何 |
| --- | --- | ---: | ---: | --- |
| HOT3D | 128 帧逐元素一致，四个窗口端点一致 | 18 | 38.79 mm | 14 个全权重帧都未进入夹持轴向带 |
| HOI4D | 251 帧逐元素一致，四个窗口端点一致 | 14 | 21.57 mm | 10 个全权重帧中 9 帧超垂直带，1 帧超横向带 |

两条完成原生窗口交接和窗外一致性验证，夹爪几何验收仍未通过。两组物理回放作为同源失败定位使用。

- **HOT3D** [Stage 1 黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage1-render/stage1_replay.mp4) · [右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage1-render/stage1_wrist.mp4) · [逐帧运动学误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage1-render/stage1_frame_errors.csv) · [窗外差分](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/pair/handoff_frames.csv) · [原生哈希](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/pair/agile_pair_manifest.json)
- **HOI4D** [Stage 1 黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage1-render/stage1_replay.mp4) · [右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage1-render/stage1_wrist.mp4) · [逐帧运动学误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage1-render/stage1_frame_errors.csv) · [窗外差分](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/pair/handoff_frames.csv) · [原生哈希](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/pair/agile_pair_manifest.json)

#### Stage 2 · 新 pair 的 50/40 mm 实际物理回放

HOT3D 确认真正加载 Stage 1 的 `47debf60…d8e199`。5 帧双指持物确认，36 帧碰到支撑，未达到离台门，因此无搬运和释放。位置 P95 在 Stage 0 到 Stage 1 为 11.30 mm，Stage 1 配对目标到最终下发 FK 为 1189.84 mm，命令 FK 到实际为 92.66 mm。新版 Stage 1 无交互运动学的 P95 仍只有 0.20 mm／0.07°。主要偏差出现在执行端规划与下发，另有明确的夹持轴向几何问题。 [黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage2-verified/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage2-verified/aligned_media/media/robot_fpv.mp4) · [逐帧分层误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage2_layers.csv) · [判定](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/stage2-verified/physics/verdict.json) · [加载哈希与门控](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/handoff_verified.json) · [物理复现](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hot3d-agile/run_physics.sh)

HOI4D 确认真正加载 Stage 1 的 `fbdc96b5…774661`。双指持物确认 120 帧，盒底净空最高 86.10 mm，真实离台成立。F182 首次可进入携物时，没有未来有效的目标支撑开口指令。F175 的状态已切换，但原口径找不到达到幅度要求的开口命令。公共执行器在该情况下保持最近安全指令，锁住搬运，完整保存回放。复跑为 0 行搬运、0 次授权开爪、7 帧碰支撑。位置 P95 在 Stage 0 到 Stage 1 为 9.40 mm，Stage 1 到下发 FK 为 169.28 mm，下发 FK 到实测为 18.92 mm。新版 Stage 1 无交互 P95 0.28 mm／0.16°。 [黑红四视图](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage2-verified/aligned_media/media/source_and_sim.mp4) · [右腕](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage2-verified/aligned_media/media/robot_fpv.mp4) · [逐帧分层误差](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage2_layers.csv) · [判定](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/stage2-verified/physics/verdict.json) · [加载哈希与门控](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/handoff_verified.json) · [物理复现](../../archive/test-runs/stage0/pose-continuity.k86do1E4/hoi4d-agile/run_physics.sh)

下一阶段要把原生手物相对姿态转为 R1 可夹持的几何约束，明确发布原片证实的抓取和释放意图。物理层应复用 Stage 0 已验证的起手站位和关节分支，并检查加入碰撞和接触约束后的逐层下发偏差。两条均保留原离台 50 mm 和在途 40 mm 配置并核对实际加载。 [两样本分阶段视频完整性](../../archive/test-runs/stage0/pose-continuity.k86do1E4/media_decoded.json) · [代码指纹](../../archive/test-runs/stage0/pose-continuity.k86do1E4/shared_code.sha256)

### Stage 0 起手、AGILE 夹持与释放意图的物理交接

同一公共入口复跑 HOT3D clip 002078 和 HOI4D 纸盒。上游用原先冻结的观测、轨迹和 AGILE 窗口。Stage 0 的世界系起手站位和关节解作为物理初始化候选，通过 R1 躯干／底盘与场景支撑的净空检查后才直接使用。候选碰支撑时沿 pair 原有站位参考重解，报告记录输入和实际初始化姿态。 [执行包准备](../../scripts/prepare_execution_handoff.py) · [公共物理执行](../../examples/r1_multicontact/replay_multicontact.py) · [复现脚本](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/run.sh)

AGILE 原生姿态决定接近方向和等价夹姿的朝向。用同一规则切物体碰撞网格，找双指相向方向和可容纳的夹爪宽度，保持同一物体系抓持变换。只把修正写入已注册窗口，保留各端点。HOT3D 的 F118 和 HOI4D 的 F175 是两条源片已登记的释放意图，意图有效后还要实测物体已离台、底盘停稳、目标支撑连续承重，才允许慢开。抓取侧用 PhysX 双指法向力和名义重量检查预紧，防止仅凭双指触到就开始抬升。 [HOT3D 事件](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d-events.json) · [HOI4D 事件](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d-events.json) · [50/40 mm 配置](../../archive/test-runs/stage2/ep4-strict-50-40.PMU2eA5w/physics_gates.json)

直接采用运动学种子的第一次复跑中，HOT3D 的躯干在 F0 已碰桌，整段有 145 帧碰支撑。固定夹爪局部 +Z 朝世界 +Z 的几何转换同时让两条的夹爪接近翻转 180°。第二次复跑保留夹取轴的两个等价方向，并用完整旋转差匹配 AGILE。HOT3D 的 Stage 0 到新 pair 姿态 P95 从 178.17° 降为 1.89°，支撑碰撞从 145 帧降到 7 帧。HOT3D 在 F31–37 保持双指接触，F33 已下发抬升，但罐子仍由原支撑承重，实测最大离台仅 0.219 mm。这把问题定位到从双指接触建立有效夹持的阶段。 [第一次回放](../../archive/test-runs/stage2/execution-handoff.JH7NCurQ/hot3d/execution_verified.json) · [第二次回放](../../archive/test-runs/stage2/execution-handoff.Z3RhJy2Z/hot3d/replay/physics/verdict.json)

| 最终复跑 | 起手交接与窗口 | 实测接触与结果 | 位置 P95，Stage 0→pair／pair→下发 FK／下发 FK→实测 |
| --- | --- | --- | ---: |
| HOT3D · F0–149 | Stage 0 原起手躯干／底盘保守净空 −7.90 mm，改由 pair 原站位重解。窗外 128 帧逐元素一致，端点一致，最大接缝 38.79 mm。 | F31–37 双指持物确认 7 帧。峰值取双指法向力较小值为 3.53 N，超过按名义质量估计的 1.64 N，罐子仍在抬升阶段滑失。最大净空 4.58 mm，4 帧支撑碰撞、10 帧自碰。无搬运、无释放。 | 8.57／1094.99／43.63 mm |
| HOI4D · F31–299 | Stage 0 起手净空筛查通过，执行器采用原底盘和投影后关节解。窗外 251 帧逐元素一致，端点一致，最大接缝 18.07 mm。 | 首帧投影后指垫偏 381.18 mm，F56 到抓取分支前底盘仍未停稳。全段双指持物确认 0 帧，最大净空 0.08 mm，无支撑碰撞。无搬运、无释放。 | 4.13／997.53／27.56 mm |

两条都读回离台 50 mm 和在途 40 mm 门值。执行器和渲染对应同一次物理结果。黑线为 Stage 0 冻结指垫轨迹，红线为实际物理指垫轨迹，逐帧表另列最终下发 FK。两条均未达到释放前置条件。释放门独立检查通过，明确的释放意图在三帧连续实测承重后授权，无支撑时继续闭合。真实落座和开爪还没有在本次两个新包上验证。

- **HOT3D** [左原片右黑红四视图](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d/replay/aligned_media/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d/replay/aligned_media/media/robot_fpv.mp4) · [逐帧分层误差](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d/stage2_layers.csv) · [底盘实测、逐帧接触和开爪证据](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d/execution_frames.csv) · [执行判定](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hot3d/execution_verified.json)
- **HOI4D** [左原片右黑红四视图](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/replay/aligned_media/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/replay/aligned_media/media/robot_fpv.mp4) · [逐帧分层误差](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/stage2_layers.csv) · [底盘实测、逐帧接触和开爪证据](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/execution_frames.csv) · [执行判定](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/execution_verified.json)

HOI4D 对同一姿态的离线 FK 检查给出原关节解 0.023 mm、硬包络直接投影 381.184 mm、原站位约束重解 49.366 mm。下一步应把起手验收放在实际执行约束下，确认同一解同时满足指垫任务和场景净空，再连续求解到抓取窗。HOT3D 的双指法向力已超过重量下界，仍沿物体表面滑失，下一步用碰撞网格的实际接触位置、法向和切向滑移筛能承载的相向接触面。两项都用作公共交接验收。 [HOI4D 起手重解数据](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/hoi4d/start_pose_probe.json) · [验证脚本](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/verify_execution.py) · [代码指纹](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/shared_code.sha256)

最终四个 MP4 已整段解码，HOT3D 各 150 帧、HOI4D 各 269 帧，均为 15 fps，右腕无整帧黑屏。 [解码记录](../../archive/test-runs/stage2/execution-handoff.QFlDMslX/media_decoded.json)

### HOT3D 历史抓放正例与 Stage 0＋AGILE 执行包对照

同一条 HOT3D clip 002078，F0–149。在 dgx56 用当前公共入口重新运行两遍 PhysX，每遍重新运行接触探针。A 使用历史能抓放的 pair `97e9a506…b59250`，B 使用冻结 Stage 0＋AGILE 执行包 `54ac6b0b…a13bed`。场景几何文件 SHA256 均为 `cf5d17a3…e1b2`，底盘参考、物体 ID 和支撑 ID 逐帧一致。两遍执行参数相同，半速播放、250 Hz 物理、50 mm 真实离台和 40 mm 在途净空。B 的执行包另含起手种子和对象绑定的原片释放意图。历史正例归档使用哈希一致的旧探针，本次 A 和 B 均重新计算。 [A 复现](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/A-historic-pair/run.sh) · [B 复现](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/B-agile-pair/run.sh) · [输入哈希及差分](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/pair_inputs_diff.json)

| 验收点 | A · 历史 pair | B · Stage 0＋AGILE |
| --- | --- | --- |
| Stage 0 起手与前段 | F0 实测底盘和指垫姿态与 B 一致，F0–24 实测指垫位置最大差 0.34 mm。 | 起手种子与支撑碰撞的预检沿用现有回退，实际初始化与 A 一致。对冻结 Stage 0 的 128 个窗外帧和窗端点逐元素一致。 |
| Stage 1 手物输入 | 历史手轨迹包含窗外修订。A 和 B 最早在 F25 的指垫目标分开，F27 起有开口和物体位姿差。 | B 从原生 AGILE 窗生成 R1 抓姿。联动抓姿、开口、窗内物体位姿及执行元数据都随整包变化。 |
| Stage 2 夹起 | F33 首次双指接触，共 94 帧。F41 物体净空 53.72 mm，确认离台。 | F31–37 共 7 帧双指接触。到 F38 失去双指接触。双指接触期间物体底部仍在支撑高度，整段最大净空 4.58 mm，离台门未过。 |
| 搬运与安全 | F42–102 有 61 帧真实搬运下发，期间最低净空 41.85 mm。F38–41 有 4 帧提前搬运提案，全部被门控拦下，平移下发为零，最大实测帧间漂移 0.016 mm。支撑和自碰均 0 帧。F72 关节读回余量 −0.00358°，严格关节门未过。 | 实际放行搬运 0 帧。4 帧碰支撑、10 帧自碰，实测躯干角超出既有验收范围。 |
| 承重开爪与放稳 | F122–124 三帧承重达标，F124 授权，F127 实测开爪，F128 清离。随后 267/267 物理子步独立承重 **1.068 s**，位置跨度 **0.000321 mm**。 | 已加载原片 F118 释放意图。由于离台门未过，运行未进入有效落座，也未开爪。 |

**最早有明确物理后果的差异在夹紧到抬升之间。** 从 F33 到 F37，A 的指垫升高约 18.7 mm，罐子同步升高约 18.6 mm。B 的指垫升高约 32.5 mm，罐子只升高约 0.3 mm。F35 下发的每指关节开口，A 为 31.13 mm，B 为 33.47 mm。A、B 全片 pair 到下发 FK 位置 P95 分别为 642.21 和 1094.99 mm，下发 FK 到实测分别为 14.72 和 43.63 mm。全片误差同时包含搬运被锁和开爪后保持等执行动作。下一步在同一接触窗独立验证物体系抓姿、接触位置以及闭爪到抬升的衔接。 [逐帧输入差分](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/pair_inputs_diff.csv)

- **A 历史正例** [左原片右黑红四视图](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/A-historic-pair/aligned_media/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/A-historic-pair/aligned_media/media/robot_fpv.mp4) · [逐帧接触与门控](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/A-historic-pair/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/A-historic-pair/physics/verdict.json)
- **B 当前执行包** [左原片右黑红四视图](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/B-agile-pair/aligned_media/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/B-agile-pair/aligned_media/media/robot_fpv.mp4) · [逐帧接触与门控](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/B-agile-pair/physics/contact_replay_frames.csv) · [物理判定](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/B-agile-pair/physics/verdict.json)

视频黑线表示冻结的 Stage 0 指垫中心轨迹，红线表示各版 PhysX 实测指垫中心轨迹。 [同源帧位置、姿态及物理读回](../../archive/test-runs/stage2/hot3d-frozen-ab.xwll5Y2N/same_source_execution_layers.csv)

两版四视图、合成和右腕视频均已整段解码，每个视频 150 帧，15 fps，无黑屏整帧。

### HOT3D 公共入口自动选抓姿与短段物理试抬

公共 R1 入口加 `--auto-grasp`。以注册后的 AGILE 物体系抓姿为中心，用碰撞网格沿进爪轴的厚度和 R1 指垫标定计算前后候选，闭合量取原几何值及由开合余量计算的较紧值。候选用同一套实测停稳、闭爪和试抬，达到原离台门且夹持滑移、碰撞均合格才选中。每次试抬从同一个原始状态开始，成功的夹姿随后用于连续回放。源 pair 与窗外参考继续按原哈希读取。 [公共候选与执行代码](../../examples/r1_multicontact/replay_multicontact.py#L272) · [复现入口](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/run.sh)

HOT3D 试抬先跑原中心抓姿与每指 33.54 mm 的闭合量，夹持滑移 28.48 mm，未离台。第二个候选沿用同一物体系抓姿，每指闭合量 30.92 mm，滑移 1.39 mm，实测离台 52.30 mm，通过后停止试其他候选。第一遍连续回放完成承重开爪与 1.068 s 稳定支撑，但 F88 实际在途净空短时降到 39.41 mm。提前暂停方案造成反复停走和最低 3.01 mm 净空，归档为失败。最终采用接近门槛且持续下降时的小幅高度反馈。补偿量由原离台与在途门的差值计算，保留水平源路径。 [首次试抬及选择](../../archive/test-runs/stage2/hot3d-auto-grasp.9brkYS4h/B-auto-grasp/physics/grasp_selection.json) · [首次连续回放](../../archive/test-runs/stage2/hot3d-auto-grasp.9brkYS4h/B-auto-grasp/physics/verdict.json)

最终复跑加载同一 B pair `54ac6b0b…a13bed`，候选选择复现。F40 净空 52.30 mm，F41 起进入搬运，共 60 帧实际搬运，最低净空 **41.02 mm**。F88 仅触发一次 **5 mm** 高度反馈，跟随滞后在 F44、F78、F79、F83 共增加 **42 个 250 Hz 子步**。无支撑碰撞和机器人自碰，躯干峰值在约定范围内。F71 的机械关节读回仍有 **−0.003529°** 余量，完整硬门验收保留该超限。 [短试抬与选择](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/physics/grasp_selection.json) · [物理原始判定](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/physics/verdict.json) · [提前暂停失败记录](../../archive/test-runs/stage2/hot3d-auto-grasp.qECXkkdH/B-auto-grasp/physics/verdict.json)

F122 实测承重授权，F125 实测开爪并清离。原始判定从清离首帧统计，记录了 F129–130 的接触波动，首窗口只有 255／267 子步完全独立承重。按同一份未改动的 PhysX trace 复核，从 F131 到 F145 有连续 **250／250 子步在目标台面独立承重**，恰好 1.000 s，位置跨度 **0.000215 mm**，期间无重抓或碰支撑。公共验收改为在同一个释放事件内寻找首个连续稳定段，时长、支撑和漂移门槛沿用原标准。 [连续放稳复核](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/independent_rest_audit.json) · [公共验收函数](../../examples/r1_multicontact/contact_replay_policy.py#L117)

最终视频黑线为冻结 Stage 0 指垫中心，红线为实际 PhysX 指垫中心。三段 MP4 均完整解码 150 帧。 [左原片右黑红四视图](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/aligned_media/media/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/aligned_media/media/robot_fpv.mp4) · [逐帧执行、承重与误差](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/auto_grasp_execution_frames.csv) · [逐帧短试抬](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/auto_grasp_trial_frames.csv) · [视频解码记录](../../archive/test-runs/stage2/hot3d-auto-grasp.Zy2v4Whl/B-auto-grasp/media_decoded.json)

### HOI4D 执行起手重解与 HOT3D 回归

Stage 0 候选站位、关节和净空作为全身 IK 的参考。公共执行器在初始化时直接使用执行约束下的首帧解，避免用投影后的 Stage 0 种子再次覆盖已解的底盘与关节。启动读回区分原源轨迹、执行目标、实际命令 FK 和物理测量。两条采用同一自动选抓姿、物理试抬、源轨迹、承重释放和 50／40 mm 配置。 [首帧初始化](../../examples/r1_multicontact/replay_multicontact.py#L1154)

旧 HOI4D 的 F31 首帧关节姿态直接投影后，指垫与原目标差 381.18 mm。新公共探针的执行首帧重新求解后为 5.78 mm／1.53°，身体对支撑保守净空 554.68 mm。首轮完整候选中，多个候选可抬过 50 mm。最接近的候选在离台前由双指收拢及物体就位产生约 5.50 mm 的相对位移，之后物体系抓姿基本恒定。原筛选把这两种位移放在同一阈值里。现在分开记录合拢阶段相对位移和物体脱离支撑后的滑移，前者受每指机构行程约束，后者沿用原 5 mm 并要求持续实测双指。 [首次候选诊断](../../archive/test-runs/stage2/auto-grasp-crosscase.u46ncyyh/hoi4d/physics/grasp_trials/02/verdict.json)

最终通过两条连续物理回放。HOI4D 的起手探针从同输入已执行的新鲜 checkpoint 恢复，校验探针、pair、50／40 mm 配置和播放速度，后续试抬、选择和整段求解均调用公共执行器。HOT3D 在同一最终执行器重跑。两条的冻结输入、静态场景和门值未按样本调整。 [HOI4D 复现](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/run.sh) · [HOT3D 复现](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/run.sh)

| 检查项 | HOI4D · F31–299 | HOT3D · F0–149 |
| --- | --- | --- |
| 起手与跟随 | F31 最终下发约束解对执行目标 **28.52 mm／2.15°**，对冻结源目标 **47.66 mm**，较旧版 381.18 mm 显著下降。实测与下发 FK 的 F31 差 **0.00045 mm**，F31–51 动态跟随 P95 **13.09 mm**。全片下发到实测 P95 位置约 11 mm。 | 主体、底盘、指垫和接触读回与上一次独立执行轨迹逐元素一致。 |
| 自动试抬 | 头两个候选分别卡离台、离台时滑移。选中每指闭合 30.64 mm、沿进爪方向偏移 10.24 mm 的网格候选。桌面就位相对位移 5.50 mm，在每指可用行程 7.88 mm 内。空中滑移 **0.11 mm**，F73 净空 **57.85 mm**。 | 选中原抓姿、每指闭合 30.92 mm，试抬净空 52.30 mm、空中滑移 0.15 mm。 |
| 搬运 | F74 起 77 帧实际搬运，最低实测净空 **57.26 mm**。提前搬运提案的平移下发均为零。 | 60 帧实际搬运，最低 **41.02 mm**。 |
| 落座与开爪 | 首轮下放完仍悬约 4.5 mm，承重门继续闭爪。公共执行器在已停稳、物体投影完全位于目标平面的情况下，以实测盒底间隙继续慢放。F187 起承重，F189 授权，F192 实开，开爪后用原几何避碰撤腕策略，于 F194 确认清离。 | F122 授权，F125 实开和清离。正常落座未走补充慢放分支。 |
| 独立放稳与限位 | F194–207 **251 个连续独立承重子步＝1.004 s**，位置跨度 **0.118 mm**，无支撑碰撞、自碰或重抓。机械关节和躯干门通过。 | F131–145 **250 个独立承重子步＝1.000 s**。完成抓放，保留 F71 关节读回超限 **0.00353°**。 |

HOI4D 的补充慢放根据实测间隙和已有平面支撑几何求目标，开爪仍由物理载荷授权。撤腕在目标支撑实测保持承重、双指夹持结束和实际测到开口之后才开始，撤离清空用整行独立承重确认。 [公共慢放与撤腕代码](../../examples/r1_multicontact/replay_multicontact.py#L2045) · [HOI4D 物理判定](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/verdict.json) · [HOT3D 物理判定](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/verdict.json)

- **HOI4D** [左原片右黑红四视图](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/robot_fpv.mp4) · [逐帧分层跟随及物理读回](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/auto_grasp_execution_frames.csv) · [逐候选试抬](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/grasp_selection.json)
- **HOT3D** [左原片右黑红四视图](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/source_and_sim.mp4) · [独立右腕](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/robot_fpv.mp4) · [逐帧分层跟随及物理读回](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/auto_grasp_execution_frames.csv) · [逐候选试抬](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/grasp_selection.json)

黑线为冻结 Stage 0 指垫中心，红线为实测物理指垫中心。独立核对 HOI4D 251 帧、HOT3D 128 帧窗外与冻结 Stage 0 逐元素一致。最终媒体完整解码为 HOI4D 各 269 帧、HOT3D 各 150 帧，均为 15 fps。

### 公共执行器固定使用躯干软代价

原 HOI4D／HOT3D 的复现沿用了 `--consistent-torso`，这会在求解和下发硬裁躯干。当前公共执行器删除该参数及躯干硬投影分支，主 IK、站位搜索、固定站位抓放和回接统一使用已有软代价。实测按原 `[12,16,18]°` 记录逐轴合规，URDF 机械限位和步长约束继续作用于关节指令，50／40 mm 物理门控继续作用于离台和搬运。历史运行收据保留当时的执行策略。 [规划软代价](../../examples/r1_multicontact/replay_multicontact.py#L701) · [关节下发](../../examples/r1_multicontact/replay_multicontact.py#L2242)

用 U6 相同冻结 pair 和同一个 50／40 mm 配置从公共入口重新计算探针。两个最终 trace 均为 `torso_soft_env=true`、`hard_pitch_project_calls=0`，运行命令已移除旧选项，倾角与摆动权重采用公共默认 2／1。

| 样本 | 实测躯干峰值 | 物理复测 |
| --- | --- | --- |
| HOT3D | 15.88／16.75／22.06° | 61 帧实际搬运，F123 承重授权，F144 实开、F145 清离。余下 0.404 s，片段内未凑足 1 s 放稳。 |
| HOI4D | 20.97／21.40／32.85° | 六个候选都能试抬过 50 mm，但均碰支撑而被拒。最终诊断在候选未通过时锁住搬运和开爪。Physics 进程写完最终 trace／verdict 后以原生信号退出，保留原运行收据。 |

- [HOT3D 运行命令](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hot3d/run.sh) · [最终判定](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hot3d/physics/verdict.json)
- [HOI4D 运行命令](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hoi4d/run.sh) · [最终诊断判定](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hoi4d/physics/verdict.json) · [候选证据](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hoi4d/physics/grasp_selection.json)

HOI4D 的最终 trace 已由独立审计重新读取，审计命令退出 0。 [独立审计](../../archive/test-runs/stage2/torso-soft-retest.qCYhqSlB/hoi4d/independent_audit_final/contact_replay_audit.json)

### Chairbottle 实际移动、相机与起手 IK（2026-11-28）

这段诊断把三层分开核对。Stage 0 给冻结指垫轨迹和源帧。物理 probe 用于估计接触和动作窗口，最终执行只从本次 PhysX 的双指接触、支撑卸载与离台净空授权携物。原有 Chairbottle 无接触窗诊断在 F46 下发第一步 12.83 mm，实测移动 8.04 mm，全段双指、离台和确认搬运均为零。显式接触策略复跑同一类输入时，probe 有接触和离台，最终回放却没有双指，最高净空仅 0.41 mm，仍从 F576 下发了 0.400 m 的底盘运动。两个结果都不算成功抓放。 [最初跟随诊断](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/rejoin-local-clock.eVH8WCjh/physics/verdict.json) · [接触 A 版最终证据](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/baseline/physics/verdict.json)

公共执行器在已发起的抓取尝试中记住当前抓取站位，允许完成向该工位的接近。交互窗走完后，若本轮仍未确认离台，底盘保留该站位。离台门继续读取实测双指、卸载和 50 mm，搬运连续净空读 40 mm。回读记录 `pending_lift_rows` 可区分等待抓取和已确认搬运。 [执行器](../../examples/r1_multicontact/replay_multicontact.py#L1569)

同一冻结 pair、场景、配置和 592 源帧的接触策略 A/B 各完成 9,866 个 250 Hz 子步。A/B 最终回放的双指确认、搬运和释放均为零，最大离台净空均为 0.41 mm。A 仍下发 400 mm 平移，末帧实测离初始位置 387.61 mm，出现 3 帧支撑碰撞。B 下发净平移可忽略，末帧实测距起点 1.52 mm，全段峰值偏离 8.72 mm，无支撑碰撞。B 保留 F21 向抓取工位对准的约 3° 转向，F22 后底盘目标偏航固定。HOT3D 正例重新验证了抓取等待解除。F40 实测离台达门，F41 起确认搬运，F144 测得开口，F145 手爪清离；现有片段只覆盖清离后只有 0.204 秒经审计的连续独立支撑。 [A 最终物理](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/baseline/physics/verdict.json) · [B 最终物理](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/current/physics/verdict.json) · [HOT3D 逐帧回读](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/hot3d-positive/physics/contact_replay_frames.csv)

公共 `compose` 由同源 PhysX trace 直接渲染，四视图的第一视角为 R1 头部 ZED，独立右腕用右侧 RealSense 安装位。挂载和视场采用 GalaxeaManipSim R1 的配置。黑线是冻结 Stage 0 指垫中心，红线是 PhysX 实测指垫中心。测试的 592 帧跟随诊断可在 15 fps 全段解码。 [原片与黑红四视图](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/public/physics/source_and_sim.mp4) · [头部 ZED](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/public/physics/robot_head.mp4) · [右腕](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/public/physics/robot_wrist.mp4) · [复现命令](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/render.sh)。同一接触策略的 [A 原片与四视图](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/baseline/physics/source_and_sim.mp4) · [B 原片与四视图](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/current/physics/source_and_sim.mp4) · [B 头部 ZED](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/current/physics/robot_head.mp4) · [B 右腕](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/current/physics/robot_wrist.mp4)

同源 RAS/VGGT 的 37 个有效关键帧对照显示，F0 原片光轴向下 43.66°，机器人 ZED 仅向下 3.60°。F40 相对 F0，原片偏航 +2.85°，机器人 −12.67°。当前位置没有验证源相机到这套 PhysX 世界的绝对注册，因此比较同向重力坐标下的俯仰以及相对起点的转角。注册通过的样本会导出逐源帧米制 OpenCV 相机到世界位姿和有效标志。头部 ZED 在 URDF 中固定于 `torso_link4`，还不能根据 Chairbottle 的相机结果独立控制头部。 [相机逐帧对照](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/camera_heading.csv) · [B 相机对照](../../archive/test-runs/stage2/chairbottle-false-motion-ab.MAsxo6UL/current/physics/camera_heading.csv) · [VGGT 原始相机位姿](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/vggt_source_cameras.npz) · [注册代码](../../examples/egoexplore/video_to_r1/register_video_observations.py#L112)

现有主 IK 本身已有上一帧解热启动和相邻底盘、关节步长界，PhysX 则使用关节 PD 和逐步被动补偿。Chairbottle F17 切进交互锁时，源目标单步 13.80 mm，最终下发 FK 却跳 198.41 mm，实测指垫跳 156.16 mm。Pink 的固定站位探针用同一目标、R1 URDF、同一初始实测状态并逐帧积分上一步解，F0–45 指垫最大单步 19.61 mm，最大关节单步 5.62°。位置／姿态误差 P95 在本探针为 0.20 mm／0.00°，每帧重置初值的控制组为 37.43 mm／9.06°。探针只验这段运动学，未启用碰撞约束、底盘求解或夹持物理。 [Pink 探针](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/test_pink.py) · [逐帧数据](../../archive/test-runs/stage2/chairbottle-real-fpv.hUaFm5Ds/pink_fixed_station.csv)

### 相机轨迹、第三方入口与搬迁配置（2026-11-28）

相机随公共 `compose` 一起交付。用 `--source-cameras` 传同一原片的 VGGT 或已注册 EgoFound3R 位姿，入口核对原片 SHA-256 和源帧号，输出 `camera_poses.npz` 和 `camera_heading.csv`。Chairbottle 592 行中有 37 行原片相机观测，其余行保留缺失。表中 yaw 都以首个同帧有效观测为起点，pitch 使用各自的重力竖直。头部 ZED 独立保存实测位姿。Chairbottle 原始 VGGT 位姿仍存 RAS 地图单位，绝对位置尚未注册到这个冻结 PhysX pair。物理 A/B 共用冻结输入，相机轨迹在对照中仅进入验收和渲染。 [逐帧相机对照](../../archive/test-runs/stage2/chairbottle-camera-handoff.f0L5ivdr/physics/camera_heading.csv) · [相机加入后的公共合成](../../archive/test-runs/stage2/chairbottle-camera-handoff.f0L5ivdr/physics/source_and_sim.mp4) · [登记代码](../../examples/r1_multicontact/render_multicontact.py#L40)

#### 可换的上游代码

| 组件 | 当前接线和入口 |
| --- | --- |
| ReplicateAnyScene、VGGT-Omega、SAM3、SAM3D-Objects | 先从视频出 `ras_raw.npz`、相机和重力对齐，再由 `mainv3.py` 出场景。迁移配置需要 `RAS_ROOT`、`RAS_PY`、`RAS_MAP_SCRIPT`、`RAS_CHECKPOINT`、`RAS_VLM`。RAS 安装后将 SAM3 和 SAM3D 源码分别暴露为其 `sam3/` 和 `sam-3d-objects/`，模型用 `models/SAM3` 和 `models/SAM3D` 的实际文件。 |
| EgoFound3R | 公共入口调用 `infer_marker_video.py`（`EF3R_ROOT`、`EF3R_PY`），再做同源相机注册，验收通过后落盘米制手和相机序列。 |
| AGILE | `pipeline/agent2/hoi/run_hoi.sh agile` 接已准备的短窗。根目录默认 `third_party/AGILE`，可用 `AGILE_ROOT` 替换。项目内保留通用 runner 和已用的 AGILE 改动补丁。用 `HO3D_MANO_ROOT`／`--mano-path` 和 `DINO_MODEL_PATH` 指向对应资产。产物通过 Stage 1 的接触窗校验后才能写入 pair。 |
| 4D-HOF | `run_hoi.sh 4dhof-init`、`4dhof`、`4dhof-bundle` 保留从手物初始化到推理和导出的实际接口。根目录默认 `third_party/4D-HOF`，可用 `HOF_ROOT` 替换。已用现有 Chairbottle 20 帧推理产物重新导出，生成 `geometry.npz`、`object.glb`。新模型输出仍须走同源帧、物体和抓姿校验才能用于 Stage 1，本次 Pink A/B 直接复用冻结 pair。 |
| R1、SAPIEN 与 Pink | 用 `R1_ASSET_DIR` 指向 `third_party/GalaxeaManipSim/galaxea_sim/assets/r1`，可以脱离原机 `/tmp` 和兄弟目录。PhysX 和 Pink 使用独立 Python 环境以保留已有库版本。 |

[固定提交与取源码入口](../../pipeline/dependencies/sources.tsv) · [AGILE 和 4D-HOF 统一启动器](../../pipeline/agent2/hoi/run_hoi.sh) · [4D-HOF 导出复验](../../archive/test-runs/stage2/hoi-source-transport.0SuzOAKC/prediction_bundle/result.json)

dgx56 的 `external/` 已检出表中八个实际 Git 工作目录。新服务器在项目根执行以下命令即可按提交重建源码，支持给取源码脚本传第二参数作为本地 Git 镜像。AGILE 保留原研究许可；4D-HOF 由原上游拉取，跟随原上游的分发条件。模型权重、MANO 和源数据按各自入口准备。

```bash
for name in GalaxeaManipSim ReplicateAnyScene VGGT-Omega SAM3 SAM3D-Objects EgoFound3R AGILE 4D-HOF; do
  bash pipeline/dependencies/fetch_source.sh "$name"
done
git -C third_party/AGILE apply "$PWD/pipeline/dependencies/agile-local.patch"
export R1_ASSET_DIR="$PWD/third_party/GalaxeaManipSim/galaxea_sim/assets/r1"
```

依赖环境与迁移数据优先带一套冻结 source video、Stage 0、pair／场景资产、共享配置和源码版本。4D-HOF 权重在 dgx56 为约 1.4 GiB。已验证的数字环境分别是 Linux Python 3.10.13／SAPIEN 3.0.0b1／NumPy 1.26.4／SciPy 1.15.3，以及独立 Python 3.12.13／Pink 4.4.0／Pinocchio 4.1.0／DAQP 0.8.7。 [R1 环境锁](../../pipeline/dependencies/requirements-r1-physics.txt) · [Pink 环境锁](../../pipeline/dependencies/requirements-pink-worker.txt)

#### 单卡批量回归

[单卡短测和 RTX A6000 部署](SINGLE_GPU.md)

在项目根目录执行。清单列出已准备好的原片、Stage 0、pair、场景描述和相机轨迹。入口先检查文件与清单登记的 SHA-256，再读取冻结输入并将每个样本的结果写到新批次目录。默认单 worker。扩充样本时复用同一清单结构，用 R1_SUITE_MANIFEST 指向新清单。

```bash
bash pipeline/run_mobile_suite.sh check
CUDA_VISIBLE_DEVICES=0 bash pipeline/run_mobile_suite.sh both
R1_SUITE_MANIFEST=/data/r1/batch.json bash pipeline/run_mobile_suite.sh check
CUDA_VISIBLE_DEVICES=0 R1_SUITE_MANIFEST=/data/r1/batch.json bash pipeline/run_mobile_suite.sh both
```

原片上游的单样本缓存由 [video_to_r1.py](../../pipeline/video_to_r1.py) 管理。复用同一 run 目录可检查阶段输入身份。跨目录可用 --cache-index 和 --register-cache 复用已登记的阶段产物。新视频先逐阶段准备场景、手部、重定向和接触窗，再登记冻结输入。批量回放入口要求清单里的输入已齐备。

#### 配置实测

| 运行内容 | 实测或已知边界 |
| --- | --- |
| 已有 pair 的物理回放 | 先前 456 和 HOT3D 单卡任务实测约 30 MiB GPU 进程显存，最大 RSS 0.43–0.50 GiB。 |
| Chairbottle 592 帧公共合成，黑红四视图＋独立头部＋独立右腕 | dgx56 单张 A100，驱动 535.129.03，0.25 s NVML 采样峰值 1,076 MiB，最大 RSS 2.60 GiB，墙钟 161.31 s。对这类冻结回放及渲染可按单张支持 Vulkan 的卡、至少 4 GiB 空闲显存、8 GiB 系统内存起配。其他型号未实测。 |
| 从原片重新生成所有上游输入 | RAS 历史日志有一次单次申请 30.17 GiB，卡剩余 26.42 GiB 时 OOM。AGILE 高分辨率或高 faces-per-pixel 时也有 40 GB 卡 OOM 记录。可用独占 40 GB 卡作为这套现有运行配置的起点，按模型分阶段安排。EgoFound3R、SAM3D、AGILE 与 4D-HOF 的最低配置还需要在目标机器按模型和分辨率单测。 |

[本轮 Chairbottle 显存采样](../../archive/test-runs/stage2/chairbottle-camera-handoff.f0L5ivdr/compose.resources.json) · [既有资源证据](round16_and_resources.md#独立复跑与资源)

### Luna xhigh · Chairbottle 固定站位 Pink 物理 A/B

A 复用通过身份核验的原固定站位执行轨迹。B 使用隔离的同源 runner，只有实测停稳、正在抓取的行改用 Pink，其他阶段仍调用原链。两版冻结 pair SHA-256 `729d7922…dc968`，共 592 源帧与 9,866 个 250 Hz 子步，同一抓姿、开口、控制器和 50/40 mm 物理净空门。Pink 使用实测世界系底盘姿态，首帧从上一帧实测关节开始，连续帧从上一次 Pink 解开始。限制 URDF 关节和速度，并沿用执行器步长界。从 Pinocchio 输出按 R1 右臂、躯干顺序转回，隔离 Python 3.12 worker 的模块路径。对照接触探针仍用原选择。

| 最终物理回读 | A · 原固定站位 IK | B · Pink |
| --- | ---: | ---: |
| F39 腕点单步 · 下发 FK／实测 | 201.76／171.31 mm | 17.30／15.87 mm |
| F26–41 最大腕点单步 · 下发 FK／实测 | 201.76／171.31 mm | 17.39／17.75 mm |
| F26–41 实测腕点对冻结目标 P95 | 804.16 mm | 7.59 mm |
| 支撑碰撞／机器人自碰帧 | 0／0 | 0／0 |
| 实测双指接触 | 0 帧 | F30 起，562 帧 |
| 实测最大离台净空 | 0.41 mm | 62.33 mm |
| 实测确认搬运 | 0 帧 | F42–88 共 47 帧 |
| 承重释放及独立放稳 | 未发生 | 未发生 |

B 最终调用记录为 F24–41 共 18 行，18 行实测均停稳。原表的 F26–41 为该窗口的对照子段，子段底盘命令位移为零。完整调用段实测平面漂移峰值为 0.085 mm。F41 实测瓶底首次达到 50 mm，F42 开始搬运。F89 的冻结参考瓶底低于 40 mm 搬运净空门，执行器保持上一安全目标。F89 实测净空仍为 57.14 mm。全程仍能从双指回读确认瓶子保持夹持。下一段应核对 F89 的源物体、实际承重面和窗口语义，解决参考路径到下放的过渡。 [逐帧 A/B](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry/physics_ab.csv) · [Pink 调用记录](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry/physics/pink_calls.json) · [B 最终判定](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry/physics/verdict.json) · [B 复现命令](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/run.sh) · [A 相机和黑红四视图](../../archive/test-runs/stage2/chairbottle-camera-handoff.f0L5ivdr/physics/source_and_sim.mp4) · [B 原片与黑红四视图](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry_render_final/physics/source_and_sim.mp4) · [B 独立头部 ZED](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry_render_final/physics/robot_head.mp4) · [B 独立右腕](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry_render_final/physics/robot_wrist.mp4) · [B 同帧相机](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry_render_final/physics/camera_heading.csv)

本次 Pink 隔离 runner 和 worker 随证据保留。仿真主进程实测最大 RSS 约 0.51 GiB，图形合成独测 1.05 GiB 显存。主进程 RSS 采样不包含 Pink 子进程和整机状态。 [物理进程资源采样](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/current_retry/resource_samples.csv) · [Pink worker](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/pink_ik_worker.py)

### 主入口基础版 · 尺度、头部参考和物理回读

一次 Chairbottle 592 帧回归从 Stage 0 连续执行到 Stage 2。用低桌模型的 0.418612 m 支撑面作为源，指定 0.440 m 测试高度，比例 1.051092。复核场景 GLB、支撑和物体碰撞网格的包围盒、手物轨迹平移均同倍缩放，旋转与 R1 执行器开口不变。F30 整个瓶体沿夹爪闭合轴的投影宽 64.64 mm，配置的开口标称为 116.9 mm。0.440 m 是验证用设计输入。真实空间标定仍需实测支撑或物体尺寸。

Stage 0 的 592 帧运动学渲染完成，指垫位置 P95 为 217.14 mm。Stage 1 在该尺度下交出 592 行无优化基线，保留原手、物和夹爪命令。实际物理加载的 pair 为 `54e42e91…`。旧尺度 AGILE 修正不属于这个 pair。

Stage 2 在全身 IK 使用 37 个相机观测及其短间隔插值形成 592 行参考。Chairbottle 仍是相对 yaw／pitch，绝对 XY 未注册。头部首帧实测俯角约 37.20°，原片约 43.66°。F40 相对首帧仿真偏航约 +44.11°，原片约 +2.85°。全段实测头部相对目标的偏航／俯仰 P95 为 170.60°／41.95°，因此目前只证实目标已进入求解和实测验收，头部跟随未通过。切实导航之前应校准相机在任务世界中的方向与平移基准。

完整 PhysX 回读为 9,866 个子步。指垫目标到全身计划的全段 P95 为 4.47 mm，负载门控及站位重解之后，指垫目标到最终下发的全段 P95 为 572.60 mm，最终实测 P95 为 572.96 mm。实测双指接触为 0，最大离台 1.42 mm，碰支撑 3 帧，确认搬运与释放均为 0。此前隔离 Pink 试验的首抓与部分搬运证据仍保留。该流水线完成基础回归，接触动作和视角跟随继续列为未通过。

[执行命令](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/run.sh) · [一份输入配置](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/sample_config.json) · [Stage 0 全段](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/stage0/render/stage0_replay.mp4) · [Stage 1 交接](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/pair/agile_pair_manifest.json) · [Stage 2 回读](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/physics/verdict.json)

报告阶段已兼容旧 PhysX trace 的附加对象记录，保持禁用 pickle，按数值遥测与 JSON 生成全段报告。最终回放为 592 源帧，头部 ZED 和右腕都来自同一份物理姿态。 [左原片右黑红四视图](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/physics/source_and_sim.mp4) · [独立头部 ZED](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/physics/robot_head.mp4) · [独立右腕](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/physics/robot_wrist.mp4) · [统一逐帧报告](../../archive/test-runs/stage2/chairbottle-spatial-foundation.20261128/full.a0D5CEhP/report/trajectory_errors.csv)

### 公共 Pink 与同输入相机约束 A/B（2026-11-29）

**Stage 0 的证据边界。** 本轮冻结此前 Pink 首抓成功的现有 pair `729d7922…`、场景、碰撞体、R1 和 50/40 mm 配置。没有另建任务模板，也不沿用上一轮试验性的 0.440 m 高度。F12 的同源 RAS 深度点支持局部桌面拟合高度约 0.425917 m，平面内点残差中位 1.23 mm。现用物理包的桌面是 0.418612 m，差约 7.3 mm。瓶碰撞体尺寸为 61.50 × 60.16 × 145.46 mm，F30 沿夹爪闭合轴的投影宽约 61.50 mm。局部夹持截面与整瓶包围尺寸采用不同口径。这些是 RGB 重建估计与冻结仿真资产值。现存记录没有归属于同一原片的独立米制定标，故本次通过项是固定同一尺度下的 A/B。实场尺度验收仍需独立桌高与瓶体尺寸，核对两者给出的比例是否一致。 [同帧桌面与相机证据](../../examples/chairbottle/t3-anchor-audit-luna-high/README.md) · [历史留出配准](../../examples/chairbottle/t3-registration-residuals-luna/RESULTS.md)

**相机外参与 Stage 1。** VGGT 保存同源帧的 W2C。使用旋转转置和 `-Rᵀt` 取得相机在重建世界的姿态，再用同一场景变换将光轴和相机中心映射到 R1 世界。如果使用相似变换，尺度只乘位置，旋转仍保持刚体旋转。Chairbottle 现有 RAS 与 EgoFound3R 的整段留出注册未通过，不能据此给 R1 绝对 XY 和偏航。本轮 37 个外参观测用重力俯仰和相对首帧的偏航变化，按同一源帧记录。Stage 1 复用同一个已有接触意图和抓姿，既有冻结缺省窗口保持一致。 [相机装配和尺度](../../scripts/stage0_spatial.py) · [Stage 1 交接](../../pipeline/agent3/stage1/merge_agile_contact_windows.py)

**Stage 2 的开关。** 公共入口使用 `--pink-acquire-ik --head-camera-track <同源外参>`。A 再加 `--no-head-ik`。两侧记录实测头部和相同相机目标。共同接触探针关闭两项新求解，最终物理按开关执行。头部软目标进入全身规划、搬运和下放重规划。抓取行实测底盘停稳后切到共用 Pink 局部求解，以实测底盘世界位姿和连续关节种子求腕点。基础 IO、测量接触、离台与搬运保护仍来自同一 PhysX 执行器。 [公共执行器](../../pipeline/agent3/stage2/replay_multicontact.py) · [Pink 工作进程](../../examples/r1_multicontact/pink_acquire.py) · [同输入复现命令](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera_ab.sh)

| 同输入物理实测 | A · 相机软代价关 | B · 相机软代价开 |
| --- | ---: | ---: |
| F40 头部相对 F0 偏航（原片 +2.85°） | −5.32° | −5.54° |
| F40 头部俯仰（原片 −46.54°） | −51.21° | −51.74° |
| 全段头部偏航／俯仰误差 P95 | 139.38°／6.12° | 154.48°／5.29° |
| F24–41 目标到下发指垫位置 P95 | 1.24 mm | 1.28 mm |
| F24–41 指垫下发最大单步 | 42.62 mm | 41.79 mm |
| Pink 调用／实测停稳 | F24–41，18 行均停稳 | F24–41，18 行均停稳 |
| Pink 期间底盘实测最大平移 | 0.085 mm | 0.087 mm |
| 双指首次接触 ／ 50 mm 离台 ／ 搬运放行 | F30／F41／F42 | F30／F41／F42 |
| 确认搬运 ／ 支撑碰撞 ／ 机器人自碰 | 47 行／0／0 | 47 行／0／0 |
| 承重释放与放稳 | 未发生 | 未发生 |

两版 PhysX 592 帧、9,866 子步。冻结输入哈希逐字节一致；两边都实测确认 F42–88 搬运。F89 冻结参考的瓶底首次低于 40 mm，加载同一参考时出现安全停运。B 还在 F88 实测约 39.94 mm 净空，保护比 A 早记一帧。F40 的方向没有改善。该帧正处于已停稳的 Pink 接触窗，通用全身规划的头部代价不会在这一步直接改变 Pink 目标。优先把可信头朝向带入到站前的站位求解，停稳后让手物接触和安全继续主导局部解。全局相机 XY 和绝对偏航仍待同源场景注册。

[逐帧 A/B](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/camera_ab_frames.csv) · [A 回放](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/off/physics/source_and_sim.mp4) · [B 回放](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/on/physics/source_and_sim.mp4) · [B 头部 ZED](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/on/physics/robot_head.mp4) · [B 独立右腕](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/on/physics/robot_wrist.mp4)

### Chairbottle 拉片复核：前三阶段与统一修复顺序（2026-11-29）

本节复核上方已有的 `camera-ab.vqQkJ3uX`，不代表新的站位相机 A/B。两侧使用相同源片、场景和冻结 pair `729d7922…dc968`。六份物理视频各 592 画面、15 fps；原片源帧率是 30 Hz。合成视频黑线是冻结 Stage 0 指垫中心，红线是物理回读指垫中心。独立头部为跟随 R1 `zed_link` 的机身相机，不是原片相机回放；独立右腕是另一视角。先看物理视频约 00:02.67（F40）、00:05.93（F89）。

| 执行顺序 | 当前状态 | 证据边界 |
| --- | --- | --- |
| 第一步＝Stage 0：同坐标的手、物体、相机参考和无交互回放 | 基线可看，世界注册和轨迹保真未通过 | 冻结 trace `544130c4…`。独立瓶姿仅 40/592 帧，F37–155 无独立瓶姿观测；历史固定底盘运动学诊断 P95 237.28 mm，不能拿它当最终全身 IK 误差。37 个外参是同源观测；本轮只使用相对方向，不使用绝对 XY。历史 RAS↔EgoFound3R 留出误差 P95 316 mm / 17.49°；它不是 RAS→R1 新配准的数值，但不能拿该旧变换作合格桥接。 |
| 第二步＝Stage 1：接触窗与 pair | 冻结包可加载，真实逐窗交接尚未验收 | 现有 pair manifest 为 `windows:[]`，不是本轮 AGILE 新产物。冻结包可驱动 Pink 首抓，但未证明跨工位搬运、下放和重抓窗口正确。 |
| 第三步＝Stage 2：R1 连续物理、相机和验收 | 首抓与部分搬运通过；头部方向与整段抓放未过 | 两侧物理实测 F30 首次双指接触、F41 达到 50 mm 离台、F42–88 确认搬运，无机器人支撑碰撞/自碰，未到木椅承重释放。 |

**F40｜相机开关未改到负责转向的那一层。** 原片相对 F0 偏航 +2.85°；A 为 −5.32°，B 为 −5.54°。F24–41 pair 到实际下发指垫位置 P95 为 A/B 1.24/1.28 mm，最大下发单步仍为 42.62/41.79 mm。两版第一抓都有已注入的固定站位（`station_injected_spans=[21,38]`）；该分支跳过站位重搜。相机目标在站位搜索之后进入全身 IK，抓取行的 Pink 只接手物目标。冻结包的站位跟随容差极小（XY 1e−6 m、偏航 0.0001°），不应用扩大跟随容差来代替选择新站位。见 [站位分支](../../examples/r1_multicontact/replay_multicontact.py#L785)、[相机目标入口](../../examples/r1_multicontact/replay_multicontact.py#L923)、[Pink 执行](../../examples/r1_multicontact/replay_multicontact.py#L2191)。

**F89｜源参考下沉与净空判定的适用范围是两个问题。** 用冻结 pair 的瓶姿、瓶碰撞网格和起始桌面高度重算，F88/F89 参考净空为 42.13/39.57 mm。F89 瓶中心参考已超出桌面碰撞配置的 Y 范围约 133 mm，且还未到木椅，同帧瓶姿是补帧。旧逻辑仍以整个搬运段的起始桌面高度作为参照，两版规划日志都在 F89 停用该参考；B 另在 F88 物理回读（同桌面参照）为 39.94 mm，判定提前一帧。F89 实际回读 A/B 是 57.14/49.36 mm，不能把停运写成该帧撞桌或失夹。也不能据此认定真实桌椅/障碍已避开，须核查全瓶及机器人的扫掠。见 [参考路径净空分支](../../examples/r1_multicontact/replay_multicontact.py#L1693) 和下方逐帧数据。

**统一改法：**

1. **Stage 0 先对齐一个世界。** 同片、同帧、同外参约定，统一米制 Z-up 和场景坐标身份。用同帧静态几何和独立尺度证据验证 RAS→R1 的刚性旋转、平移和比例，留出桌边、地面和椅面作重投影/3D 复核。用旋转映射原片光轴，平移的 XY 仅在注册通过时作为软参考；头部 Z 取 R1 身高。注册不过则只使用、且明确标注相对方向，不输出绝对 XY 控制目标。原片速度不作强跟随。现有 runner 的 `--head-camera-track` 分支显式使用未注册模式；不能仅替换那个 NPZ 就把它当世界目标。同 pair A/B 要两侧共享一份有场景身份的已验注册旁路，由入口显式验证并读取；正式再由 Stage 0→1 交接。
2. **Stage 1 修正公共交接语义。** 区分接触窗口、持续持物搬运与到站后下放；优先用同帧掩膜/深度补搬运长缺口的独立瓶姿，无证据则保留低置信度，不靠抬高或画新轨迹冒充观测。仅对已确认接触窗做手物微调，窗外保持原重定向。搬运锁瓶系抓姿，离线冻结参考；执行侧只允许在净空和可达性条件下局部调节节奏。接触窗与阶段触发都不写死帧号。
3. **Stage 2 把相机方向放进到站前的站位候选评分。** 让相机方向软代价和腕可达性、底盘路径/腕/持物净空共同选站位，预先规划平滑 SE(2) 路径。实测停稳后固定底盘，沿用 Pink 连续热启动首抓；双指夹稳并实测离台 ≥50 mm 才搬运。用扫掠物体与路径上实际重叠的支撑/障碍验证 40 mm 搬运门，不把已离开的桌面无限外推；若参考/空间证据不足则保留保护，不能推进。按实测到站停稳开始慢放，实际承重后开爪，验独立支撑与撤腕。机械限位和碰撞约束保持，躯干舒适姿态用软代价。
4. **分离两个因果验证。** 先冻结原输入与抓姿，只切站位朝向项，验 F40 转向、进窗目标→下发→实测、双指和离台不回退。独立给净空修复做“仍在桌面上方时触发、离开桌面但实际遇障仍触发、合法到站下放可承重”的检查；再跑整段物理，给木椅重抓和白椅放稳证据。50/40 mm 不变，失败也保留视频和轨迹。两项不混成一次权重调整。

[Stage 0 运动学回放](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/render/stage0_replay.mp4) · [Stage 0 数值](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/render/stage0_render_metrics.json) · [Stage 1 冻结 manifest](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/package/agile_pair_manifest.json) · [A 头部](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/off/physics/robot_head.mp4) · [A 右腕](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/off/physics/robot_wrist.mp4) · [物理逐帧对照](../../archive/test-runs/stage2/chairbottle-pink-physics-ab.20261128-luna/camera-ab.vqQkJ3uX/camera_ab_frames.csv)。

### Chairbottle 到站朝向与局部搬运净空（2026-11-29）

本轮使用冻结 pair `729d7922…dc968` 和 592 源帧。Stage 0 的检查区分冻结仿真场景坐标与实场米制。冻结包记录的 GLB SHA 与同源重建一致，记录了 GLTF 的 Y-up→仿真 Z-up 轴变换及场景设置比例 1.0。同源 VGGT 轨迹经 RAS 坐标对齐，37 帧外参可用于相对朝向。重建比例缺少独立物理标定，且家具经过逐物体修正。同源 GLB 的逐顶点留出校核证实修正后场景到冻结仿真的轴变换吻合，三件家具从原始 RAS 到冻结场景的独立仿射行列式均为正。旧包的镜像字段不足以决定航向正负。三件家具合拟一个相似变换的留出误差 P95 为 183.08 mm，因此相机仅使用带首帧对齐的相对方向做诊断。 Stage 0 已有三维回放，独立瓶姿仍只有 40/592 帧。Stage 1 的 `windows:[]` 可用于冻结对照，加载哈希和 592 行原指垫都已核对。它没有声明重抓窗。 [场景导出与配准留出](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/scene_registration_audit.json) · [核对脚本](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/check_scene_registration.py) · [Stage 0 回放](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/render/stage0_replay.mp4) · [冻结 pair 清单](../../archive/test-runs/stage0/short-gap-20261127/chairbottle/planned-world-replay.KgboFqNe/package/agile_pair_manifest.json)

#### 独立净空修复

公共执行器在 `--carry-path reference` 下使用冻结碰撞网格、全物体扫掠 XY 范围和地板计算局部垂直净空。50 mm 离台仍以实际起始承载面和物理回读为准，40 mm 搬运门用局部净空。回归检查覆盖仍在桌上方、合法离桌、实际障碍、两端都安全但扫掠经过障碍、落座接触。局部估算使用包围盒和相交三角面顶点上界，可能高估斜面高度。机器人连杆与家具接触仍从 250 Hz PhysX 回读，未以物体净空代替全身碰撞检查。 [净空函数](../../examples/r1_multicontact/release_clearance.py) · [修复差分](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/local_clearance.diff) · [几何检查脚本](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/check_local_clearance.py) · [同源逐帧净空](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/reference_clearance.csv)

| 592 帧 / 9,866 个物理子步 | 固定起始桌平面 | 局部净空修复 |
| --- | ---: | ---: |
| Pink 首抓 / 首次双指 / 实测离台 | F24–41 / F30 / F41（55.88 mm） | F24–41 / F30 / F41（55.88 mm） |
| 实际确认搬运 | F42–88（47 帧） | F42–125（84 帧） |
| 参考轨迹首次触发 40 mm | F89，39.57 mm | F126，39.28 mm |
| F89 实测局部净空 | 此版本无局部列 | 460.94 mm |
| 机器人支撑碰撞 / 自碰 | 0 / 0 帧 | 0 / 0 帧 |
| 木椅承重开爪、重抓、白椅放稳 | 未通过 | 未通过 |

F126 的冻结参考进入木椅局部低净空。实测瓶体 F125/F126 局部净空 47.49/47.47 mm，仍双指夹持。F156 底盘距冻结 pair 的木椅站位 1,234.82 mm，运行中两把椅子承重冲量均为 0。参考搬运分支按瓶子 XY 位移生成底盘指令并保持起始 yaw，覆盖了 pair 的避障到站路线。当前证据表明要进入放置，需保留规划底盘路径，在实测到站停稳后接下放，再按已确认的 Stage 1 接触窗重抓。

复现独立净空运行使用 `CUDA_VISIBLE_DEVICES=0 bash archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/run.sh`，每次写一个独立目录。 [复现脚本](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/run.sh) · [逐帧物理跟随](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/report/trajectory_errors.csv) · [逐帧实测净空、夹持和承载](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/report/measured_carry_clearance.csv) · [物理验收](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/physics/verdict.json) · [左原片右黑红四视图](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/physics/source_and_sim.mp4) · [独立头部](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/physics/robot_head.mp4) · [独立右腕](../../archive/test-runs/stage2/chairbottle-local-clearance.Ek8TdaZ8/replay.zNfWBYy9/physics/robot_wrist.mp4)


#### 到站前的相机航向 A/B

Luna 在同一 pair、场景、50/40 mm 配置和 Pink 上跑完两版 592 源帧。两侧都执行独立验证后的局部净空，并关闭通用全身 IK 的头部代价。唯一切换是 `--station-head-heading`，在抓取前的站位候选评分中加入同源相对航向。两份输入哈希清单一致，物理、审计、合成和报告都完成。比较腕误差固定用 F24–41 的同源帧和世界系原指垫，机身航向以各自 F0 为参考。

| 物理回读 | A · 站位航向关 | B · 站位航向开 |
| --- | ---: | ---: |
| F40 头部相对 F0，原片 +2.85° | −5.32° | +4.61° |
| F40 底盘世界航向 | +3.00° | −15.01° |
| 进抓窗 pair→下发指垫位置 P95 | 1.24 mm | 0.45 mm |
| 进抓窗下发→实测指垫位置 P95 | 8.37 mm | 11.53 mm |
| 进抓窗最大下发指垫单步 | 42.62 mm | 36.69 mm |
| 进抓窗实测停稳 | 18/18 | 18/18 |
| 首次双指／实测达到 50 mm／确认搬运 | F30／F41／84 帧 | 无／无／0 |
| 机器人支撑碰撞／自碰 | 0／0 帧 | 33／0 帧 |
| 木椅承重释放／重抓／白椅独立放稳 | 无／无／无 | 无／无／无 |

短候选段 F21–38 选择了 0° 偏移，与其重叠的长候选段 F21–225 随后选择 −15°，改写了首抓站位。B 的头部转向符号更接近原片，实测夹持却丢失，Pink 调用一直持续到 F225。B 的首抓失败，F550 起还发生连杆与木椅碰撞。这个站位方案的试验代码和产物留在隔离运行目录，公共入口采用已独立通过的局部净空改动。下一轮可把站位候选绑定到各自有证据的停靠段，并用候选 Pink 的实测夹持、离台和碰撞做站位选择的先决验收。木椅到白椅要跨过承重、清离、重抓三道实测交接。

Stage 1 同一 hash 的 592 帧零窗运动学预览已生成。该片红线是运动学 FK，Stage 2 四视图红线是物理实测，黑线都是冻结 Stage 0 指垫。视频合成和独立头部、右腕均核验源帧与可解码。 [Stage 1 零窗预览](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/stage1_preview/stage1_replay.mp4) · [Stage 1 逐帧](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/stage1_preview/stage1_frame_errors.csv)

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
D="$PWD/archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29"
OUT=$(mktemp -d "$D/ab.XXXXXXXX")
CUDA_VISIBLE_DEVICES=0 bash "$D/run_common.sh" "$OUT" off
CUDA_VISIBLE_DEVICES=0 bash "$D/run_common.sh" "$OUT" on --station-head-heading
/home/linzhengan/miniconda3/envs/embodiedgen/bin/python "$D/compare_by_frame.py" "$OUT"
```

[A 左原片右黑红四视图](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/off/physics/source_and_sim.mp4) · [A 头部](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/off/physics/robot_head.mp4) · [A 右腕](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/off/physics/robot_wrist.mp4) · [B 左原片右黑红四视图](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/on/physics/source_and_sim.mp4) · [B 头部](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/on/physics/robot_head.mp4) · [B 右腕](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/on/physics/robot_wrist.mp4) · [A/B 逐帧](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/station_ab_readback.csv) · [站位试验差分](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/station_heading.diff) · [B 站位候选、物理结果](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/on/physics/verdict.json)

**逐阶段 GIF。** Chairbottle A 取 F0–159，展示空载接近、实测离台、搬运及木椅前的 40 mm 保护停运。另用 456 的 F236–299 展示已实测的椅面承重、开爪、放稳及撤腕。两个样本分别保留原时间线。 [Chairbottle 实测和停运 GIF](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/workflow_gifs/chairbottle_approach_carry_stop.gif) · [456 承重、开爪和撤腕 GIF](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/workflow_gifs/456_chair_settle_and_retreat.gif) · [来源与帧范围](../../archive/test-runs/stage2/chairbottle-station-yaw.20261129-luna.UZyjyC29/ab.7V1LsBTk/workflow_gifs/sources.json)

### Chairbottle Stage 0.0 运动学预检与路线回接（2026-11-29）

执行顺序为同源坐标与尺度准备 → Stage 0.0 纯运动学预检 → Stage 0 源手物重定向基线 → Stage 1 接触窗与 pair → Stage 2 连续动力学。Stage 0.0 读取冻结手物提案和同源计划底盘 SE(2)，半速展示从 URDF 机械范围内求得的腕部 FK。首帧取包内种子，后续帧以上一帧解热启动，在每关节 10° 步幅内解位置和全姿态，并保留上一帧姿态代价。渲染仅设定关节、基座和物体位姿，没有重力或接触结论。左原片，右世界、侧面、俯视和 R1 机身 ZED；另有右腕 MP4。 [公共预检代码](../../scripts/stage0_render.py#L280) · [半速复现脚本](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/run.sh)

**尺度和手口径。** R1 底盘和轮组碰撞投影外接矩形 535 × 571 mm。R1 维持原 URDF，单指关节上限 50 mm，按碰撞盒内距标定对应约 96.9 mm 最大内距，原始 45 mm 开口命令对应约 86.9 mm。瓶体在开合轴上的投影宽 61.50 mm，1.15× 支路为 70.73 mm。原片 EgoFound3R 在 F24/30/36 的拇食指尖间距估计 82.66 / 61.60 / 49.00 mm，单目重建尚未实地定标。该组数值量化的是夹持尺寸和底盘几何，手掌绝对尺寸仍缺独立测量。试验以 z=0 为锚一致缩放家具网格、瓶网格、手物轨迹平移和底盘路线 XY，旋转与 R1 机构保留。1.15× 是单次灵敏度试验，桌高 418.6→481.4 mm，原扫掠最小底盘余量 17.49→47.10 mm。 [物体、底盘和路线测量](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/scale_geometry_audit.json) · [手部源候选证据](../../examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/ef3r-contact-audit/source_contact_candidates.csv) · [夹爪内距标定](../../scripts/large_range_track.py#L1656)

**朝向预检。** 37 个同源外参按源帧核对。机身 ZED 实际光轴取 URDF 链接 +Z，报告首帧对齐后的相对偏航和源俯仰，以原片有效观测行汇总。场景物理尺度与绝对方向配准仍有上一轮 183.08 mm 留出误差的限制。Stage 0.0 中机身角度来自实际关节解，预检会显示相对源朝向的偏差。

**其他三条现有物理视频。** 这是已经落盘的历史冻结回放，帧号和判定对应该回放。

| 样本 | 左原片右四视图 | 独立右腕 | 已验范围 |
| --- | --- | --- | --- |
| EgoExplore ep4 | [MP4](../../archive/test-runs/stage2/ep4-frozen.0xmNitgh/media/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage2/ep4-frozen.0xmNitgh/media/robot_fpv.mp4) | 清离后独立承重 1.004 s |
| HOT3D | [MP4](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hot3d/physics/robot_fpv.mp4) | 独立承重 1.000 s，历史机械关节读回仍有微小越限 |
| HOI4D | [MP4](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage2/auto-grasp-crosscase.U6zZ7kgu/hoi4d/physics/robot_fpv.mp4) | 独立承重 1.004 s，此历史运行的碰撞和机械门均通过 |

桌面与近距抓放的数据可用于验承重后开爪。后续的统一躯干软代价重跑有独立报告，HOT3D 续跑长度不足，HOI4D 的候选因碰撞被拒，见本 MD「公共执行器固定使用躯干软代价」。

#### 运动学结果与放缩判断

| 同源 592 帧、半速 | 原比例 | 统一放大 1.15× |
| --- | ---: | ---: |
| 底盘与轮组路线最小扫掠余量 | 17.49 mm | 47.10 mm |
| 手目标→指垫 FK 全段 P95 位置 / 姿态 | 81.42 mm / 72.87° | 211.56 mm / 80.67° |
| 桌到木椅搬运段 P95 位置 / 姿态 | 118.48 mm / 77.69° | 175.55 mm / 81.77° |
| 白椅放置段 P95 位置 / 姿态 | 0.05 mm / 0.29° | 102.23 mm / 28.75° |
| 最大相邻关节步幅 | 10.00° | 10.00° |
| 同源有效行头部偏航/俯仰误差 P95 | 173.38° / 92.85° | 179.03° / 112.98° |
| F40 原片相对 F0 偏航 +2.85° | 头部 −2.02° | 头部 +2.10° |

原尺度静止抓放目标可解。搬运段在同一底盘路线上有位置和全姿态偏差，半速视频明确显示这个运动学限制。放大改善底盘几何余量，同时增大相对于未缩放机器人肩腕的目标距离。F40 的机身偏航单点改善，全段头部跟随仍未过，本轮动力学继续使用原尺度。以后可在预检中用脚印净空与连续全位姿可达性共同核对尺度；使用经配准的源头部光轴，再验证在保持抓姿时是否能连续跟随。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
K=archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt
CUDA_VISIBLE_DEVICES=0 bash "$K/run.sh" native
CUDA_VISIBLE_DEVICES=0 bash "$K/run.sh" larger
```

[原比例半速视频](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/native.8y940e7d/stage0_0_replay.mp4) · [原比例逐帧](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/native.8y940e7d/stage0_0_frame_errors.csv) · [1.15× 半速视频](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/larger.Z1Hca484/stage0_0_replay.mp4) · [1.15× 逐帧](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/larger.Z1Hca484/stage0_0_frame_errors.csv) · [统一尺度脚本](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/prepare_scale.py) · [几何扫掠脚本](../../archive/test-runs/stage0/chairbottle-kinematic-preflight.ofNQGgCt/audit_scale_geometry.py)

#### 路线回接的动力学结果

同一份 `729d7922…dc968`，原尺度、原 Pink 首抓、50 mm 实测离台、40 mm 局部运输净空。隔离执行器保留规划底盘路线并等待物理站位停稳，搬运时按局部碰撞面计算瓶底安全高度，补偿的最大参考高度为 48.76 mm。原手物源行和原 pair 哈希保留。木椅后的第二个尝试根据已经人工复核的源窗口和原始闭爪变化触发。双指、真实离台和物体支撑由物理回读判定。

| 同一原片 592 帧 | 只接回搬运路线 | 路线回接 + 释放卸力与驻停 |
| --- | --- | --- |
| 桌边首抓 / 实际离台 | F30 双指 / F41 达到 50 mm | F30 双指 / F41 达到 50 mm |
| 木椅到站 / 下放开始 | F149 实测停稳后下放 | F149 实测停稳后下放 |
| 承重授权 / 实测开爪 / 清离 | F175 / F176 / F177 | F174 / F178 / F179 |
| 木椅独立放稳 | 清离后底盘回到旧解，首次意外重碰 F180，F215 落地 | F192 起连续 250/250 子步独立承重，1.000 s，位置跨度 0.0071 mm |
| 失败工位与阶段 | 木椅，释放后转场 | 木椅，第二次取物。F224 出现自碰，F225 看到单指再接触，双指未成立。F232 落地 |
| 机器人碰场景 / 自碰 | 11 / 1 帧 | 0 / 14 帧 |
| 第二次搬运和白椅放稳 | 未发生 | 未放行，底盘继续在木椅站位 |

V2 按源时间段量化到站偏差。桌边闭爪离台段末 XY 0.123 mm、偏航 2.998°。第一个搬运段末木椅 XY 1.710 mm、偏航 0.016°。木椅重抓窗末 XY 0.767 mm、偏航 0.009°。白椅计划段结束仍距白椅 1.288 m，对应前一工位的失败驻停。F223 实测指垫还停在撤腕高度，F224 同时开始接近和收拢开口。重抓不通过的证据集中在腕部入位、指接触与自碰，底盘仍停稳。后续可在同一源窗口内先张爪接近，实际对准瓶系抓姿后闭合，保持上一帧连续解并核对臂与躯干自碰。

路由与释放变更在隔离执行器。V1、V2 的 592 帧 PhysX、审计、合成和报告已完成，公共代码更新只涉及 Stage 0.0。GIF 连续覆盖 F0–591，以较低采样帧率供浏览。 [路线差分](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/route_restore.diff) · [驻停差分](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/release_station_dwell.diff) · [局部净空预检](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/analysis/route_transport_static.json)

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
D=archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx
CUDA_VISIBLE_DEVICES=0 bash "$D/run.sh"
CUDA_VISIBLE_DEVICES=0 bash "$D/run_dwell.sh"
```

[V1 整段 GIF](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.m1NCLq9y/delivery/chairbottle_full_replay.gif) · [V1 逐段 CSV](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.m1NCLq9y/delivery/per_phase.csv) · [V2 整段 GIF](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/delivery/chairbottle_full_replay.gif) · [V2 逐段 CSV](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/delivery/per_phase.csv) · [V2 逐帧误差](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/report/trajectory_errors.csv) · [V2 四视图 MP4](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/physics/source_and_sim.mp4) · [V2 独立头部](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/physics/robot_head.mp4) · [V2 独立右腕](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/physics/robot_wrist.mp4) · [V2 250 Hz 物理验收](../../archive/test-runs/stage2/chairbottle-route-restore.20261129-luna.nbLdUIYx/replay.k8tUKPf1/physics/verdict.json)

### 五条统一的姿态预检与物理回放（2026-11-29）

R1 的 `zed_joint` 是固定关节，机身 ZED 连接到 `torso_link4`。底盘负责大方向，上身前三个关节共同改变高度和累计倾角，第四个关节负责躯干航向。旧固定路线的 Chairbottle 在木椅附近，底盘朝向和作业方位接近反向。旧运动学回读的躯干第 4 关节绝对角 P95 约 0.02°，累计倾角 P95 约 114.90°，异常主要是底盘朝向与躯干折弯。 [R1 固定相机连接](../../third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf#L653)

新版 `--ik-preflight --whole-body` 固定规划底盘 XY，以源手位于底盘哪一侧作为世界系作业朝向。给底盘一个连续转向参考，让全身 IK 在腕位姿、机身视线、底盘/关节步幅、躯干软倾角、软扭转和家具净空代理之间求解。保持 URDF 机械限位。相机俯仰偏好取设备的自然安装角，手臂动作需要时仍可配合躯干俯仰。输入提供同源相机观测时另外报告相对源偏航和源俯仰。当前只有 Chairbottle 有核对过的同源外参，另外四条的朝向指标使用作业方位。身体净空是运动学代理，碰撞和放稳仍以 PhysX 回读为准。 [Stage 0.0 入口](../../scripts/stage0_render.py) · [连续全身 IK](../../scripts/large_range_track.py)

统一套件从一份数据清单读取 456、Chairbottle、ep4、HOT3D、HOI4D。预检同样导出原片对照四视图、独立 ZED、独立右腕、逐帧和摘要。物理阶段以同一入口和同一组 50/40 mm 参数跑完，保存实际接触、离台、搬运、承重、独立放稳及碰撞。物理候选与运动学姿态试验各自保存收据，供安全接入前对照。 [公共套件](../../pipeline/validate_mobile_suite.py) · [五条输入清单](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/cases.json) · [一条复现命令](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/run_five.sh)

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
D=archive/test-runs/stage0/five-facing-preflight.KlHc5fHz
CUDA_VISIBLE_DEVICES=0 bash "$D/run_five.sh" "$D/replay-five-new"
```

#### Stage 0.0 五条回读

| 样本 | 源帧数 | 指垫位置 P95 | 指垫旋转 P95 | 机身视线至作业方向 P95 | 躯干扭角 P95 | 累计倾角 P95 | 身体净空代理为负 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 456 | 300 | 1.98 mm | 15.86° | 40.61° | 0.00° | 26.39° | 0 |
| Chairbottle | 592 | 17.88 mm | 36.27° | 148.40° | 62.77° | 44.02° | 178 帧 |
| EgoExplore ep4 | 310 | 16.50 mm | 37.10° | 78.64° | 34.58° | 37.93° | 0 |
| HOT3D | 150 | 4.92 mm | 22.95° | 58.18° | 25.20° | 23.73° | 0 |
| HOI4D | 269 | 4.64 mm | 6.70° | 30.26° | 12.90° | 33.13° | 0 |

这一步逐帧热启动，五条关节单帧步长均在 10° 数值界内。阶段结果仍需结合姿态和接触看，指垫位置误差小也可能转错方向。Chairbottle 同源外参有效的 37 个样本上，机身视线相对源相机的偏航、俯仰误差 P95 分别为 125.03°、52.21°。先用平滑的作业朝向作底盘参考时，作业方向误差降到 60.52°，同时出现接近 175° 的躯干反扭。加递增软代价后，累计倾角从旧固定朝向的 114.90° 降到 44.02°，仍有背向和净空失败。固定 XY 只调朝向存在手腕可达、正面工作和避障之间的冲突，下一步应在交互窗外联选站位和朝向，规划连续到站路径，窗内实测停稳后锁底盘再解手臂。178 帧表示几何代理触发，须用真实碰撞几何和 PhysX 回读进一步判定。

当前运动学横评直接使用五条冻结的 Stage 0 和既有 pair。Stage 1 本轮没有重跑 AGILE，也没有产出新 pair。Stage 2 物理结果来自既有公共各阶段执行器，按冻结 pair 与本次两种公共搬运策略生成。Stage 0.0 的新姿态尚未下发到物理，待站位、朝向和净空满足后再验证交接。

[运动学产物目录](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-progressive-yaw/) · [物理参考路径](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical/) · [物理源路径](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/) · [逐样本回读 CSV](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/readback-five-physical.csv)

#### Stage 2 公共执行器 A/B

两版都使用清单中的同一份冻结 pair、半速、Pink 首抓、停稳后下放和 50/40 mm 门控。A 用执行参考路径，B 只把全套 `--carry-path` 切换到 `source`。接触、物体离台、搬运和碰撞均来自 Physics trace。双指帧表示当源行有双指接触，搬运帧需另经物理门控。

| 样本 | 双指帧 A/B | 确认搬运帧 A/B | 场景碰撞/自碰帧（两版相同） | 任务验收 |
| --- | ---: | ---: | ---: | --- |
| 456 | 229 / 229 | 14 / 110 | 10 / 0 | 达到 50 mm 实测离台，未授权开爪 |
| Chairbottle | 562 / 562 | 84 / 88 | 0 / 0 | 达到 50 mm 实测离台，木椅未授权开爪，后续重抓与白椅放稳未发生 |
| EgoExplore ep4 | 295 / 295 | 268 / 268 | 0 / 0 | 达到 50 mm 实测离台，未授权开爪 |
| HOT3D | 14 / 14 | 0 / 0 | 140 / 84 | 有短时双指接触，未达双指夹持下的 50 mm 实测离台 |
| HOI4D | 119 / 119 | 0 / 0 | 5 / 0 | 有源行同时达到双指接触和 50 mm 高度，未满足持续搬运放行 |

两个公共策略均为 0/5 完整物理任务通过。两版所有 `release_stable_steps` 非零源行均为零，当前不能用画面中物体看似触到支撑来认定释放成功。保留历史放稳正例作为冻结回归。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
D=archive/test-runs/stage0/five-facing-preflight.KlHc5fHz
CARRY_PATH=source CUDA_VISIBLE_DEVICES=0 bash "$D/run_five.sh" "$D/replay-five-source-new"
```

B 版源视频对照四视图、独立机身 ZED 和独立腕部 MP4 均在对应样本的 `execution/physics/`。同目录有 `multicontact_trace.npz`、`verdict.json`，逐帧误差在 `execution/report/`。

| 样本 | 左原片右四视图 | 机身 ZED | 右腕 |
| --- | --- | --- | --- |
| 456 | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/456/execution/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/456/execution/physics/robot_head.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/456/execution/physics/robot_wrist.mp4) |
| chairbottle | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/chairbottle/execution/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/chairbottle/execution/physics/robot_head.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/chairbottle/execution/physics/robot_wrist.mp4) |
| ep4 | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/ep4/execution/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/ep4/execution/physics/robot_head.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/ep4/execution/physics/robot_wrist.mp4) |
| hot3d | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hot3d/execution/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hot3d/execution/physics/robot_head.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hot3d/execution/physics/robot_wrist.mp4) |
| hoi4d | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hoi4d/execution/physics/source_and_sim.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hoi4d/execution/physics/robot_head.mp4) | [MP4](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/five-physical-source/hoi4d/execution/physics/robot_wrist.mp4) |

[源路径回读 CSV](../../archive/test-runs/stage0/five-facing-preflight.KlHc5fHz/readback-five-physical-source.csv)

渲染使用 R1 URDF 上挂载的 ZED。抽帧核对了真实挂载视图与全局视图，当前物理版 Chairbottle、ep4 等样本的 ZED 在不少时段主要看到地面或简单背景，仍未满足人机视线对齐目标。Stage 0.0 的自然姿态是规划软偏好，Stage 2 本轮则复用既有物理配置和验收，部分样本还触发该执行器的躯干或关节验收项。
