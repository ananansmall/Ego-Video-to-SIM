# Round 16 验收和 dgx56 资源实测

核对日期 2026-11-26。五样本诊断的 pair、物理 trace 和渲染记录哈希逐条核对，15 个 MP4 的帧数与对应 trace 一致，各选取 4 帧解码。采用源帧和同一份物理结果对比。 [Agent 原报告](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L4)

## 五样本为什么失败

以下是 Round 16 的冻结验收记录。后续停稳、起始支撑和搬运净空代码及回归另见 [共享执行器复核](agent3_execution_history.md#共享改动的物理复核)。

完整物理闭环 **0/5**。五条诊断均无实测开爪和独立放稳，实读离台／搬运净空门均为 0/0 mm。下面把已确认的现象、所在层和下一次验证分开。

| 样本 | 断点和实测依据 | 下一次验证 |
| --- | --- | --- |
| **456 耳机盒** | **持物运输未完成。** 诊断版双指接触最后到 F147，盒子结束时距起点仅 8.22 mm。开启 50/40 mm 后，最后一次双指在 F156，终点距原片对应目标约 0.961 m，椅面荷载全程为 0。已确认的是失夹、未把盒子搬到椅面。 | 先对齐 F48 首次碰支撑、F156 最后接触及底盘实测，再验途中持续夹持与椅面承重。 |
| **ep4 小烧瓶** | **当前合并未重做，冻结包执行时没有夹住。** 当前入口缺对应的窗口输入，物理使用历史 pair。实际双指 0 帧、碰支撑 292 帧，烧瓶没有离台。 | 用同一快照依次比对 pad 目标、计划 FK、下发 FK 与实测，定位进爪前首次偏离。 |
| **HOT3D 002078** | **空窗基线从计划到下发开始拉开，物理持握不足。** Round 16 在 F34–47 有 14 帧双指接触，随后失夹，78 帧物体碰地。独立的旧回放还证实真实原支撑有承重，但接触帧的 pair 支撑标签为空。 | 用同一物体与支撑核对接触窗、下发和起始支撑锁存。验连续夹持、原支撑卸载和实测离台。 |
| **HOI4D 纸盒** | **空窗合并完成，物理没有抬离到验收高度。** 双指只有 3 帧。按物体碰撞底面复核，最高约高于原承重面 26.3 mm，未达 50 mm。 | 用同帧物体和支撑证据验证进爪及抬升，分别记录真实夹持和底面净空。 |
| **Chairbottle** | **送进执行前，冻结参考已有跳变。** F209→210 指垫单步 63.42 mm，超过 50 mm 接缝线。物理全段双指 0 帧、418 帧机器人碰支撑，未到重抓。 | 先核对 F210 的源目标、转场及站位连续性，再复验首次夹持；首次抓取达标后再验跨工位重抓。 |

**当前先修两处公共接口。** 站位停稳由实测 XY／偏航和连续静止判定，按这个判定推进局部动作。离台时读取锁存的原支撑，放置时独立读取目标支撑。两处都沿同一条 Stage 2 执行链验证。严格 456 已确认软躯干投影 0 次，物体仍没有到椅面，因此优先看执行时序和实际持物。 [Agent 3 公共修复与证据](agent3_execution_history.md#当前优先解决的公共执行问题)

## 精简交付

- **日常验收**采用本页和一份五样本回读 JSON。只选一条代表性失败视频供人工复核，选 **456 严格物理对照**。 [五样本回读](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/round16_readback.json) · [456 严格对照 MP4](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/replay-456/physics/source_and_sim.mp4)
- **开题展示**采用已确认的 456 启停、持物、椅面承重释放正例和 7 号桌面正例。各例的通过范围及未达项见各自验收页。 [成功案例与开题素材](../success/README.md)
- **需要重跑某样本时**带上被选中的一套输入、配置和最终 trace。旧 round 的多份失败视频、GIF、逐帧 PNG、重跑日志和中间缓存均已在原目录登记，按需查阅。

## 独立复跑与资源

环境为 dgx56 A100-SXM4-40GB、embodiedgen。同一子树的 NVML 计算和图形进程以约 1 秒粒度采样，包含渲染，另用 GNU time 记录最大 RSS。GPU2 为主卡，四项真实回放均记录 GPU0 约 6 MiB 的附带分配。显存是单次采样峰值，容量规划还需考虑资产和并行任务。同一 frozen pair 复跑在新输出目录生成独立产物。

| 任务 | 墙钟时间 | GPU2 显存峰值 | 最大 RSS |
| --- | ---: | ---: | ---: |
| 三个共享入口、窗合并和接触策略冒烟 | 每项 0.21–0.43 s | 无卡，禁用 CUDA | 15–47 MiB |
| HOT3D 150 帧物理和审计，单遍 | 33.8 s | 29.77 MiB | 0.43 GiB |
| HOT3D 三维四视图、右腕和原片合成 | 33.8 s | 993.77 MiB | 2.56 GiB |
| 456 严格配置 300 帧，接触探针、物理和审计 | 70.8 s | 29.77 MiB | 0.50 GiB |
| 456 三维四视图、右腕和原片合成 | 46.8 s | 993.77 MiB | 2.58 GiB |

[冒烟计时](../../archive/test-runs/stage2/workflow-smoke.yybEA78D/results.tsv) · [HOT3D 启动命令](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/run.sh) · [456 启动命令](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/run_456.sh) · [显存采样代码](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/profile.py)

<details>
<summary>打开复跑证据和原文件</summary>

- **HOT3D**，复跑 trace 哈希与 Agent 交付一致，共 150 帧。[对照视频](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/replay/physics/source_and_sim.mp4) · [物理和显存记录](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV)
- **456**，50/40 mm 净空门有效，严格回放 trace 哈希与 strong-soft 交付一致，共 300 帧。[配置、最终 trace 和硬门 verdict](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/replay-456/physics)
- 公共合成器只读取时钟和必要轨迹字段。两个复跑各三种输出均核对了全帧数与末帧可解码。 [合成器](../../scripts/render_source_and_sim.py#L47)

</details>

上述资源仅用于已有输入的下游 Agent 3。原片建模或手和 HOI 推理的 RAS、SAM3D、EgoFound3R、ViDiHand2、AGILE 仍需按实际模型和分辨率独立测峰值。历史 RAS 单次申请 30.17 GiB 时卡剩余 26.42 GiB 并报 OOM，此为失败记录。 [RAS 日志](../../examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/mainv3_attempt2.log#L61)

## 磁盘盘点

项目目录约 **57.83 GB（53.86 GiB）**，共 35,566 个普通文件。按文件逻辑大小计算，符号链接省略、硬链接不重复计。子目录的重点为 examples 48.41 GB（83.72%）、.git 3.33 GB（5.75%）、results 2.68 GB（4.64%）、demo_output 2.22 GB（3.85%）、dataset 0.80 GB（1.39%）、test 0.23 GB（0.40%）。examples 内 EgoExplore 约 37.93 GB，其中 ep3 约 26.72 GB。文件格式以 PNG 24.77 GB、NPZ 8.22 GB、PKL 7.59 GB 和 GIF 3.46 GB 占用为主。[磁盘盘点 JSON](../../archive/test-runs/stage2/resource-hot3d.E03F2KTV/disk_inventory.json)

迁移若只先跑 Agent 3，需要独立环境、R1 URDF 和网格、冻结视频／场景与 pair、配置和保留的验收证据。embodiedgen 环境现有 16.40 GB，R1 资产约 155 MiB，均在项目外。上游模型权重与共享原始数据也在项目外，按各阶段清单计入后续空间。2026-11-26 未执行迁移。
