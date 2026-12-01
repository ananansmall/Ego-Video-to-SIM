# R1 移动操作 · 历史失败和复用范围

更新于 2026-11-25。[现行管线与下一轮任务](../00_管线总览.md)

本页归档旧实验结论及其适用范围。复现所需的代码、配置、产物和原报告保留原路径。下一轮执行从现行管线和三路指令进入。本页作为负例与回归索引。

| 已归档的做法或判断 | 当时的证据和结果 | 下一轮应保留的检查 |
| --- | --- | --- |
| 共享目录里反复重跑，再用最后残留产物验收 | Round 8 多次写同一目录，出现旧 trace 与磁盘 pair 无法配对，另有入口未生成可验收结果。证据见 [Round 8 审计](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L492)。 | 每个运行独立目录。冻结源片、窗口、pair、配置和资产，核对实际加载身份，单独标出失败、中断和成功的运行。 |
| 用点云或 GLB 画面、单次回投代替物理场景检查 | 场景渲染和物体／支撑 actor 由不同入口加载。Round 5 的盒状代理落体下，456 最终倾斜约 90°。Chairbottle 一次 RAS 重建的留出相机残差达 316 mm／17.49° P95。见 [物理加载](../../examples/r1_multicontact/replay_multicontact.py#L68)、[盒状代理落体](../../examples/r1_multicontact/runs/five-case-review/round5/scripts/drop_test.py#L35)、[Chairbottle 配准](../../examples/chairbottle/t3-registration-residuals-luna/RESULTS.md#L14)。 | 分开验重力、尺度、场景回投和动力学。用最终实际 actor、原片验证过的落点和物体姿态做落体，并记录被命名的承重面。 |
| 接触分数过阈值便当作同一物体已接触 | HOT3D `002088` 的 F100，杯已静置且右腕离杯心 405.5 mm，仍有 0.7695 的右手接触分数。见 [接触窗审计](../../examples/r1_multicontact/runs/five-case-review/vidihand2/hot3d-002088.4H9h9Gyv/stage012-analysis.eznrUh9G/REPORT.md#L14)。 | 只当候选。按手侧、物体 ID、同帧表面、运动和撤手证据确认。保留误检作为负例。 |
| 位置改善或 180° 对称评分改善就视为抓姿可用 | ViDiHand2 对同段左手指垫位置改善明显，右手完整姿态仍有 145.74° P95。半转对称是诊断。Ego2X 的另一个 HOT3D `002078` 物理 A/B 都无双指夹持。见 [手部映射审计](../../examples/r1_multicontact/runs/five-case-review/vidihand2/hot3d-002088.4H9h9Gyv/stage012-analysis.eznrUh9G/REPORT.md#L5)、[物理 A/B](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L111)。 | 记录完整姿态、带符号的工具轴、开口和分支连续性。抓姿是否可用依靠碰撞、可达和物理接触回读。 |
| 单窗最优 IK、已选站位或 `base_settled` 就视为实际执行到位 | Round 13 有可达站位。Round 14 的 456 目标到计划 P95 14.5 mm，目标到最终下发 FK 347.6 mm。ep4 的实测底盘距选定站位仍约 169–174 mm，至计划的位置 P95 已达 239.3 mm。见 [站位搜索](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L15)、[Round 14 快照](contracts/22_scene_hand_stage012_contract.md#2026-11-25-服务器检查快照)。 | 同源逐帧比对选定站位、底盘目标和实测，逐级记录 pair、计划 FK、下发 FK、实测。现有 `ik_plan_to_command_fk` 统计口径实为 pair 到最终下发 FK，分层时用明确的计算定义。 |
| 把躯干姿态阈值一路用作 IK 硬包络、下发投影和验收，误以为添加软代价就完成切换 |默认 `[12,16,18]°` 是三个连杆的累计俯仰，共享 IK 主解再减 `[3,5,5]°`。初始种子和逐帧步长中心把弧度传给了接收归一化变量的解码函数，静态复算零输入得到连杆俯仰 `[-9,-11,13]°`。还有下发限步后，部分物理分支仍用旧增量生成驱动目标。见 [初值](../../examples/r1_multicontact/replay_multicontact.py#L528)、[逐帧步长中心](../../scripts/large_range_track.py#L685)、[最终驱动](../../examples/r1_multicontact/replay_multicontact.py#L1316)。 |先统一关节弧度表示及真实驱动记录，再用相同 pair 做硬姿态包络与软姿态代价 A/B。机械限位、碰撞和接触门在两组同样生效，实测姿态以原口径另报。456 的 63 个下发和实测倾角均合规的锁定帧，目标到下发 P95 仍为 258.9 mm，说明还要独立查接触窗下发。 |
| 用实验目录名、接触帧或运行退出码认定通过 | Round 14 的 456 多个命名变体最终 trace 和 verdict 一致。五条实际 50/40 mm 净空门为零，HOI4D 有双指接触仍未确认离台。Chairbottle 另有躯干配置覆盖。见 [Round 14 快照](contracts/22_scene_hand_stage012_contract.md#2026-11-25-服务器检查快照) 和 [有效门读取](../../examples/r1_multicontact/replay_multicontact.py#L884)。 | 启动前核对有效门槛、几何覆盖。运行后按实际到位、夹持、净空、搬运、承重开爪和独立放稳依次判定。验收 A/B 只改一个变量并验证确实生效。旧 `run_stage2.sh` 绑定 Round 5 配置，保留作历史复现。 |
| 单样本调大求解旋钮，或跨接触窗一起抹平轨迹 | Round 11 的候选路径实测使 456 双指接触从 28 帧降到 0。6–9 轮包含针对样本的走廊、站位与接缝试验。见 [Round 11 对照](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L269) 和 [50/40 mm 物理门配置](../../examples/r1_multicontact/runs/five-case-review/round11/shared_stage2_config_round11.json#L89)。 | 候选实验先保留为诊断。公共变更用双样本同配置 A/B，固定交互锚点，优先在自由运动段平滑，搬运保住物体系抓姿。 |
| 以 7 号的历史结果替代移动操作验收 | 7 号保留了有价值的接近、夹持和释放逻辑。Round 6 实测 1 s 漂移 3.047 mm，按当时 3 mm 门判失败。见 [Round 6 报告](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L762)。 | 7 号用于桌面回归，沿用原始门槛和证据。跨工位、连续重抓、动态支撑使用对应的移动样本。 |

### 加入下一次失败时记录什么

记录源片和区间、原假设、实际生效的唯一变量、首次失败的模块与源帧、实测值与门槛、最新可复现的输入／代码／配置哈希、原始证据路径。将结果标为历史正例、负例或未完成，再写一条可在下一轮检查的规则。

## 已归档的指令和错误输出路径

- [11 月 25 日旧三路指令](2026-11-25_superseded_agent_prompts.md)。它的 C 路最初以 Round 11 硬包络配置启动实验，说明中同时写软姿态。软方案的实现和 A/B 仍未验证，现行任务将其明确列为候选。
- [11 月 19 日旧 Round 3 指令](2026-11-19_round3_agent_prompt.md)和[旧文档索引](2026-11-25_pipeline_index.md)。保留当时的上下文和命令。旧链接兼容。
- 在仓库根出现字面名含美元符号的四棵空目录树，已移到 [旧错误输出目录](../../archive/2026-11-25_literal-path-runs)。下一轮通过实际展开后的服务器路径建独立运行目录。
