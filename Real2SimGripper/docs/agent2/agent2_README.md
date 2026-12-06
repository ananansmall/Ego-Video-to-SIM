# Agent 2 README · 双手与接触

先跑双手观测和坐标交接检查，再把确认的接触窗送入 HOI。 [运行命令](hand_hoi_setup.md) · [阶段职责与交接](agent2_hand_notes.md)

## 调用效果与验收

### 通过示例 · 双手 3D 观测

HOT3D 002088 双手各 48/48 帧有效。GIF 以原片为底图，叠加双手对官方关节标注的逐帧误差。 [原证据](../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/observation_with_gt.json)

![Agent 2 通过示例 · 双手 3D 观测](../../outputs/showcase/agents/agent2/success.gif)

### 失败或拒收示例 · 缺世界注册回执

同一短片缺世界注册回执，停在 Agent 2 到 Agent 3 的交接。 [原证据](../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/registration_blocked.json)

![Agent 2 失败或拒收示例 · 缺世界注册回执](../../outputs/showcase/agents/agent2/failure.gif)

[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

[Agent 2 双手、接触与 HOI 后端](hand_hoi_setup.md)

**输入**：同一段源视频。ViDiHand2 提供双手 3D，EgoFound3R 提供接触候选。注册到 R1 世界时另需 Agent 1 的同源相机和坐标变换。

在项目根目录使用仓内 HOT3D 002088 短片，并显式选择各推理环境。

[从项目根目录运行](../../README.md)。

002088 的输入是这份 48 帧短片。目录中同编号长片的 150 帧推理缓存属于另一段输入。移动五样本使用 002078。

**读取** vidihand2/hand_observations.npz。source_frames 对应原片帧号，joints_camera_m 是相机系米制关节坐标，hand_side 顺序为 left、right。valid 标记手部观测；contact_valid、contact_candidate 描述接触证据。确认手侧、物体 ID 和窗口后再交 AGILE 或 4D-HOF。[写入字段的代码](../../pipeline/agent2/hand/run_vidihand2.py) · [接触窗命令](../workflow/mobile/LAYOUT_AND_VALIDATION.md#分段短测) · [观测与历史记录](agent2_hand_notes.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent2/test/REPORT.md)

## 发布检查与下一次交接

~~~bash
"${R1_PY:-python3}" test/pipeline/test_input_receipts.py
"${R1_PY:-python3}" pipeline/agent2/test/checks/test_handoff_checks.py
~~~

检查覆盖源视频身份、缺测、帧序、左右手槽位和配准夹具。456 原片历史运行中，300 帧里右手 300 帧有效、左手 0 帧有效，右手有 106 个接触候选。记录中未通过跨模块注册。[原片实测](../plan/456-final.md)

> 给 Agent 2：沿用已有原片或授权缓存，登记源视频 SHA、手部模型版本和源帧。交付左右手各自的 3D 与有效位，保留观测、插值、不可用三种来源。转正原片后复查画面左右和真实手侧；按手侧、物体 ID 和原始帧复核 EgoFound3R 接触候选，记录支持和拒绝的理由。仅将确认的手和时间窗交优化器，附窗内前后差分、窗外一致性和相机注册状态。缓存或注册不满足时写首个阻塞；官方 GT 单列作下游对照。

复核实际缓存、向公共入口交付独立真值、定位左右手或尺度从哪一步偏离，见[原片到夹爪的逐阶段核对](hand_hoi_setup.md#从-agent-2-到执行的逐阶段核对)。

尺度交付保留左右手各自的掌宽、捏合距离、腕点深度和接触证据，交给 Agent 3 的是同一米制世界中的人手。用同帧原片、物体及相机验证这个世界的测量。[尺度职责与验收](../plan/camera_mobile_sim.md#尺度与相机联合对齐)

可选人体先验的实验放在测试目录，按同源、同注册、同侧比较腕点。入口、输入包字段和真实 A/B 的步骤见[第一视角人体先验计划](../plan/egocentric_body_ab.md)。
