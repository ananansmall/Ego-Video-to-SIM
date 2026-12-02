# Agent 2 README · 双手与接触

[Agent 2 双手、接触与 HOI 后端](hand_hoi_setup.md)

**输入**：同一段源视频。ViDiHand2 提供双手 3D，EgoFound3R 提供接触候选。注册到 R1 世界时另需 Agent 1 的同源相机和坐标变换。

在 dgx56 原仓根目录，复用已保存的 HOT3D 002088 短片和本机环境：

[从项目根目录运行](../../README.md)。

002088 的输入是这份 48 帧短片。目录中同编号长片的 150 帧推理缓存属于另一段输入。移动五样本使用 002078。

**读取** vidihand2/hand_observations.npz。source_frames 对应原片帧号，joints_camera_m 是相机系米制关节坐标，hand_side 顺序为 left、right。valid 标记手部观测；contact_valid、contact_candidate 描述接触证据。确认手侧、物体 ID 和窗口后再交 AGILE 或 4D-HOF。[写入字段的代码](../../pipeline/agent2/hand/run_vidihand2.py) · [接触窗命令](../workflow/mobile/LAYOUT_AND_VALIDATION.md#分段短测) · [观测与历史记录](agent2_hand_notes.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent2/test/REPORT.md)
