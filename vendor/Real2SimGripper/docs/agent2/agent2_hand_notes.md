# Agent 2 · 双手观测与手物交互

[三路交接](../workflow/agent_handoffs.md) · [阶段合同](../workflow/mobile/contract.md) · [数据格式](../data/format.md)

代码位置为 `pipeline/agent2/`，`hand/` 保留全段双手观测，`hoi/` 处理短接触窗。公共原片入口默认用 ViDiHand2 生成双手 3D，用 EgoFound3R 生成接触候选。两路按同一源帧、左右手和关节顺序交接。用 Agent 1 的相机与世界注册，核对手侧、关节定义、腕点和尺度，交逐侧观测／补帧／缺失掩码。HOT3D `002078` 的官方双手和相机可给 Agent 3 做独立快测。 [ViDiHand2 GitHub、权重、源码版本与运行命令](../../pipeline/dependencies/README.md#vidihand2)

接触候选按源帧绑定手侧和物体 ID，由原片、物体几何、运动或触觉证据确认。登记每个片段的证据和缺失。Agent 2 管理 AGILE／4D-HOF 的窗口组装、调用、原生结果和坐标注册。保留算法来源、手侧、版本和原生输出哈希。Agent 3 从这些窗口估计适配夹爪、生成执行 pair 并做物理验证。 [HOI 启动脚本](../../pipeline/agent2/hoi/run_hoi.sh) · [固定源码与交接](../../pipeline/dependencies/README.md)

## 报告入口

- [ep4 左右手观测与交接](../../examples/r1_multicontact/runs/five-case-review/round15/B/ep4/REPORT.md)
- [HOT3D 002088 手部来源和接触诊断](../../examples/r1_multicontact/runs/five-case-review/vidihand2/hot3d-002088.4H9h9Gyv/stage012-analysis.eznrUh9G/REPORT.md)

002088 是双手诊断片，五样本回归使用 002078。新报告正文写到对应运行目录的 `REPORT.md`，本页只登记入口。
