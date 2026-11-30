# 历史记录与可复用经验

[现行文档索引](../00_管线总览.md) · [已验证参考实现](../success/README.md)

| 内容 | 原始证据 |
| --- | --- |
| 历次失败及后续复用检查 | [统一失败经验](mobile_pipeline_failures.md) |
| 移动操作复现与早期样本 | [移动抓放设计](mobile/15_RAS_R1移动抓放.md) · [五项鲁棒性测试](mobile/16_五项鲁棒性测试汇总.md) · [物理模板](mobile/18_mobile_manipulation_template.md) · [模块冒烟](mobile/19_mobile_module_smokes.md) |
| 轨迹、渲染与早期验收迭代 | [阶段日志](../agent3/stage0/20_stage0_tracking_and_acceptance.md) · [历史格式与门槛](../agent3/stage2/21_retarget_render_acceptance.md) · [ep5 阅读指南](mobile/17_EgoExplorer_ep5代码阅读与验收.md) |
| Round 14–15 执行证据 | [Round 14 参数与物理快照](round14_pipeline_snapshot.md) · [Round 15 汇总](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L3) |
| 旧 agent 指令 | [Round 3](2026-11-19_round3_agent_prompt.md) · [被替代的旧指令](2026-11-25_superseded_agent_prompts.md) · [旧三路命令](2026-11-26_three_agent_commands.md) |
| 旧索引和桌面方法 | [旧管线索引](2026-11-25_pipeline_index.md) · [IK 与 agent 受控实验](08_IK与Agent受控实验.md) · [旧周期开闭环模型说明](11_交接_代码结构与任务状态.md) |
| 早期项目与阶段笔记 | [管线与执行](../01_管线与执行.md) · [数据集与测试](../02_测试结果与数据集.md) · [已知问题](../03_已知问题与规划.md) · [EF3R 和 AGILE](mobile/12_EF3R到AGILE物理链.md) · [EgoExplorer 转换](mobile/13_EgoExplorer转换管线.md) · [早期测试清点](mobile/14_测试清点与流程图.md) · [ep5 历史运行](mobile/EgoExplorer_ep5.md) · [旧实施计划](plans/2026-10-22-ik-agent.md) |

## 几项延续到现行流程的经验

1. 每个运行固定输入和独立输出目录。日志、视频、pair 和 trace 按实际加载哈希关联。旧命令有覆盖输出的风险，历史报告保留其原路径和时间口径。
2. 把相机回投、重力与尺度、物体实际承重分开检查。只在最后完整场景阶段评估跨工位覆盖和路线净空，局部物理同时可先验。
3. 抓取的原支撑身份跨帧保留。HOT3D 002078 有双指接触而 `support_ids` 缺失的诊断记录，此时优先检查读回和原支撑交接，再单独核实持续夹持。[Round 15 五样本数据](../../examples/r1_multicontact/runs/five-case-review/REPORT.md#L71)
4. 源轨迹到物理执行按层对账。计划 IK 解可达、实际下发到位、物体真实夹起各靠自己的证据确认。源片窗外跟随与安全搬运分别计量。
5. 历史桌面正例确立局部接触顺序，历史 456 物理正例确立跨工位的完整顺序。旧姿态硬包络和只完成单段的 A/B 保留为历史对照。后续 456 的软候选已记录零硬姿态投影，锁定期计划仍请求移动，实际下发步长为零，实测仍有位移。接触时序与姿态策略继续独立验收。 [456 诊断](../data/parameters.md#456-软姿态诊断快照)
