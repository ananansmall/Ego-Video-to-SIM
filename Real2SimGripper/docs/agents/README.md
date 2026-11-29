# Agent 1–3 分工和交接

| 任务 | 公共代码位置 | 交给下一环节 |
| --- | --- | --- |
| [Agent 1 · 场景](agent1/README.md) | `pipeline/agent1/` | 米制 Z-up 世界变换、源相机、尺度和重力证据、地板、交互物体真实网格／6DoF／碰撞／动态刚体、支撑与障碍。先验证局部物理，再扩展完整移动场景和通路。 |
| [Agent 2 · 双手和接触证据](agent2/README.md) | `pipeline/agent2/` | ViDiHand2 双手 3D 与观测／补帧／缺失掩码，EgoFound3R 接触候选。用 AGILE 或 4D-HOF 做短窗手物估计，交源帧、手侧、物体 ID、原生产物和置信证据。用原片回投和 GT 验腕轴、开口、手侧与尺度。 |
| [Agent 3 · Stage 0–2](agent3/README.md) | `pipeline/agent3/` | Stage 0 冻结双手重定向与无接触预检，Stage 1 消费 Agent 2 窗口，按手侧适配夹爪并生成执行 pair，Stage 2 做物理执行和成片。交同源第一视角、黑红四视图、腕部视频、逐帧物理证据、哈希和复现命令。 |

交接以[数据契约](../data/format.md)的源帧、物体 ID、世界变换和哈希为准。有冻结 GT 或已核验资产时，Agent 3 可按字段快速测试同一执行链。新回归产物放 dgx56 的仓外独立目录，历史产物沿原路径引用。VLM 建议模块位于 `pipeline/vlm/`，模型建议用共享物理执行器复核。 [目录树和旧代码归位](../mobile/LAYOUT_AND_VALIDATION.md#2-整理后的目录结构) · [GitHub、源码与权重交接](../../pipeline/dependencies/README.md)

[移动操作与五样本状态](../mobile/README.md) · [长期历史经验](../archive/README.md)
