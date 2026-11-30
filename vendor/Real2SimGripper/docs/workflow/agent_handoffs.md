# 主管线设计 · 从原片到 R1 实际运动

| 任务 | 公共代码位置 | 交给下一环节 |
| --- | --- | --- |
| [Agent 1 · 场景](../agent1/agent1_README.md) | `pipeline/agent1/` | 米制 Z-up 世界变换、源相机、尺度和重力证据、地板、交互物体真实网格／6DoF／碰撞／动态刚体、支撑与障碍。先验证局部物理，再扩展完整移动场景和通路。 |
| [Agent 2 · 双手和接触证据](../agent2/agent2_README.md) | `pipeline/agent2/` | ViDiHand2 双手 3D 与观测／补帧／缺失掩码，EgoFound3R 接触候选。用 AGILE 或 4D-HOF 做短窗手物估计，交源帧、手侧、物体 ID、原生产物和置信证据。用原片回投和 GT 验腕轴、开口、手侧与尺度。 |
| [Agent 3 · Stage 0–2](../agent3/agent3_README.md) | `pipeline/agent3/` | Stage 0 冻结双手重定向与无接触预检，Stage 1 消费 Agent 2 窗口，按手侧适配夹爪并生成执行 pair，Stage 2 做物理执行和成片。交同源第一视角、黑红四视图、腕部视频、逐帧物理证据、哈希和复现命令。 |

交接以[数据契约](../data/format.md)的源帧、物体 ID、世界变换和哈希为准。有冻结 GT 或已核验资产时，Agent 3 可按字段快速测试同一执行链。新回归产物放原仓 outputs/ 的独立运行目录，历史产物沿原路径引用。VLM 建议模块位于 `pipeline/vlm/`，模型建议用共享物理执行器复核。 [目录树和旧代码归位](mobile/LAYOUT_AND_VALIDATION.md#2-整理后的目录结构) · [GitHub、源码与权重交接](../../pipeline/dependencies/README.md)

[移动操作与五样本状态](mobile/README.md) · [长期历史经验](../archive/README.md)

## 一段视频如何经过三个模块

1. **Agent 1 建立共同的物理世界。** 公共入口调用 ras_map 和 ras_mainv3，从同源相机、深度生成场景。场景和物体共享尺度、重力和源帧；只有几何对得上，后续腕点和支撑误差才有物理意义。[场景实现](../../pipeline/agent1/)
2. **Agent 2 绑定手与物体。** 两只手分别保留观测有效性。由 EgoFound3R 提供接触候选，用物体身份和同帧证据确定接触窗；AGILE／4D-HOF 的窗口结果交给 Agent 3。无观测与真实脱离分别记录。[双手](../../pipeline/agent2/hand/) · [HOI](../../pipeline/agent2/hoi/)
3. **Agent 3 分阶段排查偏差。** Stage 0 冻结映射并做无交互 IK 跟随；Stage 1 把确认的局部接触优化写进执行包，核对窗外轨迹；Stage 2 在同一场景里连续执行，读取真实关节、物体位姿和接触。用实际离台、搬运和承重开爪验抓放。[Stage 0](../../pipeline/agent3/stage0/) · [Stage 1](../../pipeline/agent3/stage1/) · [Stage 2](../../pipeline/agent3/stage2/)

**当前两种运行方式。** 新视频通过公共入口调度各阶段，需准备样本配置、原始重定向包和接触窗原生产物。五样本回归已冻结上游输入，直接预检并执行已有 pair。两种方式分别回答“能否从观测生成目标”和“机器人能否执行该目标”。[公共入口](../../pipeline/video_to_r1.py) · [冻结回归实际调用](../../pipeline/validate_mobile_suite.py)

正式入口分别使用 pipeline/shared、pipeline/tabletop、pipeline/vlm 与 pipeline/agent1–3。移动配置在 configs/mobile；桌面和 Agent 共用 configs/tabletop 的任务。HOT3D 002078 原始包与两段接触窗已冻结于 inputs/agent3/hot3d-002078，包含网格原文件哈希及原始几何记录；002088 的 48 帧片段在 inputs/agent2/hot3d-002088。150 帧全片的观测只匹配全片。

### 修改、验证、交付

在负责该数据的 Agent 代码下修改实现，从同目录 test/checks/ 运行检查。交付者按 test/delivery/ 的说明提供本次 outputs/ 目录，接收者按源帧、坐标系、手侧或物体 ID 和文件哈希核对实际读取内容。test/REPORT.md 记录最新一次验证的输入、范围、结果与下一处阻塞。桌面与 VLM 回归独立记录。[场景测试](../../pipeline/agent1/test/REPORT.md) · [双手测试](../../pipeline/agent2/test/REPORT.md) · [移动执行测试](../../pipeline/agent3/test/REPORT.md)
