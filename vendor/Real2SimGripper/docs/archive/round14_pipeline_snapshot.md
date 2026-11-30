# Round 14 诊断快照与当时的交接计划

历史记录。现行任务见 [Agent 分工](../workflow/agent_handoffs.md)。

## 5. 三路检查后的执行顺序

| 负责人 | 下一项要交付的证据 |
| --- | --- |
| **场景** | 456、ep4、Chairbottle 分别列出 R1 实际加载的物体与承重碰撞、原片落点、落体位姿和漂移。优先验证功能所需的支撑与障碍。 |
| **手部** | 冻结 HOT3D 同源帧及标定，比较 GT、ViDiHand2 的双手与 R1 映射，单列姿态翻转、缺失段与接触确认，再验证换手源能否走公共入口。 |
| **执行** | Agent 3 用同一入口对 456、ep4、HOT3D `002078`、HOI4D 和 Chairbottle 五个样本跑全 Stage 0→1→2。接完整移动场景与真实窗口，逐样本验证实际抓放。逐样本记录原尺度可夹性和独立缩放版结果。 |

### 2026-11-25 服务器检查快照

Round 14 五个最终输出目录有物理 trace 与 verdict，本次读到的结论为 **完整通过 0/5**。HOI4D 有 16 帧双指接触，仍无实测离台确认。456、ep4 有登记接触窗，HOT3D、HOI4D、Chairbottle 的本轮 pair 未登记窗口结果。该批产物可以检验实际执行失败，尚欠五样本统一接触窗验收。456 在 `acquire_lock` 区间的目标→计划位置 P95 为 14.5 mm，目标→最终下发 FK 为 347.6 mm，优先检查计划之后的冻结、限速和下发。ep4 的目标→计划已达 239.3 mm，先查计划可达性和目标一致性。两处数据各有自己的断点，进一步归因需要相邻层的逐帧输出。Round 14 五条的 50/40 mm 物理净空门控配置实际均为 0（关闭），Chairbottle 的躯干口径为 `[35,45,18]°`，其余四条为 `[12,16,18]°`。这批结果归入诊断回放，目录中还缺同轮的视频与完整交付清单。严格联合验收应核对生效配置后复跑。检查来源为 Round 14 最终 verdict，而总报告当时最新章为 Round 13。

- [456](../../examples/r1_multicontact/runs/five-case-review/round14/456/verdict.json)、[ep4](../../examples/r1_multicontact/runs/five-case-review/round14/ep4/verdict.json)、[HOT3D](../../examples/r1_multicontact/runs/five-case-review/round14/hot3d/verdict.json)、[HOI4D](../../examples/r1_multicontact/runs/five-case-review/round14/hoi4d/verdict.json)、[Chairbottle](../../examples/r1_multicontact/runs/five-case-review/round14/chairbottle/verdict.json)。
