# Agent 4 测试 · 成功

按父视频、支撑、扰动和实际运行分组。一个原片的多个落点计入派生回合数。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| HOI4D 基础落点变体 | 同一原片的 ±25 mm 目标均有独立承重 1 秒。相对零偏置，实测位移与指定向量分别相差 10.78 和 5.59 mm；这两次只通过落点变体的物理验证。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/REPORT.md) |
| 支撑预筛 | 两条原片的 0、±25 mm 可支撑；故意移出支撑面的 +1000 mm 均被筛除。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/support-screen/results.json) |

[复现入口与输入要求](../../../../docs/agent4/agent4_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

- 两条来源视频的构包检查通过，零偏置对照一致，四个派生目标独立，错配证据被拒绝。[同批次交叉验收](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#同批次交叉验收)

- [前桌取杯、转身、后桌放置及 40 mm 放置变体](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#单例后半链--前桌取杯转身后桌放置)（合成输入，真实 R1 仿真）。

- 短距、长距、高低桌四组用同一程序验收；短距补做 HDF5 和同驱动物理回放。[站位批次报告](../../../../outputs/experiments/mobile-station-matrix-20261204/REPORT.md)

- HOT3D 002078 冻结 E 的实测开爪姿态在 0 mm 和 +20 mm 竖直偏置下，通过独立刚体 1 秒支撑检查。移开支撑时自由下落也符合重力。此项覆盖放置支撑敏感性。[复验报告](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md) · [四项物理结果](../../../../outputs/experiments/observed-hand-object-20261204/recheck-agent2-6-8ff5a6f/a4-release-support.json)
