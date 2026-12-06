# Agent 4 测试 · 失败与拒收

按父视频、支撑、扰动和实际运行分组。一个原片的多个落点计入派生回合数。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| ep4 落点增强 | 同批零偏置和 ±25 mm 均无合格独立承重窗，+25 mm 没有实际开爪，实测落点留空。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/placement/results.json) |
| Chairbottle 白椅换位 | 此批零偏置和 ±25 mm 的三回合都止于木椅，F165 授权后没有实测开爪或重抓。此批无法测量白椅换位的执行效果。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/chairbottle/summary.json) |

[复现入口与输入要求](../../../../docs/agent4/agent4_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

- HOI4D 和 ep4 共六份已归档落点回放重新评估，质量准入 0/6。单列躯干姿态评分后，HOI4D 三条仍超过搬运滑移试验门槛，ep4 三条仍缺合格独立放稳。[计划](../../../../docs/plan/camera_mobile_sim.md)

- HOT3D 002078 独立落体检查在屏蔽全部 GPU 时停在 SAPIEN RenderSystem 初始化，报 invalid PCI string，未产生物理结果。同一检查切换到可用 Vulkan 图形设备后通过。错配物理 trace 的负例另在哈希验收处被拒。[复验报告](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md)
