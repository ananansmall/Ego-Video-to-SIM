# Agent 5 测试 · 失败与拒收

每个 HDF5 配该次的 trace、实际加载的 pair、相机、视频时轴和事件。物理失败回合也应能忠实回读。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| 应拒绝的数据 · HOT3D 时轴错一行 | 给读入时刻注入 66.67 ms 偏移，媒体字节不变。导出拒绝，独立检查返回 1，失败项为 media.source_and_sim.playback_time。该负例的检测通过。 | [打开记录](../../../../outputs/regression/five-intake-20261202/hot3d/episode/negative-pts-one-row.json) |

[复现入口与输入要求](../../../../docs/agent5/agent5_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)
