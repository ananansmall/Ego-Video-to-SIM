# Agent 5 测试 · 成功

每个 HDF5 配该次的 trace、实际加载的 pair、相机、视频时轴和事件。物理失败回合也应能忠实回读。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| 站位与机头实验的八份 episode | HOI4D 五份、HOT3D 三份分别通过 94/94 项回读。可打开含实际未开爪的 HOT3D 回合，对照其 events 与视频。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-gaze/readback.json) |
| 历史双工位 episode | 桌面到木椅、重抓和白椅放置都在同一回合，637 行包含 45 行片尾观察。 | [打开记录](../../../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md) |

[复现入口与输入要求](../../../../docs/agent5/agent5_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

**八份独立回读。** 同批复核八份 HDF5，各自与已发布的回读记录一致。

[hoi4d / carry-frustum](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/carry-frustum/readback.json) · [hoi4d / carry-gaze](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/carry-gaze/readback.json) · [hoi4d / gaze](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/gaze/readback.json) · [hoi4d / minus25-carry-gaze](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/minus25-carry-gaze/readback.json) · [hoi4d / zero-carry-gaze](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/zero-carry-gaze/readback.json) · [hot3d / carry-frustum](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-frustum/readback.json) · [hot3d / carry-gaze](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-gaze/readback.json) · [hot3d / control](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/control/readback.json)

- HOI4D +25 派生包的 XY 变体完成 94/94 读回核对，269 行，承重授权和实测开爪分别对应 F177、F185。同支撑访问内的事件关联回归通过。[读回记录](../../../../outputs/experiments/agent3-station-20261203/hoi4d/xy-test/candidate/readback.json)

- Chairbottle 四份新物理 episode 各通过 103 项回读检查。开爪授权、实测开爪和任务结果分别保留。[证据](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#chairbottle-双腕物理复跑)

- [双桌杯任务](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)：基线、40 mm 落点变体和两次独立回放各 169 行，三路相机与实测关节、物体、支撑逐行读回。

- 加宽杯组交付 491 个控制行，13,175 个子步按原指令独立回放。[验收与复现](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

- 短距、长距、高低桌四组用同一程序验收；短距补做 HDF5 和同驱动物理回放。[站位批次报告](../../../../outputs/experiments/mobile-station-matrix-20261204/REPORT.md)

- HOT3D 双腕圆柱同次执行的观测 HDF5 通过 94 项读回，344 行含 45 行片尾续跑。训练资格按物理跟随与限位检查。[Episode 与指令包](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#同一物理-b-的-episode-与回放)
