# Agent 6 测试 · 成功

分别检查相机安装位姿、同次物体是否入镜、接触细节是否可辨。每项独立给结论。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| 相机挂载 | HOT3D 的 165 行头部与腕部安装位姿均通过 URDF FK 回读，最大位置差均低于 0.001 mm。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-frustum/mounts.json) |
| 真实渲染分割 | 同次 HOT3D 的 165 行中有 117 行至少一个杯子像素。回读按同次 trace、对象和逐行投影匹配。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-frustum/coverage.json) |

[复现入口与输入要求](../../../../docs/agent6/agent6_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

两个同源回合完成预测头姿、实际头姿、目标与实际物体的逐行投影，错配 trace 被拒绝。[两个回合与复现命令](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#释放时究竟是头姿偏了还是物体偏了)

- The HOT3D and HOI4D measured head FK agreed with rendered camera orientation within 0.00008°. Mixing episodes and lower-IK sidecars was rejected. [Frame tables and reproduction](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#measured-head-fk-through-lowering-and-release)

- [释放窗光轴检查](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#同批次交叉验收)逐帧核对 HOT3D / HOI4D 相机光心固定时进入画幅的最小转角，分别为 0° 和 20.21°–20.59°。

- 双桌杯：两组同指令独立物理回放逐行通过；交叉配对负例被拒绝。[证据与复现](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)。

- 加宽杯组交付 491 个控制行，13,175 个子步按原指令独立回放。[验收与复现](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

- 短距、长距、高低桌四组用同一程序验收；短距补做 HDF5 和同驱动物理回放。[站位批次报告](../../../../outputs/experiments/mobile-station-matrix-20261204/REPORT.md)

- 双桌杯从指令 HDF5 恢复初态并重发 13,257 个物理子步。74 项读回通过，关节、物体及接触均一致。[直接回放证据](../../../../outputs/experiments/cup-waypoint-motion-20261204/a5a6/hdf5-direct-replay.json)

- HOT3D 双腕圆柱从指令 HDF5 直接回放 6,715 个子步，原物理与复跑的关节、物体和支撑冲量相同，头相机与腕相机安装读回通过。[同批复跑](../../../../outputs/experiments/observed-hand-object-20261204/neighbor-ik-ab/a5a6/comparison.json)
