# Agent 6 测试 · 失败与拒收

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| HOI4D 释放端可见性 | +25 mm 搬运朝向版，搬运可见 80/83 行，承重授权到实测开爪 0/23 行可见。释放端画面未通过。 | [同次分割与 HDF5](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/episode-audit/carry-gaze-matched.json) |
| 应拒绝的数据 · 跨运行可见性 | 旧表与另一回合的 HDF5 在第 0 行的投影中心已相差 877.4 px。检测按预期拒绝使用这份像素表。 | [负例](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/episode-audit/gaze-vs-plus25-csv.json) |

[复现说明](../../../../docs/agent6/agent6_README.md) · [验收计划](../../../../docs/plan/agent_acceptance.md)

- HOT3D F120 static endpoint prediction differed from the rendered head by 50.51°. On HOI4D the exploratory station still showed zero release frames containing the box. [Physical A/B and first divergent layer](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#measured-head-fk-through-lowering-and-release)

- 修改交付 HDF5 的第一条关节驱动后，执行器在创建回放产物并推进仿真前拒绝文件。[可执行负例](../checks/test_hdf5_drive_capture.py)

- HOT3D 圆柱释放时，B、D 的机头可见像素行数分别为 0/38、0/19。相机安装校验通过，下一轮要在实测站姿上调整取景。[分阶段相机覆盖](../../../../outputs/experiments/observed-hand-object-20261204/neighbor-ik-followup/geometry/head-coverage.json)
