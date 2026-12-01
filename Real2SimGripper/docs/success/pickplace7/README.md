# 7 号 · 历史桌面短程抓放验收

**结论**  
冻结回放通过原片短窗的抓取、搬运、承重释放与放稳验收。另一次追加 1 秒的续跑未通过漂移阈值。该案例用于检查交互门控和落座物理。

## 哪些部分通过

| 环节 | 证据 |
| --- | --- |
| 夹住并离台 | 首次双指接触 F38，F42 实际离台。 |
| 桌面短程搬运 | F42–92 共 51 帧均有双指接触，最大平移滑移 0.072 mm。基座短程实际移动约 0.185 m。 |
| 蓝盘承重后开爪 | F93–95 连续三帧承重冲量高于各自阈值，F96 实测开爪，无提前实测开爪。 |
| 短窗放稳 | 连续独立支撑 0.532 s，高于原验收 0.5 s。末 15 帧漂移 2.631 mm，低于原验收 3 mm。审计记录无重新触碰、无碰地和家具。 |
| 移除支撑的负例 | 在 F93–112 仍有双指接触，目标支撑冲量为 0，全程无释放授权、无实测开爪。这验证了承重门的拒绝条件。 |

## 哪些部分超线或缺证据

- **失败，延长运行的漂移。** 追加 30 帧后仍独立支撑，末 15 帧三维漂移 **11.275 mm**，超过该试验 **3 mm** 门槛。短窗稳定和长尾稳定是两个验收测量。[续跑 verdict](../../../examples/pickplace7-mobile-grasp/settle-1s.boSXv8/refined_replay/verdict.json)
- **范围，桌面短程。** 原始正例验证桌面局部动作，不含跨工位路线和重复抓取。原 trace 审计核实物理事件。窗外轨迹误差与完整自碰分类仍按现行 Stage 2 口径另验。

[高清关键帧](keyframes.png) · [左原片右四视图](source_and_sim.mp4) · [独立右腕](robot_fpv.mp4) · [冻结逐帧审计](../../../archive/test-runs/tabletop/pickplace7-audit.tv5izS/audit.json) · [无支撑负例](../../../examples/pickplace7-mobile-grasp/no-support.mqk5ho/T4_COUNTEREXAMPLE.json) · [准备器](../../../examples/pickplace7-mobile-grasp/prepare_pickplace7.py) · [回放实现](../../../examples/pickplace7-mobile-grasp/replay_paired_scene_new.py)

## 复现时保留的经验

先以双指持续接触和物体实测离台确认抓稳，再核对搬运时物体系滑移。落盘时用连续承重授权开爪，并用移除蓝盘的对照复核门控。记录开爪后的观察时长和漂移；本例的原片短窗与追加一秒各有单独判定。重新运行的命令和结果边界见[冻结物理示例](../../../examples/tabletop/7/README.md)。
