# EgoExplorer ep5 运行目录

当前代码阅读与验收见 [EgoExplorer ep5](../../../docs/EgoExplorer_ep5.md)。原片为 LeRobot 的 `file-004.mp4`，正式对照区间为全片 F303–720。运行目录后缀用于区分实验产物，历史文档中的 17 是目录序号。

## 先找当前对照和问题

- 看已完成的物理抓放，从 [烘箱对照验收](replay-oven-agile.high/visual_review/verdict.json) 进入。视频为 [左原片右四视图](replay-oven-agile.high/visual_review/source_and_sim.mp4) 和 [独立右腕](replay-oven-agile.high/visual_review/robot_fpv.mp4)。
- 查本轮起始支撑，从 [同帧深度对照](replay-oven-agile.support-high/intermediate_surface_clearance.json) 和 [统一轨迹回归](replay-oven-agile.support-high/trace_regressions.json) 进入。旧烘箱对照新增复核发现 F608–618 撤手再碰瓶。
- 查手部与抓取定位，从 [F427 右手轴诊断](replay-oven-agile.axis-high/f427_axis_semantics.json) 和 [原片抓取窗证据](replay-oven-agile.axis-high/source_grasp_geometry_diagnostic.json) 进入。此轮仍停在 AGILE 接触窗预检，尚无接入 AGILE 的完整物理轨迹。
- 对比前后结果时，先看样本源帧区间、`paired_targets.npz` 和 `exec_trace.npz` 的哈希，再看验收报告。

## 目录关系

| 目录 | 角色 | 首读文件 |
| --- | --- | --- |
| `replay-next.IGTe7N/` | 早期 F303–620 回放。验收失败，保留对照。 | [运行说明](replay-next.IGTe7N/RUN_COMMANDS.md)、[判定](replay-next.IGTe7N/refined_replay/verdict.json) |
| `replay-next.e5kCas/` | 冻结 V2，F303–720 完成物理抓放。 | [复现命令](replay-next.e5kCas/RUN_COMMANDS.md)、[判定](replay-next.e5kCas/refined_replay/verdict.json) |
| `replay-oven-agile.high/` | 在 V2 轨迹上增加门和内壁碰撞，F303–720 完成物理回放，现用作场景与控制对照。新增复核发现撤手再接触。 | [场景加载审计](replay-oven-agile.high/scene_load_audit.json)、[AGILE 接入状态](replay-oven-agile.high/stage_b_status.json) |
| `registration-keyframes.ruwkkg2l/` | 共用场景资产证据。保存 RAS 地图、配准、支撑面、烧瓶同尺度和落体探针。 | [相机配准](registration-keyframes.ruwkkg2l/registration_camera_audit.json)、[支撑面候选](registration-keyframes.ruwkkg2l/support_plane_candidates.json) |
| `agile-ep5-preflight.BmuXlp/` | AGILE 输入准备，含同源 RGB、EgoFound3R 和 MANO 拟合。 | [准备状态](agile-ep5-preflight.BmuXlp/preflight_status.json) |
| `replay-oven-agile.stageb-high/` | 手部来源切换诊断、F584 撤手后单帧和冻结 V2 局部控制试验。 | [重定向审计](replay-oven-agile.stageb-high/retarget_audit.json)、[F584 单帧结果](replay-oven-agile.stageb-high/release_anchor/metrics.json) |
| `replay-oven-agile.fill-high/` | 保留补帧、锚点和触觉证据，复核 F427 与 F499–520。 | [试验与命令](replay-oven-agile.fill-high/README.md)、[补帧审计](replay-oven-agile.fill-high/hand_provenance_summary.json) |
| `replay-oven-agile.axis-high/` | F427 手指轴和 F412–456 原始抓取定位复核。 | [抓取窗诊断](replay-oven-agile.axis-high/source_grasp_geometry_diagnostic.json)、[冻结文件哈希](replay-oven-agile.axis-high/frozen_inputs_audit.json) |
| `replay-oven-agile.support-high/` | 同帧瓶姿、深度支撑复核及跨样本轨迹验收。 | [瓶体拟合](replay-oven-agile.support-high/visible_flask_447_455.json)、[深度对照](replay-oven-agile.support-high/intermediate_surface_clearance.json)、[轨迹回归](replay-oven-agile.support-high/trace_regressions.json) |

```text
早期 F303–620 回放 → 冻结 V2 F303–720 → 烘箱碰撞对照
场景注册 / MANO 输入准备 → 重定向诊断 → 补帧溯源 → 手指轴和抓取定位复核
```

两条记录在烘箱对照上交汇。预检可以读取冻结资产和旧轨迹作比较。每次新的物理抓放以本次生成的轨迹和验收报告确认。
