# 三类代表结果

| 方向 | 建议先看 | 证据与边界 |
| --- | --- | --- |
| 桌面操作 | [7 号原片与仿真](tabletop/7/source_and_sim.mp4) · [右腕](tabletop/7/robot_fpv.mp4) | [逐帧物理](tabletop/7/physics_frames.csv)。原窗口独立支撑 0.532 秒，延长运行末 15 帧漂移 11.275 mm。[验收说明与原始证据](../docs/success/pickplace7/README.md) |
| Agent 指导实验 | [Agent 选工具录像](agent/video-ab/cmp_agent.mp4) · [同轮全局参考](agent/video-ab/cmp_global.mp4) | 录像来自较早的选工具 A/B。另一次受控实验中，显示和隐藏 GT 分别在第 2、5 次评测找到最终候选，两组最终指标相同。[显示 GT](agent/gt-ab/with_gt_evaluations.json) · [隐藏 GT](agent/gt-ab/without_gt_evaluations.json) · [该次原始报告](../archive/legacy-root/results/dual_arm/ik_agent_20261022/REPORT.md) |
| 移动操作历史正例 | [456 冻结版原片与仿真](mobile/456-frozen/source_and_sim.mp4) · [右腕](mobile/456-frozen/robot_fpv.mp4) | 实际离台、跨工位搬运、承重开爪、独立支撑 1.836 秒。[逐帧物理](mobile/456-frozen/physics_frames.csv) · [成功范围和轨迹误差](../docs/success/456/README.md) |

## 移动操作五样本

公共代码使用 Stage 0、1、2。下表来自同一批五样本冻结输入的执行回读。release_events 为记录的释放事件数；单次释放尚不能证明多次重抓和末态放稳。每个目录还放有独立头部和右腕 MP4。Chairbottle 另有[同源相机渲染](mobile/chairbottle/source_camera_sim.mp4)。

| 样本 | 画面 | 确认离台 | 释放事件 | 机器人碰支撑帧数 | 关节限位通过 | 数据 |
| --- | --- | --- | ---: | ---: | --- | --- |
| 456 | [456 四视图](mobile/456/source_and_sim.mp4) | True | 0 | 15 | True | [逐帧](mobile/456/contact_replay_frames.csv) |
| ep4 | [ep4 四视图](mobile/ep4/source_and_sim.mp4) | True | 1 | 0 | False | [逐帧](mobile/ep4/contact_replay_frames.csv) |
| hot3d | [hot3d 四视图](mobile/hot3d/source_and_sim.mp4) | False | 0 | 81 | False | [逐帧](mobile/hot3d/contact_replay_frames.csv) |
| hoi4d | [hoi4d 四视图](mobile/hoi4d/source_and_sim.mp4) | False | 0 | 3 | True | [逐帧](mobile/hoi4d/contact_replay_frames.csv) |
| chairbottle | [chairbottle 四视图](mobile/chairbottle/source_and_sim.mp4) | True | 1 | 0 | True | [逐帧](mobile/chairbottle/contact_replay_frames.csv) |

[完整运行与命令记录](../outputs/five.oCmEMws5/) · [五样本运行命令](../README.md) · [公共输入清单](../configs/mobile/mobile_suite.json)

## 放置与归档

- inputs/ 保留正式输入；outputs/ 保留按运行编号生成的完整证据。examples/tabletop、agent、mobile 只收选定版本的可直接打开的文件。新增结果须注明输入版本、原运行位置、证明了什么及未达标项。
- 桌面选 7 号基线。Agent 保留同轮比较与受控搜索记录。移动操作保留一次已验证的历史正例和同批五样本，以便比较同一公共入口的表现。
- 单帧截图、重复扫描、中间缓存和范围外样本进入 archive/。失败且能解释当前断点的结果在代表目录只保留一份，原始失败证据见 archive/failed-runs/。
- examples 下其余旧样本目录是既有代码和报告使用的资产来源。归档历史保留在 archive/sample-history/；历史 ep3、ep5 等路径保有兼容链接。独立复制展示文件不会改变原始验收包。
