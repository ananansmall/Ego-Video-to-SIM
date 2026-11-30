# Agent 1 · 场景资产与物理验收

[三路交接](../workflow/agent_handoffs.md) · [阶段合同](../workflow/mobile/contract.md) · [数据格式](../data/format.md)

## 第一阶段 · 真实物体与局部物理

先复用已测的 ep4 小烧瓶、Chairbottle 瓶和支撑，尽快完成同一源帧的米制配准与验收。HOT3D 用官方对象和姿态；自采视频及缺可靠对象网格的数据，使用同帧 SAM3 掩膜和深度选取被交互物体，用 SAM3D 建网格。每个被抓、搬、推或放置的对象须有独立网格、可渲染外观、碰撞网格、6DoF 初态或观测轨迹，以及真实动态刚体。其余场景先做地板、抓放支撑、附近障碍的简化静态碰撞，远处可简化渲染。所有参与物理接触的表面都应有实际碰撞体。

用 `pipeline/agent1/reconstruct_sam3d_track.py --help` 和 `test/scene/probe_scene_floor.py --help` 查入口。真实物体落体复用 [ep4 落体脚本](../../examples/r1_multicontact/runs/five-case-review/round15/scene/ep4/scene_drop.py)。该脚本需要把仓库 `scripts/` 放入 `PYTHONPATH`，`--pose-frame` 是 pair 行号。先验起始和最终支撑，再验遮挡或跨工位中间段。最短收尾指标建议如下。

- **重力和尺度。** 空场自由落体测世界 −Z 重力，报告实测加速度与世界地板高度。已有地板探针参考 `9.81±0.05 m/s²` 与 `z=0±2 mm`。附变换、单位、尺度来源和网格包围盒尺寸。
- **源片一致性。** 在独立留出帧回投对象轮廓和承重面，报掩膜 IoU、中位和 P95 像素残差、支撑法向和物体底面高度差。附原片、三维叠加和帧号。有实测深度则报米制残差。已有预检通过只证明对应几何可承重，源片对应仍按此项验。
- **实际物理。** 使用最终物体和实际碰撞 actor 做落体正例、移开该支撑的负例。正例接触指定支撑并在意图姿态附近静止，记录最后 0.5 s 漂移及倾角。负例应离开原支撑并落到地板。用一张清单注明每个对象和静态体的文件、载入路径、位姿、场景用途和哈希。

## 后续阶段 · 完整 3D 场景

移动样本重建从抓取点经过底盘通行区域到目标支撑的连续场景，交付统一米制坐标下的三维场景、相机轨迹、场景覆盖、可通行区域、承重碰撞和避碰范围。先复用 RAS mainv3 与已有深度、相机外参和物体网格。把多视角配准、深度融合等已有代码作为后续对照候选，同一原片按覆盖率、留出帧回投误差、尺度一致性和实际通路净空比较。用相同的 Stage 2 回读验证绕障与跨工位放置。完整重建是移动主线的后续验收阶段，7 号已验收的工作台结果作为历史参考。

## 报告入口

- [场景资产交付总表](../../examples/r1_multicontact/runs/five-case-review/round15/A/REPORT.md)
- [ep4 支撑与落体](../../examples/r1_multicontact/runs/five-case-review/round15/scene/ep4/REPORT.md)
- [Chairbottle 支撑与落体](../../examples/r1_multicontact/runs/five-case-review/round15/scene/chairbottle/REPORT.md)

新报告的正文保存在对应运行目录的 `REPORT.md`，活动报告入口更新到本页。A1 最小场景和 A2 完整场景分别标记。
