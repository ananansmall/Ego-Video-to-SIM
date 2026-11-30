# Agent 1 README · 场景

**输入**：同一段 RGB 原片、类别配置；RAS 使用本地模型和相机地图。**输出**：运行目录的 ras/final_scene.glb 和 ras/coordinate_alignment.json。用于物理时还需核对交互物体的网格、动态刚体、支撑和碰撞。

在 dgx56 原仓根目录，用 456 的已保存类别跑 8 帧场景示例：

[从项目根目录运行](../../README.md)。

[地图导出代码](../../pipeline/agent1/export_ras_map.py) · [交互物体重建](../../pipeline/agent1/reconstruct_sam3d_track.py) · [场景验收与历史记录](agent1_scene_notes.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent1/test/REPORT.md)
