# Stage 1 · 从接触窗生成执行 pair

从冻结的 Stage 0 和原始重定向包读取源帧、手侧、物体 ID 与物体系抓姿。Agent 2 提供与原片对应的 AGILE 短窗以及原生优化文件。按窗口合并，记录窗外逐帧差分和最终 pair 的哈希，交给 Stage 2 加载。复现时同时保留原包与修正包的身份。[合并实现](../../../pipeline/agent3/stage1/merge_agile_contact_windows.py) · [公共入口及 merge_pair 阶段](../../../pipeline/video_to_r1.py) · [实际输入与命令](../../workflow/mobile/LAYOUT_AND_VALIDATION.md)
