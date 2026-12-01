# 双手和接触交付

按 [Agent 2 使用命令](../../../../docs/agent2/agent2_README.md)从同一原片运行。改双手观测或注册进 pipeline/agent2/hand/，改接触窗适配进 pipeline/agent2/hoi/。用 checks/check_observations.py 核对原片哈希、源帧、时间和手侧。

交给 Agent 3 的观测包应保留左右手有效性、坐标系和米制单位。EgoFound3R 候选与已确认接触窗分开登记。进入 Stage 1 的窗还需物体 ID、手侧、同源配准、原生优化结果和哈希。只跑了双手观测时，在报告里明确注册和窗优化的状态。每次推理结果写入独立 outputs/ 目录。
