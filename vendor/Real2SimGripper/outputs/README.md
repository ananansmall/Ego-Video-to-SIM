# 怎么读一次运行的输出

[目录归属、正式回归与实验怎么放](../docs/workflow/repository_layout.md)

先看效果用[三类代表结果](../examples/README.md)。要定位哪一层出了问题，进入完整运行。

| dgx56 上的目录 | 对应任务 | 建议先打开 |
| --- | --- | --- |
| outputs/five.oCmEMws5/ | 五个样本的冻结回归；同目录还保留 Agent 1、2 的模块检查 | [实际清单](../outputs/five.oCmEMws5/suite.json) · [分样本程序退出记录](../outputs/five.oCmEMws5/results.json) |
| outputs/stage1-hot3d.Josjl7BU/ | 单独检验 HOT3D 的接触窗合并，以及新 pair 的物理回放 | [新 pair 来源清单](../outputs/stage1-hot3d.Josjl7BU/pair/agile_pair_manifest.json) · [实际执行判定](../outputs/stage1-hot3d.Josjl7BU/physics/verdict.json) |
| outputs/hot3d-layout-cpu.Ybadt6/ | 复用已有 trace 的 CPU 成片与报告检查 | [合成 MP4](../outputs/hot3d-layout-cpu.Ybadt6/source_and_sim.mp4) · [报告日志](../outputs/hot3d-layout-cpu.Ybadt6/report.log) |

### 五样本目录的阅读顺序

以 ep4 为例；其他样本使用同一层级。

1. **预检。** [preflight/stage0_0_replay.mp4](../outputs/five.oCmEMws5/ep4/preflight/stage0_0_replay.mp4) 和同目录 stage0_0_frame_errors.csv 展示无交互 IK 跟随。
2. **物理。** [execution/physics/source_and_sim.mp4](../outputs/five.oCmEMws5/ep4/execution/physics/source_and_sim.mp4) 对照原片，robot_head.mp4、robot_wrist.mp4 是独立相机。用 [verdict.json](../outputs/five.oCmEMws5/ep4/execution/physics/verdict.json) 和同目录 contact_replay_frames.csv 核对双指接触、离台与释放。完整物理回读在 multicontact_trace.npz。
3. **误差。** [execution/report/trajectory_errors.csv](../outputs/five.oCmEMws5/ep4/execution/report/trajectory_errors.csv) 配合 issued_commands_per_frame.csv 与 ik_fk_per_frame.csv 查目标、下发、求解从哪一层开始偏。

five 后缀由 mktemp 生成，每次运行有自己的目录。程序正常结束和抓放物理通过分别记录。部分历史失败文件在原路径保留链接，主体已归档。下载代码后，需先运行或复制对应运行包才能打开服务器产物。
