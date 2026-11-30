# Agent 3 README · Stage 0/1/2

**输入**：同源视频、冻结 Stage 0 轨迹、含 paired_targets.npz 与 geometry.json 的执行包。重新生成 Stage 1 时另需原始重定向包和已确认的接触窗。

在 dgx56 原仓根目录执行：

[从项目根目录运行](../../README.md)。

check 核对五组输入，both 串行做 Stage 0 运动学预检，并用冻结的执行包回放 Stage 2。要重新合并 Stage 1，用[根 README 的 HOT3D 命令](../../README.md)。

**读取** 本次 outputs/five.*/样本/preflight/、execution/physics/ 和 execution/report/，依次看无交互跟随、实际接触与承重、逐帧误差。[代码入口](../../pipeline/validate_mobile_suite.py) · [Stage 1 格式](stage1/README.md) · [逐轮实验记录](agent3_execution_history.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent3/test/REPORT.md)
