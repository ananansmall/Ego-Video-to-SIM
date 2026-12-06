# 怎么读一次运行的输出

安装后的首次桌面回放写入 `examples/tabletop/7/portable-rerun/`。移动五样本批跑按单卡手册设置 R1_RUN_ROOT 后，终端打印 `Run output: …/outputs/regression/five.XXXXXXXX`。复制这一行给出的目录，后续查看该批次，避免与上一次结果混用。历史大视频随恢复包交付；GitHub 内可直接查看[桌面 7 历史视频](../examples/tabletop/7/source_and_sim.mp4)和[发布验收记录](../docs/plan/validation/)。

发布代码的 CPU 检查另存于 `regression/release-check.<运行编号>/`。按文件名前缀找负责 Agent，输入与结果的解释见[本次发布记录](regression/release-20261203/REPORT.md)。五条实际物理对照按[样本与变体](experiments/mobile-iteration-20261203/REPORT.md)保存。

## 按任务读文件

| 位置（相对五样本批次目录） | 内容 | 能回答的问题 |
|---|---|---|
| suite.json | 本批使用的清单 | 哪五条、哪份输入参与了运行？ |
| results.json、各样本/result.json | 执行路径、退出状态、阻塞原因 | 跑的是预检、历史冻结回放，还是新 pair？没进入下游时首先读 promotion_blockers。 |
| 样本/preflight/ | 运动学回放和逐帧误差 | 同一源帧上，原目标和 FK 是否对得上？单独运行 physics 跳过此预检。 |
| 样本/stage1/、样本/stage2-package/ | 新目标路径中的接触合并包、执行包和交接清单 | 哪个窗改了目标，实际传给回放器的是哪份包？这些目录随相应阶段成功生成。 |
| 样本/execution/physics/ | verdict.json、multicontact_trace.npz、contact_replay_frames.csv；成片后有 source_and_sim.mp4、four_views.mp4、robot_head.mp4、robot_wrist.mp4 | 实际何时夹起、承重和开爪？是否滑落或碰撞？用源帧号对照视频和 trace。 |
| 样本/execution/report/ | 轨迹、下发和 IK/FK 的逐帧报告 | 从哪一层开始出现位置或朝向误差？ |

**实际读一条。** 从终端复制本次绝对路径，按提示粘贴。下面用 456 演示，同样适用于其他样本。

~~~bash
read -r -p '本次 Run output 路径: ' BATCH
"$R1_PY" -m json.tool "$BATCH/456/result.json"
if test -f "$BATCH/456/execution/physics/verdict.json"; then
  "$R1_PY" -m json.tool "$BATCH/456/execution/physics/verdict.json"
fi
~~~

`historical_regression_replay` 表示选择了冻结包；`fresh_stage1_stage2_ran` 表示进入新包执行路径。两者都要一起看 physics_pipeline_exit、verdict 和逐帧表。出现 `blocked_stage1_contact` 时查看 Stage 1 的 confirmed_rows 与 aligned_rows；出现 `blocked_stage2_identity` 时检查 pair、执行初值和已批准关节轨迹的身份。[批跑实现](../pipeline/validate_mobile_suite.py)

## 该保存到哪里

复现所需的稳定输入放 inputs/；参数与选样清单放 configs/。使用[五样本入口](../README.md)产生的批次放 outputs/regression/；单窗、相机或算法 A/B 另建 outputs/experiments/ 下的独立运行目录。逐帧表和失败阶段保留在当次样本目录。选入 examples/ 的代表结果注明输入版本和成功范围；已有历史资产按[恢复说明](../docs/plan/RESTORE_README.md)查找。工程目录职责见[目录约定](../docs/workflow/repository_layout.md)。

历史归档中的 five.oCmEMws5 是五样本冻结批次，stage1-hot3d.Josjl7BU 是单窗合并与执行，hot3d-layout-cpu.Ybadt6 是读取已有 trace 的成片检查。恢复这些包时沿用其自带的报告和原始运行命令。
