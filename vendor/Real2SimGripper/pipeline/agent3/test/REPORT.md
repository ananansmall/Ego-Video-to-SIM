# Agent 3 · 移动执行测试与交接

[如何运行与修改](../../../docs/agent3/agent3_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 从仓库根目录验证

~~~bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
bash pipeline/run_mobile_suite.sh check
"$PY" pipeline/agent3/test/checks/contact_merge_smoke.py
"$PY" pipeline/agent3/test/checks/stage2_contact_smoke.py
~~~

## 本次结果

五条冻结输入检查通过。HOT3D 002078 两窗重建的 pair 与基准 SHA-256 一致，窗与登记过渡之外 118 帧相等。物理 verdict 单列在本轮报告。 [实测证据](../../../outputs/portable-verification.HifBNQdI/REPORT.md)

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。

dgx59 的 R1 执行器读回同一份新 pair，150 帧、2,500 个物理子步完成。该次 HOT3D 右手双指接触为 0 帧，机器人碰支撑 46 帧，释放事件 0 个。目录交接已验，物理抓放失败；下一次从进抓取窗的指垫、物体和支撑相对位姿查起。[实际读包哈希](../../../outputs/portable-verification.HifBNQdI/hot3d-002078-150f.dgx59.YWpSGJQv/execution/physics/pair_handoff_check.json) · [物理 verdict](../../../outputs/portable-verification.HifBNQdI/hot3d-002078-150f.dgx59.YWpSGJQv/execution/physics/verdict.json)

脚本别名移除后在 dgx59 重新运行 HOT3D 002078。Stage 1 和物理执行均成功退出，执行包 SHA-256 与冻结基准一致。物理回放 150 帧、2500 子步，双指接触 0 帧，碰支撑 46 帧，释放事件 0 次。[运行日志](../../../outputs/experiments/link-cleanup.JiKHu1Rg/hot3d-002078/regression.log) · [判定](../../../outputs/experiments/link-cleanup.JiKHu1Rg/hot3d-002078/physics/verdict.json)。
