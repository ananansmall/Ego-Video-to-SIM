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

公开发布版在 dgx59 从 GitHub 下载后完成五条冻结回放。三条离台、两条释放，放稳 0/5。HOT3D 的首次成片遇到共享存储 EBUSY，复用 trace 重试成片和报告成功。[发布验证](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)

在 dgx59 用 96484b7 加公共修复复跑五条，预检与回放均退出 0。四条通过离台，456 通过独立支撑 1.004 秒。其余释放、碰撞与跟随问题见[本轮前后对照](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

发布 9c824e5 后在 dgx59 验证公共落座和试抬延续策略，456 放稳及 HOT3D 离台得到复现。新批次的五条物理及逐帧证据、渲染复查和待验的开爪回读补丁见 [原回归 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

单侧已张开回读在 dgx59 先通过 Chairbottle 木椅段验收，再通过五条完整执行回归。Chairbottle 独立放稳 1.000 秒，456 保持 1.004 秒，HOT3D 保持离台。发布提交为 6e3ff59。 [批次、逐帧与视频](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md#单侧开爪修正的五样本回归)

6e3ff59 的后续五样本验证中，Chairbottle 木椅 F224 真实重抓、F231 跨过 50 mm 并搬运到白椅，白椅连续承重仍未通过。456 保留放稳，HOT3D 保留离台。技术原因、五条视频和逐帧证据见 [原回归报告](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md#6e3ff59-放稳后重抓与失败分层)。

## 2026-12-01 实测落座续跑回归

五样本视频、逐帧证据和复现命令见[原批次 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。ep4 的承重释放与独立放稳通过。Chairbottle 木椅放稳退化，实验代码与证据留在对应批次，主管线保留通过木椅放稳和重抓的实现。

## 2026-12-01 从实测末态续跑落座

五条从同一入口回归，原片段下发和物理读回逐行一致。Chairbottle 保住木椅放稳与重抓，白椅新增承重后开爪与独立放稳；ep4 进入实际台面后放稳。完整证据和复现命令见[原批次 REPORT](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。

## 2026-12-01 公共抓取试抬回归

冻结五样本从同一配置串行通过运行和成片。456、Chairbottle、ep4 的实测 trace 与保留版逐字节一致，HOT3D 和 HOI4D 共用短试抬并完成承重释放。HOT3D 撤腕仍有五帧腕相机连杆碰支撑。[完整证据和命令](../../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)

[Chairbottle 工位搜索、绕行与头部可见性验收](../../../outputs/experiments/station-search-20261201.ZffjAC/REPORT.md)

[标注输入、Stage 1 两模式与已加载 pair 复核](../../../outputs/experiments/station-search-20261201.ZffjAC/REPORT.md#标注输入复核)。

## 2026-12-01 HOT3D 接触窗对照与原片回投

严格窗和带过渡的两份真实执行包均通过物理离台、搬运、承重开爪和一秒独立支撑。躯干验收另列。Chairbottle 同源原片上的 RAS 掩膜提示瓶姿或注册仍有偏差；ARCTIC 双手序列用于独立核验标注。[逐帧实测、视频和复现命令](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md)

2026-12-01，dgx59 五条实测均离台，四条在指定支撑独立放稳满 1 s。ep4 在 F827 获得授权，片尾未测到开爪。[搬运三模式视频、逐帧证据和复现命令](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md)


## 2026-12-01 Stage0.0 target, IK and jaw-axis check

Reusable check: pipeline/agent3/test/checks/stage0_kinematic_axes.py

Run from the repository root:

    /home/linzhengan/miniconda3/envs/embodiedgen/bin/python pipeline/agent3/test/checks/stage0_kinematic_axes.py --self-check
    /home/linzhengan/miniconda3/envs/embodiedgen/bin/python pipeline/agent3/test/checks/stage0_kinematic_axes.py --source outputs/experiments/registered-handoff-20261201.IRuyCNkY/regression/final-code/five.xm30zcK3 --out outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five

The self-check passed its signed/unordered-axis, package-hash mismatch and source-frame mismatch checks. The five-case run passed the package identity and FK-versus-prior consistency gate over 1,621 frames. No physics steps, Stage 1 or Stage 2 ran. In 456, six consecutive frames (129–134) preferred swapped physical pad endpoints and seven frames (128–134) had a lower local-X half-turn orientation candidate. This compares the frozen Stage0.0 retargeted target to its saved IK FK; source-hand identity, physical side and source-camera/global registration remain unverified.

Per-frame matrices, error summaries and input identities are in the [kinematic axes output](../../../outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five/stage0_kinematic_axes_REPORT.md).
