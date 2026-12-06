# 什么时候用 test/

发布检查从 [run_release_smoke.sh](pipeline/run_release_smoke.sh) 进入，运行方法与依赖见[仓库 README](../README.md#从发布分支开始)。逐项证据写入新建的 `outputs/regression/release-check.*/`，三个上游/执行 Agent 和三个下游 Agent 各用现有测试代码。

五样本正式运行从 [run_mobile_suite.sh](../pipeline/run_mobile_suite.sh) 进入。[调度代码](../pipeline/validate_mobile_suite.py)先调 [Stage 0 运动学预检](../pipeline/agent3/stage0/stage0_render.py)，通过 Stage 1 身份检查后用 [video_to_r1.py](../pipeline/video_to_r1.py) 加载本次执行包，调用 [Stage 2 物理执行器](../pipeline/agent3/stage2/replay_multicontact.py)。显式使用 `--regression-replay` 时加载冻结 pair。Stage 1 重新合并时用 [merge_agile_contact_windows.py](../pipeline/agent3/stage1/merge_agile_contact_windows.py)。

| test 子目录 | 哪种情况下用 | 代表文件 |
| --- | --- | --- |
| pipeline/、Agent 3 test/checks/ | 单查报告汇总、接触窗合并与交接 | [汇总检查](pipeline/run_summary_smoke.py) · [接触窗检查](../pipeline/agent3/test/checks/contact_merge_smoke.py) |
| Agent 1 test/checks/、stage2_ab/ | 场景地板探针或执行策略 A/B | [地板探针](../pipeline/agent1/test/checks/probe_scene_floor.py) · [对照代码](stage2_ab/) |
| tabletop/ | 历史桌面基线审计 | [7 号审计](tabletop/audit_pickplace_trace.py) |
| history/ee17/ | 早期 EgoExplore 17 号漏斗样本，单查姿态、重力时钟、接触或腕部画面 | [姿态](history/ee17/ee17_posture.py) · [接触事件](history/ee17/ee17_contact_events.py) |
| legacy_mocap/ | 复现旧 mocap 的分段、批处理、参数扫描和碰撞诊断 | [旧批处理](legacy_mocap/mocap_batch.py) |

ee17 和 legacy_mocap 均供历史复现，当前五样本的公共入口不调用这两组。新增测试按被验证的模块归类，实测 trace、视频和 verdict 写入当次 outputs/。[结果怎么读](../outputs/README.md)

迁移核查覆盖 ee17/、legacy_mocap/ 中全部 Python 文件。ee17_agile_evidence 仍引用姿态与 FPV 工具；mocap_multibatch 与 agile_queue 使用旧批处理函数。与共享模块同名的 legacy_mocap/cb_large_range_sim.py 用于历史实验。Stage 0/2 的场景导入从 pipeline/shared/ 解析。保留这些检查至三条正式流程在隔离环境验收以后。

场景地面探针和 Stage 1 两项回归的实现随所属 Agent 放入 pipeline/agentN/test/checks/。根 test/scene 和 test/stage1 的旧别名已移除。各组的可运行命令、交付字段和最近结果见 [Agent 1](../pipeline/agent1/test/REPORT.md)、[Agent 2](../pipeline/agent2/test/REPORT.md)、[Agent 3](../pipeline/agent3/test/REPORT.md)。
