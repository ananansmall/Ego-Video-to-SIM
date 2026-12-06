# 桌面 7 号 · 鸭子碰撞摩擦 A/B

应用提交 `aa30ce0`。同一冻结鸭子、蓝盘、IK、夹爪和承重门控，两次分别从初态推进 113 帧、941 个物理子步。seed 7 从探索区间 [0.75, 0.95] 取到倍率 0.81476655。PhysX 碰撞形状的静/动摩擦读回分别为 1.0000 / 0.9000 和 0.8148 / 0.7333。本次默认版 trace SHA `2bbe1a19…` 复现了[便携版复跑](../../../docs/plan/validation/tabletop7-fresh-verdict.json)，漂移 3.801 mm。另存的[历史短窗展示版](../../../examples/tabletop/7/verdict.json) 为 `8d96b853…`，漂移 2.631 mm。同一 package 的两份结果应分别引用。[冻结输入及运行说明](../../../examples/tabletop/7/README.md) · [参数与版本](manifest.json) · [两版比较](comparison.json)

| 逐帧观测 | 默认版 | 摩擦扰动版 |
|---|---:|---:|
| 双指夹持时首次实际离台 | F42 | F42 |
| 首次接触蓝盘 | F93 | F93 |
| 实测开爪 | F96 | 片尾仍无开爪回读 |
| 释放后独立支撑 | 0.532 s | 0 s |
| 末 15 帧漂移 | 3.801 mm | 7.109 mm |
| 机器人碰家具帧数 | 0 | 0 |
| 原训练数据判定 | 未通过 | 未通过 |

该回合中，两版都能起夹和离台，差异出现在放置。扰动版触盘后未得到释放授权；末段漂移取自片尾窗口，不能解释为开爪后滑移。历史短窗成功样例仍保存在 7 号示例中。此次单种子用于验证材料扰动和比较方法，多种子通过率、真实材质分布及控制改进收益另验。[默认判定](tabletop-7/7/baseline/verdict.json) · [默认逐帧表](tabletop-7/7/baseline/physics_frames.csv) · [扰动判定](tabletop-7/7/perturbed/verdict.json) · [扰动逐帧表](tabletop-7/7/perturbed/physics_frames.csv)

在已安装的 R1 环境下从仓库根目录复现。测试会在新批次生成两份完整 trace 和日志。

~~~bash
"${R1_PY:?set the R1 interpreter from docs/INSTALL.md}" test/tabletop/tabletop7_friction_ab.py --seed 7
~~~
