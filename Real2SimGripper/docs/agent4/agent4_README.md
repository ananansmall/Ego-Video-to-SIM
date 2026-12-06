# Agent 4 · 仿真增强与换位

从已有物理回合生成一个可独立验收的变体。 [运行命令](#先复现一个布局) · [阶段职责与交接](../plan/deepplan/agent4_sim_augmentation.md)

## 调用效果与验收

### 通过示例 · 白椅换位仍完成抓放

Chairbottle 白椅沿世界 X 移动 +50 mm，仍完成重抓和两次独立承重。 [原证据](../../outputs/experiments/mobile-iteration-20261203/chairbottle/layout/corrected/verdict.json)

![Agent 4 通过示例 · 白椅换位仍完成抓放](../../outputs/showcase/agents/agent4/success.gif)

### 失败或拒收示例 · 取景变体未完成

HOI4D 仅启用取景目标的变体，未确认搬运和实测开爪。 [原证据](../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/gaze/physics/verdict.json)

![Agent 4 失败或拒收示例 · 取景变体未完成](../../outputs/showcase/agents/agent4/failure.gif)

[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

## 到哪里看验收结果

[成功](../../pipeline/agent4/test/success/README.md) · [失败与拒收](../../pipeline/agent4/test/failure/README.md)。同一回放按具体指标分别登记。原视频、HDF5 和逐帧证据保留在原批次。

从 Agent 3 接收同一物理回合的初态、场景、冻结 pair、控制配置、trace 和 verdict。这里改变一个条件，检验原任务在改变后能否完成。代码按实验放在 [test/pipeline](../../test/pipeline/chairbottle_support_variant.py) 和 [test/tabletop](../../test/tabletop/tabletop7_light_ab.py)。

**[A4.1 · 单视频扩量与跨视频复用](a4_1/README.md)** 提供落点与布局变体的方案、计时口径和版本选择。

## 先复现一个布局

从仓根使用已安装的发布检查环境。此命令复制输入到新目录，白椅沿世界 X 平移 0.05 m，更新外观、碰撞和以该支撑为目标的轨迹行，并校核瓶系抓姿。产物含新 package 和记录变更的 JSON。

~~~bash
mkdir -p outputs/experiments
batch=$(mktemp -d "$PWD/outputs/experiments/a4-chair.XXXXXXXX")
"${R1_PY:-python3}" test/pipeline/chairbottle_support_variant.py \
  --source-package inputs/frozen/chairbottle/package --output-package "$batch/package" --dx-mm 50
~~~

核对 `$batch/variant_manifest_portable.json` 的父、新 pair SHA、平移量和目标行。CPU 检查到这里结束。要评物理，需用 R1 环境分别从两个初态推进，将新 trace、视频和两次放置分开登记。已发布的 +50 mm 布局保住了木椅重抓及白椅独立承重；试验仅覆盖该支撑与这一个位移。[实测、复现与视频](../../outputs/experiments/mobile-iteration-20261203/REPORT.md#白椅换位后原任务能否重新求解)

## 交给执行 Agent

> 以已发布 Chairbottle 与 +50 mm 变体为正对照，先跑零改动重复，再选一项有依据的新布局变化。登记变体 ID、父回合、支撑 ID、单位、方向和变更后的输入哈希。若改公共代码，应从几何中的支撑身份和局部坐标计算变化。只改光照时复用相同物理状态；改支撑、起点或摩擦时恢复初态并重新积分。每个工位记录到站、实际抬升、滑移、承重授权、开爪、独立放稳和碰撞，包括第一个失败工位。将变体与基线的清单、trace 和媒体交 Agent 5。用同一初态复现后，再增加扰动范围和种子。

[增强实验设计、门槛和资源条件](../plan/deepplan/agent4_sim_augmentation.md) · [如何给增强打分](../plan/deepplan/evaluation.md)
