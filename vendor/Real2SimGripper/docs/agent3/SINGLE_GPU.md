# 单 GPU 缓存回放与 RTX A6000 部署

目标是用同一条 R1 公共入口串行消费冻结输入，执行运动学预检、SAPIEN 物理、逐帧审计和视频渲染。RTX A6000 有 48 GB 显存。当前可用测试卡型和实测结果见下文。 [NVIDIA RTX A6000 规格](https://www.nvidia.com/en-us/products/workstations/rtx-a6000/)

## 在目标机器运行

准备 R1 和 Pink 环境、支持 NVIDIA Vulkan 的 Linux 渲染环境及 R1 机器人资产。迁移原片、Stage 0、pair、相机和场景资产，包含 geometry.json 引用的网格与碰撞体。参考项目的 [环境与资产说明](agent3_README.md) 和 [冻结清单](../../configs/mobile/mobile_suite.json)。

在项目根目录执行，修改清单和资产路径后先校验再运行。脚本默认一次只跑一个样本，并为每次运行创建独立产物目录。

```bash
export CUDA_VISIBLE_DEVICES=0
export R1_SUITE_MANIFEST=/data/r1/cached-suite.json
bash pipeline/run_mobile_suite.sh check && bash pipeline/run_mobile_suite.sh both
```

已有缓存可以直接扩充清单做批量回归。首次从原片计算 RAS、手部重建和 AGILE 的显存峰值另测，上游模型按阶段运行，产物写入缓存。

## dgx56 短测

2026-11-30，使用 dgx56 GPU 4，NVIDIA A100-SXM4-40GB。可访问环境未发现能执行这次测试的 RTX A6000，以下为 **A100 实测**。样本取 456 耳机盒 300 帧，从公共清单筛到一条，复用同一份冻结输入、物理参数和执行器。

- 输入 SHA-256 校验通过，耗时 0.09 s。Stage 0.0 预检生成了 300 帧回放、头部和右腕视频。
- Stage 2 完成 300 帧物理回放，读回 pair SHA-256 前缀 d2a39cfa。双指接触 229 帧，确认搬运 109 行，机器人碰支撑 15 帧，独立放稳未通过。
- 首次 180 s 短测时间上限在成片阶段触发。已保存最终物理 trace、verdict 和逐帧审计。随后只续跑 compose 和 report，两阶段均完成。原片对照、四视图、独立头部和右腕视频均逐帧解码为 300 帧。GPU 4 每秒采样的显存为整卡占用，起始 426 MiB，首段峰值 1,505 MiB。

证据目录位于 dgx56 的 /cto_studio/linzhengan/3d_ws/Real2SimGripper_artifacts/smoke.hwkHck23。根目录有 case.json、smoke.log 和显存采样。物理证据位于 five.fLS9J7e2/456/execution/physics。

这次实测覆盖单卡缓存回放。迁移到 A6000 后用同一份清单跑一次，即可确认目标机上的 SAPIEN 渲染、实际耗时和显存峰值。
