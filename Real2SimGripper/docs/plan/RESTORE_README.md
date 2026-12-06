# Real2SimGripper 恢复 README

[模型权重下载来源、目标路径与授权要求](../../pipeline/dependencies/requirements-weights.txt)

没有原服务器或聊天记录时，从这里开始。最近有实跑证据的代码基线为 `3819834a583803181e7ad527f87cab6d7aba554f`。本恢复说明随后的文档提交也包含这份代码。

## 先找哪份文件

| 内容 | 用途 | 恢复来源 |
|---|---|---|
| 主管线、三位 Agent、桌面与 VLM 实现、脚本和配置 | 开发、改代码、运行 | 独立 GitHub 的 main，或桌面“Real2SimGripper-恢复包”ZIP |
| 五样本冻结输入、场景、轨迹、接触窗、7 号成功证据 | 复现已有结果、回归 | 恢复 ZIP 内的 inputs、docs/success 和 examples。输入清单有 324 项，GitHub 自带 323 项，ZIP 另带 ep4 原片 |
| 原片从头重建所需的上游代码、权重、模型缓存 | Agent 1/2 重建；按实际使用模块恢复 | 桌面与 dgx59 的完整依赖备份，见下文；各模块版本、安装和权重来源见 [依赖说明](../../pipeline/dependencies/README.md) |
| 已发布 Git 历史与真实测试日志 | 离线恢复版本、复核验收 | 网盘 release-3819834-closeout/ 的 published-3819834.bundle、SHA256SUMS 和验证 JSON |
| 完整历史 archive/、旧 examples/outputs、file015 旧分支与 artifacts | 查旧实现、找失败对照、重现旧实验 | 分别保存历史备份。无需把它们覆盖进新克隆；file015 的旧 HEAD 为 9aedcde，artifacts 中含多个旧批次结果与缓存 |
| 服务器原工作树及本机旧副本 | 追查未发布改动 | 服务器旧 HEAD 4119071 与发布仓不同。git status 清单只能定位改动；需要恢复未提交内容时，以实际备份文件为准 |

## 恢复与检查顺序

1. 在 Linux 新目录解开恢复 ZIP，进入 Real2SimGripper/。若从 GitHub 或 Git bundle 恢复，先取得同一版本，再从 ZIP 补 inputs/frozen/ep4/file-003.mp4。旧 Git bundle 源于浅克隆。离线恢复保留已打包历史，按本文末尾的命令登记浅克隆边界后再导入。SHA256SUMS 可用 `sha256sum -c SHA256SUMS` 校验。
2. 按根 README 准备 Python/SAPIEN 和 R1 环境。还原完整模型分卷前先读对应目录内的清单，并在新的恢复目录操作；Windows 备份应在 Linux 上解包以保留软链接。运行上游前检查外部链接目标实际存在。环境变量和凭据在新机器配置。
3. 五条样本运行 `bash pipeline/run_mobile_suite.sh check`。应看到 456、Chairbottle、ep4、HOT3D、HOI4D 五条输入校验成功。
4. 桌面例子用 `bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim`，再运行 `PYTHON="$HOME/miniconda3/envs/embodiedgen/bin/python" bash examples/tabletop/7/run_frozen_replay.sh`。环境位置按新机器调整。历史短窗漂移 2.631 mm；发布版复跑 113 帧、941 个物理子步，漂移 3.801 mm，超过 3 mm。
5. 按[根 README](../../README.md)的 HOT3D Stage 1 命令运行 merge_pair，用正式输入预期 10/10 个抓持行对齐，生成的 pair SHA-256 为 `eac9cb2bbaf1411ed296ceb12952f0b7576d537c4d2ef451e45db7be1385593d`。五样本输入通过并不等于五样本物理全部通过。

## 网盘保留顺序

优先保存恢复 ZIP 和它的 SHA-256、发布 bundle、原片及项目专用资产。只有从头做重建才需要恢复对应上游模型。归档 35 卷保存原项目 archive/，每卷至多 1 GiB；还原前按该目录的 SHA256SUMS.parts 校验 35/35。旧的 8 个残片不能替代它们。原 examples/、outputs/、weights/ 和 third_party/ 均在这 35 卷之外；确认各自逐卷哈希以后再封存源机器。

[五样本输入清单](../../inputs/release.tsv) · [成功案例与经验](../success/README.md) · [管线计划](阶段验收与后续计划.md) · [思维导图](maps/pipeline-mindmaps.pdf)

## 2026-12-02 已验证的网盘交付件

桌面文件名为 Real2SimGripper-恢复包-0ed20a5.zip（618,321,969 字节），内容固定在提交 0ed20a5。服务器同内容文件位于 /cto_studio/linzhengan/3d_ws/archive-deliveries/recovery-0ed20a5/Real2SimGripper-recovery.zip。两端的 SHA-256 同为：

    08d0fe25dd9a2a9a53a105ea47a80685cedb748a3b104715847da60a45a13f3a

ZIP 包内逐项核对了 324 个正式输入。在 dgx59 的空临时目录将 ZIP 解开后直接执行五样本 check，五条全部通过。ZIP 包含正式代码、恢复文档、成功视频及证据、五条原片、冻结数据、桌面工作副本中的第三方代码与 ffmpeg。额外模型权重、Python 环境和实验历史分卷分别保存。Qwen3.8-27B 约 52 GiB，供依赖该模型的 RAS/VLM 工作流使用；复现冻结样本不需要先启动 Qwen。

原 archive/ 的 35 卷位于独立归档目录 Real2SimGripper-archive-20261201/。恢复 Git 历史与测试凭据请使用 release-3819834-closeout/。仅当独立模型分卷与工作历史分卷各自的校验清单全部通过，才将其列为网盘备份完成。网盘上传状态由网盘客户端核对。

## 三位 Agent 与旧实验的保留范围

从新原片跑移动操作时依次核验同源场景、双手与接触窗、R1 实际执行。复用已冻结输入的五样本 check 只验证文件身份。桌面补传保留项目恢复包和成功证据；额外旧 examples/outputs 无需全量补传。已上传的 35 卷仅含旧 archive/。历史经验见 [成功与不足](../success/README.md) 及[阶段计划](阶段验收与后续计划.md)。

| 交接 | 已有证据 | 仍需验证 |
|---|---|---|
| Agent 1：ReplicateAnyScene mainv3 → 米制场景、物体和支撑 | 上游 Ego-centric-Video-to-Simulation 固定在 88405f9，仓内保留实际 RAS 源码和 replicateanyscene-local.patch。456 有 final_scene.glb。 | 接手时检查相机回投、支撑承重与移除支撑负例。 |
| Agent 2：ViDiHand2 双手 + EgoFound3R 接触 → 局部 AGILE / 4D-HOF | HOT3D 002088 历史 48 帧双手观测已验证；002078 的已有 AGILE 窗可合并成执行 pair。 | 同一片从双手观测生成经确认的接触窗，再重跑优化。 |
| Agent 3：运动学与空载跟随 → 夹爪交互 → 整段物理 | 五条冻结输入通过，HOT3D Stage 1 对齐 10/10，桌面 7 完成物理复跑。 | 同片从前两段新输出推进到物理、看夹稳与落座。桌面 7 的新短窗仍有 3.801 mm 漂移。 |

发布核对：dgx59 三个 agent 目录的 Python/Shell 文件分别为 5、8、32 个，与发布仓逐字节一致。RAS 树中项目 Python/Shell 实现也一致；GitHub 省略了 pyshims 中的 3316 个环境依赖文件，依赖版本见 [ras-pyshims.txt](../../pipeline/dependencies/ras-pyshims.txt)。精确离线恢复使用桌面恢复包或模型依赖卷。开源下载地址不能替代本项目对上游代码的修改。

[456 原片全链实跑、首个阻塞与补档范围](456-final.md)

## 从两个 Git bundle 离线恢复

旧完整 bundle 来自浅克隆，需在空仓库里先登记历史边界。以下命令已在 dgx59 的 /tmp 恢复到 f96a5f6 并通过五样本输入校验。两个路径替换为各自 bundle 的绝对路径。

```bash
git init Real2SimGripper
cd Real2SimGripper
echo 72c559515ee93f99a8d837f0e07a7984079ec0a2 > .git/shallow
git fetch /实际路径/published-3819834.bundle refs/heads/main
git checkout -b main FETCH_HEAD
git fetch /实际路径/code-since-3819834.bundle refs/heads/main
git merge --ff-only FETCH_HEAD
git rev-parse HEAD
```

从恢复 ZIP 补入 inputs/frozen/ep4/file-003.mp4 后，可运行 bash pipeline/run_mobile_suite.sh check。
## 最终交付与按需恢复模型

当前完整交付以[收尾页的三个独立 ZIP](CLOSEOUT.md#从哪里恢复)为准。先前的项目恢复 ZIP、历史归档和 456 实验证据 ZIP 保留各自的版本和用途。服务器上原有的 85 卷是整目录离线备份。其下载已停止，已传到桌面的部分无需补齐或上传。RAS 的项目修改由 GitHub 版本提供。RAS、Qwen 和其他公开权重在需要从原片重建时按[模型权重清单](../../pipeline/dependencies/requirements-weights.txt)按需获取。桌面 7 和冻结样本检查使用已有的轨迹、场景和运行依赖。

### ViDiHand2

dgx59 的 ViDiHand2 目录约 5.8 GiB。单个 vdm.safetensors 为 6,074,049,720 字节，存放视频扩散主干和 VAE 编码器。projector.safetensors 是双手解码头。仅在要重算双手 3D 时，从项目根目录下载两份 v2 权重。

```bash
hf download WANG-XIXI/ViDiHand vidihand_v2/vdm.safetensors vidihand_v2/projector.safetensors --local-dir third_party/ViDiHand2/checkpoints
```

MANO 模型获许可后按 Agent 2 文档放入 checkpoints/mano/。安装、运行和模型来源见 [ViDiHand 上游代码](https://github.com/NTUYWANG103/ViDiHand)、[官方模型卡](https://huggingface.co/WANG-XIXI/ViDiHand)与 [Agent 2 使用说明](../agent2/agent2_README.md)。