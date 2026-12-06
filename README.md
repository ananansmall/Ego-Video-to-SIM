# Ego-Video-to-SIM

从第一人称操作视频到机器人仿真的项目集合。将 HaWoR 手部重建与 RAS 场景重建融合，实现人手操作到 R1 机器人仿真的完整映射。

## 移动操作完整源码发布

[全流程编号与验收](combination/docs/VIDEO_TO_R1_PIPELINE.md)

[下载本分支 ZIP](https://github.com/ananansmall/Ego-Video-to-SIM/archive/refs/heads/release/real2sim-pipeline-20261202.zip) · [运行入口和示例](Real2SimGripper/README.md) · [数据与权重恢复](Real2SimGripper/docs/plan/RESTORE_README.md)

本仓的 [Real2SimGripper/](Real2SimGripper/) 是独立仓 [agent456@53e741b](https://github.com/ananansmall/Real2SimGripper/tree/53e741b65efdaf1964b964e5ffc06080b9803f12) 的源码副本。这里包含六个 Agent 的代码、配置、测试、计划和复现脚本，也保留了已有冻结输入和桌面例子。下载父仓即可取得这些实际文件。上游版本与项目补丁见[依赖说明](Real2SimGripper/pipeline/dependencies/README.md)。模型按文档下载。

[RoboTwin 实验扩展及恢复命令](integrations/RoboTwin/README.md)收录独立工作树新增的六个脚本和一份配置。

父仓同步保留 combination 的双手跟踪、R1 渲染与左右手重定向配置，以及它们使用的 libs/GalaxeaManipSim。顶层 HaWoR 和 ReplicateAnyScene 是父仓历史流程的子模块。移动操作实际使用[仓内 RAS 源码](Real2SimGripper/third_party/ReplicateAnyScene/mainv3.py)。

```bash
git clone --branch release/real2sim-pipeline-20261202 --single-branch https://github.com/ananansmall/Ego-Video-to-SIM.git
cd Ego-Video-to-SIM/Real2SimGripper
# 按恢复说明补入 ep4 原片后检查五个样本
bash pipeline/run_mobile_suite.sh check
```

## 快速开始

```bash
# 克隆（含子模块）
git clone --recursive https://github.com/ananansmall/Ego-Video-to-SIM.git
cd Ego-Video-to-SIM

# 一键初始化
bash scripts/setup.sh

# 运行管线
cd combination
python 00_run_pipeline.py --hawor-dir <path> --ras-dir <path>
```

## 父仓流程目录

| 目录 | 说明 |
|--------|------|
| [combination/](combination/) | 完整仿真管线：场景对齐 → SAPIEN 渲染 → 物理仿真 → 视频对齐 |
| [pv_retargeting/](pv_retargeting/) | PV 重定向：R1 机器人手部跟踪与单臂跟随 |

## R1 Chairbottle 验收

以下为独立仓历史验收材料，随 [Chairbottle 验收快照](https://github.com/ananansmall/Real2SimGripper/tree/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827) 发布。使用有子仓访问权限的 GitHub 账号打开文件。

- [Chairbottle 统一验收报告](https://github.com/ananansmall/Real2SimGripper/blob/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827/examples/r1_multicontact/runs/pixel-umi-ear-20261118/REPORT.md)
- [整段黑红四视图](https://github.com/ananansmall/Real2SimGripper/blob/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827/examples/r1_multicontact/runs/pixel-umi-ear-20261118/moving_views_joint_seat/moving_views.mp4)
- [独立机器人第一视角](https://github.com/ananansmall/Real2SimGripper/blob/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827/examples/r1_multicontact/runs/pixel-umi-ear-20261118/moving_views_joint_seat/r1_body_fpv.mp4)
- [独立右腕](https://github.com/ananansmall/Real2SimGripper/blob/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827/examples/r1_multicontact/runs/pixel-umi-ear-20261118/moving_views_joint_seat/r1_wrist_fpv.mp4)

## 依赖

### 本地依赖 (libs/)

| 库 | 来源 | 用途 |
|------|------|------|
| `dex_retargeting` | [dexsuite/dex-retargeting](https://github.com/dexsuite/dex-retargeting) | 手部到机器人夹爪映射 |
| `galaxea_sim` | [OpenGalaxea/GalaxeaManipSim](https://github.com/OpenGalaxea/GalaxeaManipSim) | RelaxedIK + R1 机器人模型 |
| `position_retargeting` | dex-retargeting/example | MANO 手部模型层 |

### pip 安装

```bash
pip install numpy opencv-python sapien torch joblib pytransform3d tqdm trimesh scipy natsort matplotlib imageio-ffmpeg
```

### 上游项目

| 项目 | 用途 |
|------|------|
| [HaWoR](https://github.com/ubc-vision/HaWoR) | 手部重建 |
| [ReplicateAnyScene](https://github.com/ubc-vision/ReplicateAnyScene) | 场景重建 |
| [MANO](https://mano.is.tue.mpg.com/) | 手部网格模型 |

## 路径管理

`combination/path_config.py` 统一管理所有依赖路径，不使用硬编码绝对路径：

```python
# 在 combination/*.py 中使用:
from path_config import setup_sys_path, GALAXEA_SIM_PATH
setup_sys_path()  # 自动配置 sys.path
```

## 故障排除

| 问题 | 解决方案 |
|------|---------|
| `ModuleNotFoundError: dex_retargeting` | `git submodule update --init --recursive` |
| `ModuleNotFoundError: relaxed_ik_solver` | 检查 `libs/galaxea_sim/` 是否存在 |
| 硬编码路径错误 | 已统一改为相对路径，通过 `path_config.py` 管理 |

## 发布分支说明

`main` 与 `release/real2sim-pipeline-20261202` 发布同一父仓提交。父仓的 `Real2SimGripper/` 是普通目录，`vendor/Real2SimGripper` 是指向它的仓内相对链接。复制基线固定为独立仓 `agent456` 的 `53e741b65efdaf1964b964e5ffc06080b9803f12`，两个仓分别维护各自的 Git 历史。

父仓同步该基线除 `outputs/` 外的全部跟踪文件。实验目录中的源码、补丁和文字报告也按原相对路径同步，保留此前父仓已发布的结果。完整 GIF、视频、NPZ、HDF5 及依赖这些记录的整套发布验收从[独立仓的固定版本](https://github.com/ananansmall/Real2SimGripper/tree/53e741b65efdaf1964b964e5ffc06080b9803f12)或[归档恢复说明](Real2SimGripper/docs/plan/RESTORE_README.md)恢复。父仓适合安装、源码开发和用随仓输入进行检查，版本更新以独立仓为准。

在新服务器上使用本分支时，请从 [Real2SimGripper 新服务器安装指南](Real2SimGripper/docs/INSTALL.md) 开始，按需安装环境和下载模型权重，并按输入说明准备数据。顶层 HaWoR 和 ReplicateAnyScene 子模块用于父仓历史流程。
