# Ego-Video-to-SIM

从第一人称操作视频到机器人仿真的项目集合。将 HaWoR 手部重建与 RAS 场景重建融合，实现人手操作到 R1 机器人仿真的完整映射。

## 移动操作完整源码发布

[全流程编号与验收](combination/docs/VIDEO_TO_R1_PIPELINE.md)

[下载本分支 ZIP](https://github.com/ananansmall/Ego-Video-to-SIM/archive/refs/heads/release/real2sim-pipeline-20261202.zip) · [运行入口和示例](Real2SimGripper/README.md) · [数据与权重恢复](Real2SimGripper/docs/plan/RESTORE_README.md)

本分支收录独立仓完整发布树 `6a5b708`，包含项目使用的 RAS mainv3、RoboTwin envs、三个 Agent、桌面和 VLM 实验代码。上游版本与项目补丁见[依赖说明](Real2SimGripper/pipeline/dependencies/README.md)。模型按文档下载。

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

## 子模块

| 子模块 | 说明 |
|--------|------|
| [combination/](combination/) | 完整仿真管线：场景对齐 → SAPIEN 渲染 → 物理仿真 → 视频对齐 |
| [pv_retargeting/](pv_retargeting/) | PV 重定向：R1 机器人手部跟踪与单臂跟随 |

## R1 Chairbottle 验收

本次报告和媒体随 [Real2SimGripper 子模块](https://github.com/ananansmall/Real2SimGripper/tree/50ee6bfe2983bb3bdafe34eb5b1ef599a92f3827) 发布。使用有子仓访问权限的 GitHub 账号打开文件。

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

`release/real2sim-pipeline-20261202` 保存 Ego-Video-to-SIM 的项目改动，以及完整的 `Real2SimGripper/` 源码树。移动操作实际使用的 RAS、RoboTwin 环境代码和三个 Agent 的管线均位于该目录。独立 RoboTwin 实验脚本见 `integrations/RoboTwin/`。该分支保留独立仓库版本 `6a5b708`。本次发布将父仓 `main` 和发布分支同步到同一提交。

在新服务器上使用本分支时，请从 [Real2SimGripper 新服务器安装指南](Real2SimGripper/docs/INSTALL.md) 开始，按需安装环境和下载模型权重，并按输入说明准备数据。顶层 HaWoR 和 ReplicateAnyScene 子模块用于父仓历史流程。
