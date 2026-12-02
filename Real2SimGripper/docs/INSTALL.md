# 新服务器安装与运行

本说明针对 Linux、NVIDIA GPU 和支持 Vulkan 的驱动。所有相对路径以 Real2SimGripper 项目根目录为准。需要能够访问 Conda、PyPI、GitHub 和所需模型的发布地址。不同 CUDA 和驱动组合须按相应上游的安装文档选择。

## 取得代码和输入

```bash
git clone --branch release/real2sim-pipeline-20261202 --single-branch https://github.com/ananansmall/Ego-Video-to-SIM.git
cd Ego-Video-to-SIM/Real2SimGripper
```

本分支收录 R1 代码、修改版 RAS 和项目使用的 RoboTwin 代码。权重、Python 环境和 ep4 原片需另行准备。恢复 ZIP 中的 ep4 原片放入 `inputs/frozen/ep4/file-003.mp4`。各输入与校验信息见 [输入说明](../inputs/README.md)。Linux 文件系统上解包，确保软链接可用。

## R1 物理和桌面例子

安装 Miniconda 或兼容的 Conda，确认 `nvidia-smi` 可见 GPU，并按系统安装 ffmpeg 和 NVIDIA Vulkan 驱动。使用项目依赖创建环境。

```bash
conda create -n r1-physics python=3.10 -y
conda activate r1-physics
python -m pip install -r pipeline/dependencies/requirements-r1-physics.txt
source pipeline/portable_env.sh
export R1_PY="$(command -v python)"
export PYTHON="$R1_PY"
bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim
bash examples/tabletop/7/run_frozen_replay.sh
bash pipeline/run_mobile_suite.sh check
```

桌面物理需要可创建 SAPIEN 渲染设备。五样本 check 检查冻结输入及哈希。Pink 单独环境使用 Python 3.12 与 `pipeline/dependencies/requirements-pink-worker.txt`，安装后将 `PINK_PYTHON` 指向该环境中的 Python。

## 原片重建所需模块

各组件按 [固定源码版本](../pipeline/dependencies/sources.tsv) 安装。项目适配补丁由 `fetch_source.sh` 在下载缺失源码时应用。仓内已有源码时，它会核验快照。

```bash
for component in ReplicateAnyScene VGGT-Omega SAM3 SAM3D-Objects EgoFound3R ViDiHand2 AGILE 4D-HOF; do
  bash pipeline/dependencies/fetch_source.sh "$component"
done
```

分别按照各上游 README 在独立 Conda 环境安装其 Python、CUDA 和编译依赖。运行前将 `RAS_PY`、`EF3R_PY`、`VIDIHAND2_PY`、`AGILE_PYTHON`、`HOF_PYTHON` 指向对应环境的 Python。环境路径因机器而异。已安装 Conda 环境可使用 `conda run -n ENV_NAME which python` 查询。

ViDiHand2 的源码和安装参见 [官方仓库](https://github.com/NTUYWANG103/ViDiHand)。在其 Python 环境安装 requirements 后，在项目根目录执行：

```bash
hf download WANG-XIXI/ViDiHand vidihand_v2/vdm.safetensors vidihand_v2/projector.safetensors --local-dir third_party/ViDiHand2/checkpoints
```

MANO 需按发布方许可取得，放至 `third_party/ViDiHand2/checkpoints/mano/MANO_RIGHT.pkl`。EgoFound3R、SAM3、SAM3D、VGGT-Omega、AGILE、4D-HOF、CLIP 的权重来源、目标位置和权限要求见 [权重清单](../pipeline/dependencies/requirements-weights.txt)。从原片做 RAS 时按其上游文档配置场景模型、相机模型、语义模型和 GPU 环境。

## 启动顺序与结果

按根 [README](../README.md) 先检查输入和桌面例子，再执行 Agent 1 场景、Agent 2 双手及接触窗、Agent 3 Stage 0/1/2。新原片需提供同源的配置、重定向包和接触证据，具体参数见各 Agent 的 README。输出按运行写入 `outputs/`。完整的新视频到物理抓放链尚未在全新服务器端到端验证，请以各阶段日志为准。

## 验证状态

冻结桌面 7、HOT3D Stage 1 和五样本输入检查曾在 Linux 上验证。上述从零安装命令尚未在全新机器完整执行，模型版本、GPU 驱动和上游许可可能影响安装。
