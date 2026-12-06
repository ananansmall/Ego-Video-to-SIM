> 新机器请先阅读 [安装指南](../../docs/INSTALL.md)。以下历史运行记录中的服务器路径仅用于追溯。

# 发布与外部依赖

[模型权重下载来源、目标路径与授权要求](requirements-weights.txt)

Real2SimGripper 发布包包含项目自己的 Stage 0／1／2、PhysX 回放、相机渲染、AGILE／4D-HOF 调用脚本、环境版本和复现命令。任务只需要一份输入配置、一个场景与物体包和一条源帧时间轴。历史 A/B 样本配置留在测试目录。

| 依赖 | 用途和取得方式 |
| --- | --- |
| GalaxeaManipSim | Stage 2 的 R1 URDF、网格和传感器标定。按 [固定版本](sources.tsv) 拉取，用 `R1_ASSET_DIR` 指向其 R1 资产。 |
| ReplicateAnyScene、VGGT-Omega、SAM3、SAM3D-Objects | 需要从视频重建场景时按锁定版本准备。已有场景、轨迹和网格时直接进入 Stage 0。 |
| [ViDiHand2](https://github.com/NTUYWANG103/ViDiHand) | Agent 2 的双手 3D 主输入。入口为 `vidihand_v2/inference.py`，使用 V2 权重。见下方已跑通的同片推理。 |
| [EgoFound3R](https://github.com/MINT-SJTU/EgoFound3R) | Agent 2 的接触候选来源，3D 轨迹用于原片拟合对照。正式交互窗绑定手侧、物体和源帧证据。 |
| [AGILE](https://github.com/aim-uofa/AGILE)、[4D-HOF](https://github.com/TAMU-Visual-AI/4D-HOF) | Agent 2 的短窗手物姿态后端，通过 [调用入口](../agent2/hoi/run_hoi.sh) 运行。Agent 3 Stage 1 将已注册结果转换成 R1 执行 pair。AGILE 保留上游研究许可，4D-HOF 由上游原仓库取得。 |
| SAPIEN、SciPy、Pink | [物理环境](requirements-r1-physics.txt) 和 [Pink 单独环境](requirements-pink-worker.txt)。SAPIEN 和 SciPy 用于公共全身 IK 与物理执行。固定站位 Pink 目前来自已验证的实验。 |

dgx56 原工程的 third_party/ 已有正在调用的上游源码，weights/ 和各上游预期目录含配套权重。加载 [原仓环境路径](../portable_env.sh) 后，已有 pair 只需 R1 资产及物理／渲染环境。仅检出 Git 源码时，按[版本锁](sources.tsv)与[取源码命令](fetch_source.sh)准备对应组件和权重。安装独立解释器后设置 R1_PY、PINK_PYTHON、RAS_PY、EF3R_PY、VIDIHAND2_PY、AGILE_PYTHON、HOF_PYTHON。迁移到新服务器时在目标机配置 Linux NVIDIA/Vulkan 和 CUDA/Python 运行环境。

原始源码链接、版本和项目里的适配入口见 [版本锁](sources.tsv)。AGILE 上游许可随其检出保留。 取源码脚本在检出锁定版本后应用随仓的适配补丁。RAS 使用实测的 VGGT-Omega 路径，基础 VGGT 与 VGGT4D 路径不属于本轮验收。源码发布含补丁，运行需另行准备模型权重和 Python/CUDA 环境。目标机需要可用的 ffmpeg。


## RoboTwin 与 4D-HOF 运行组件

RoboTwin 上游是 [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)，原仓使用提交 ea8b21121ebb3cd201ff5b3fe361944ac94eda3f 的 envs 源码子集，并保留上游 LICENSE。R1 已有独立 SAPIEN 入口，实际从这里加载场景原语。原仓的旧 envs 路径为兼容链接。仅检出源码的目标机可在空路径按同一提交检出该子集：

```bash
source pipeline/portable_env.sh
robo="$R1_EXTERNAL_DIR/RoboTwin"
test ! -e "$robo" || exit 1
git init "$robo"
git -C "$robo" remote add origin https://github.com/RoboTwin-Platform/RoboTwin.git
git -C "$robo" fetch --filter=blob:none --depth 1 origin ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
git -C "$robo" sparse-checkout init --cone
git -C "$robo" sparse-checkout set envs
git -C "$robo" checkout --detach FETCH_HEAD
```

4D-HOF 的 dgx56 实测使用 Torch 2.7.0+cu128。老 GLIBC 环境可使用 third_party/4D-HOF/vendor/ 里的本机编译 torch-scatter 2.1.2 wheel。其他 Python 或 CUDA 组合按同目录源码包重编译；torchdiffeq 0.2.5 和 spconv 从选用的 HOF Python 环境安装。常规启动入口使用 HOF_PYTHON 选择已安装的软件环境。

## ViDiHand2

公共原片入口默认先运行 EgoFound3R，再运行 [Agent 2 的 ViDiHand2 适配器](../agent2/hand/run_vidihand2.py)。ViDiHand2 使用同片外部标定内参，或 EgoFound3R 估计内参，并按实际 RGB 尺寸换算。输出保留全段左右手的位姿观测和有效掩码、原始接触 logits 及接触候选。关节重排为腕点和五指 OpenPose 顺序，接触仍由 EgoFound3R 提供。 [公共入口](../video_to_r1.py) · [ViDiHand2 固定提交](sources.tsv)

### 环境和权重

从 Real2SimGripper 根目录执行。ViDiHand2 用独立 Python 3.10/CUDA 环境。推理依赖由固定提交的上游 requirements.txt 提供。

```bash
bash pipeline/dependencies/fetch_source.sh ViDiHand2
export VIDIHAND2_ROOT="$PWD/third_party/ViDiHand2"
conda create -n vidihand2 python=3.10 -y
conda activate vidihand2
python -m pip install -r "$VIDIHAND2_ROOT/requirements.txt"
export VIDIHAND2_PY="$(command -v python)"

hf download WANG-XIXI/ViDiHand vidihand_v2/vdm.safetensors vidihand_v2/projector.safetensors \
  --local-dir "$VIDIHAND2_ROOT/checkpoints"
mano=$(hf download --repo-type dataset WANG-XIXI/EgoHandBench \
  baselines/wilor/official/checkpoints/mano/MANO_RIGHT.pkl)
install -Dm644 "$mano" "$VIDIHAND2_ROOT/checkpoints/mano/MANO_RIGHT.pkl"
```

模型以本地权重离线推理。V2 的关节输出跳过额外 MANO 拟合，模型内部计算仍会加载 MANO_RIGHT.pkl。EgoFound3R 的运行环境、EgoFound3R.pt 和 VGGT-Omega 权重按其固定提交文档准备。公共入口使用 EF3R_ROOT、EF3R_PY，EgoFound3R.pt 放在 EF3R_ROOT/checkpoints/。R1_PY 指向本项目的 Python。 [ViDiHand2 权重](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v2) · [EgoFound3R 安装和权重](https://github.com/MINT-SJTU/EgoFound3R/blob/37ace4044e9c1fba84570a76b90c5c07de3a6377/README.md)

### 原片入口和 HOT3D 缓存复现

给新原片生成相机系双手与接触候选。输入使用针孔成像，鱼眼视频先和内参一起校正。两个模型由同一入口依次运行，继承所选 GPU。已有 RAS 地图和重力对齐文件时，加上 register 阶段会生成 registration/registered_hands.npz 和米制相机外参。只复现旧的 EgoFound3R 3D 可显式传 --hand-source egofound3r。

```bash
CUDA_VISIBLE_DEVICES=0 "$R1_PY" pipeline/video_to_r1.py \
  --video "$VIDEO" --out "$RUN" --stages ef3r vidihand2
```

dgx56 原仓的 HOT3D 002088 官方标定已校正。下面运行 ViDiHand2 两次检查冷、热缓存，EgoFound3R 收据按同源 MP4 的 SHA-256 校对。带哈希的收据可随同原片换路径使用。

```bash
source pipeline/portable_env.sh
REF="$PWD/inputs/agent2/hot3d-002088"
mkdir -p "$PWD/outputs"
RUN=$(mktemp -d "$PWD/outputs/vidihand2-cache.XXXXXXXX")
mkdir -p "$RUN/ef3r"
cp "$REF/ef3r/inference_output.pt" "$RUN/ef3r/"
for pass in cold warm; do
  "$R1_PY" pipeline/video_to_r1.py --video "$REF/002088_rgb_rectified.mp4" --out "$RUN" --stages vidihand2 || break
done
```

首次应显示 ran，再运行应显示 skipped_identity_match。缓存索引核对源片、EgoFound3R 输入、适配器、模型配置和权重文件身份，同时核对三个输出的哈希。可用 --cache-index 和 --register-cache 将已核验的结果登记给另一运行目录。输出如下。

- prediction.npz 保留 ViDiHand2 原生相机系关节、左右手有效标记和源帧。
- hand_observations.npz 保存重排后的双手 3D（米）、内参、源帧时间和独立的 contact_valid、contact_candidate。候选阈值是 EgoFound3R 接触概率 0.5；物体 ID 与正式交互窗由后续证据确认。
- inference_summary.json 和 .pipeline/vidihand2.identity.json 记录输入身份、有效帧计数与输出哈希。

### 2026-11-30 短测

HOT3D 002088 共 150 帧。ViDiHand2 左右手各 150 帧有效，EgoFound3R 左 43、右 108 帧候选，与同片历史记录一致。最终缓存键下，首次执行 19.77 s，原目录重跑 0.49 s，三个输出的 SHA-256 完全一致。另一个运行目录用 `--register-cache` 恢复三份文件，实测状态为 `restored_from_cache`。真实推理使用 dgx56 的单张 A100，复用已有 EgoFound3R 和外部内参。运行日志在 dgx56 仓外 `Real2SimGripper_artifacts/vidihand2-cache.981sHJAV`。另用已知相似变换构造的 RAS 注册输入验证米制坐标和接触字段，此检查覆盖注册代码，真实场景重建与 Stage 0–2 仍由后续回归验收。

## 数据和验收工具参考

- [HOT3D 官方工具](https://github.com/facebookresearch/hot3d) 提供官方手、物体和相机数据读取及鱼眼投影。用于 Agent 2 的双手回投与 Agent 3 的冻结 GT 快测。
- [HOI4D 官方说明](https://github.com/leolyliu/HOI4D-Instructions) 用于按序列核对相机、手和物体标注。当前本地纸盒片的缺项记录在[五样本核查](../../docs/workflow/mobile/LAYOUT_AND_VALIDATION.md#6-双手输入与阶段0快测)。
- 项目自己的 VLM 站位指导、模型服务与旧实验脚本有[独立归位表](../../docs/workflow/mobile/LAYOUT_AND_VALIDATION.md#vlm-旧代码归位)。

### 在指定解释器中核验物理回放

使用仓内两份固定版本清单检查实际启动回放与 Pink 的 Python。检查命令会打印逐包版本并在缺包或不一致时返回非零。Chairbottle 的运行环境对照可见[整段复现记录](../../outputs/experiments/agent3-station-20261203/REPORT.md#固定物理环境后的整段对照)。

```bash
check=pipeline/agent3/test/checks/check_replay_runtime.py
"$R1_PY" "$check" pipeline/dependencies/requirements-r1-physics.txt
"$PINK_PYTHON" "$check" pipeline/dependencies/requirements-pink-worker.txt
```

可选的双腕取景实验还在物理进程中使用同 Python ABI 的 Pinocchio 2.7.0。切换整个物理解释器会同时改变 IK 等依赖。单独运行 Pink 的进程继续使用其独立依赖清单。
