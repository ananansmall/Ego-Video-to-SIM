# 发布与外部依赖

Real2SimGripper 发布包包含项目自己的 Stage 0／1／2、PhysX 回放、相机渲染、AGILE／4D-HOF 调用脚本、环境版本和复现命令。任务只需要一份输入配置、一个场景与物体包和一条源帧时间轴。历史 A/B 样本配置留在测试目录。

| 依赖 | 用途和取得方式 |
| --- | --- |
| GalaxeaManipSim | Stage 2 的 R1 URDF、网格和传感器标定。按 [固定版本](sources.tsv) 拉取，用 `R1_ASSET_DIR` 指向其 R1 资产。 |
| ReplicateAnyScene、VGGT-Omega、SAM3、SAM3D-Objects | 需要从视频重建场景时按锁定版本准备。已有场景、轨迹和网格时直接进入 Stage 0。 |
| [ViDiHand2](https://github.com/NTUYWANG103/ViDiHand) | Agent 2 的双手 3D 主输入。入口为 `vidihand_v2/inference.py`，使用 V2 权重。见下方已跑通的同片推理。 |
| [EgoFound3R](https://github.com/MINT-SJTU/EgoFound3R) | Agent 2 的接触候选来源，3D 轨迹用于原片拟合对照。正式交互窗绑定手侧、物体和源帧证据。 |
| [AGILE](https://github.com/aim-uofa/AGILE)、[4D-HOF](https://github.com/TAMU-Visual-AI/4D-HOF) | Agent 2 的短窗手物姿态后端，通过 [调用入口](../agent2/hoi/run_hoi.sh) 运行。Agent 3 Stage 1 将已注册结果转换成 R1 执行 pair。AGILE 保留上游研究许可，4D-HOF 由上游原仓库取得。 |
| SAPIEN、SciPy、Pink | [物理环境](requirements-r1-physics.txt) 和 [Pink 单独环境](requirements-pink-worker.txt)。SAPIEN 和 SciPy 用于公共全身 IK 与物理执行。固定站位 Pink 目前来自已验证的实验。 |

dgx56 的 `external/` 是实际 checkout，发布源码时由 [取源码命令](fetch_source.sh) 重建。权重、MANO、数据集、环境目录和旧实验视频按复现需求单独准备。已有 pair 的运行只需要 R1 资产和物理／渲染环境。可用 `bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim` 取基础资产。

原始源码链接、版本和项目里的适配入口见 [版本锁](sources.tsv)。AGILE 上游许可随其检出保留。


## ViDiHand2

公共原片入口默认先运行 EgoFound3R，再运行 [Agent 2 的 ViDiHand2 适配器](../agent2/hand/run_vidihand2.py)。ViDiHand2 使用同片外部标定内参，或 EgoFound3R 估计内参，并按实际 RGB 尺寸换算。输出保留全段左右手的位姿观测和有效掩码、原始接触 logits 及接触候选。关节重排为腕点和五指 OpenPose 顺序，接触仍由 EgoFound3R 提供。 [公共入口](../video_to_r1.py) · [ViDiHand2 固定提交](sources.tsv)

### 环境和权重

从 Real2SimGripper 根目录执行。ViDiHand2 用独立 Python 3.10/CUDA 环境。推理依赖由固定提交的上游 requirements.txt 提供。

```bash
bash pipeline/dependencies/fetch_source.sh ViDiHand2
export VIDIHAND2_ROOT="$PWD/external/ViDiHand2"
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

dgx56 已有的 HOT3D 002088 官方标定片段可直接复用原 EgoFound3R 收据。下例运行 ViDiHand2 一次，再在同一输出目录验证缓存。其他机器需要从测试资产目录迁移同一视频及 EgoFound3R 收据。收据内含原片绝对路径。换机器时保留该路径或为新路径重算 EgoFound3R。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
export R1_PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
export VIDIHAND2_ROOT=/cto_studio/linzhengan/mano_ws/ViDiHand
export VIDIHAND2_PY=/cto_studio/linzhengan/home/miniconda3/envs/vidihand/bin/python
export CUDA_VISIBLE_DEVICES=7  # 按 nvidia-smi 选择空闲卡
REF="$PWD/examples/r1_multicontact/runs/five-case-review/round3/hot3d"
RUN=$(mktemp -d "$(realpath ../Real2SimGripper_artifacts)/vidihand2-cache.XXXXXXXX")
mkdir -p "$RUN/ef3r"
ln -s "$REF/ef3r/inference_output.pt" "$RUN/ef3r/inference_output.pt"
set -o pipefail
for pass in cold warm; do
  "$R1_PY" pipeline/video_to_r1.py --video "$REF/002088_rgb_rectified.mp4" \
    --out "$RUN" --stages vidihand2 | tee "$RUN/$pass.log" || break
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
- [HOI4D 官方说明](https://github.com/leolyliu/HOI4D-Instructions) 用于按序列核对相机、手和物体标注。当前本地纸盒片的缺项记录在[五样本核查](../../docs/mobile/LAYOUT_AND_VALIDATION.md#6-双手输入与阶段0快测)。
- 项目自己的 VLM 站位指导、模型服务与旧实验脚本有[独立归位表](../../docs/mobile/LAYOUT_AND_VALIDATION.md#vlm-旧代码归位)。
