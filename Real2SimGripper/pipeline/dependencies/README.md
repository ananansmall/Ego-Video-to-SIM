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

- [官方 GitHub](https://github.com/NTUYWANG103/ViDiHand) 的固定提交为 `23cf80c292f2fb2db20caa1dee96516a63ee30a7`。源码锁的组件名称是 `ViDiHand2`，取出的工作目录为 `external/ViDiHand2/`。dgx56 已可用的 checkout 在 `/cto_studio/linzhengan/mano_ws/ViDiHand`。
- [官方 V2 权重](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v2) 是 `vdm.safetensors` 和 `projector.safetensors`。已跑通的 checkout 在 `checkpoints/vidihand_v2/` 有这两份文件。权重按官方来源准备，源码锁管理 Git checkout。
- [现有推理代码](../../examples/r1_multicontact/runs/five-case-review/vidihand2/hot3d-002088.4H9h9Gyv/run_vi.py) 从已校准 RGB 与 `K` 读取精确源帧，用 `load_model()` 和 `fit_mano=False` 导出 `prediction.npz`。验证片 HOT3D 002088 输出 150 行、两侧各 21 关节，左右有效各 150 帧。保留相机系米制双手 3D、源帧、手侧与有效掩码，再按 Agent 1 世界注册交给 Stage 0。 [该片证据与完整复现](../../examples/r1_multicontact/runs/five-case-review/vidihand2/hot3d-002088.4H9h9Gyv/REPORT.md)
- 当前确认的是单片已有适配和同帧回投。把该接口接进 `pipeline/agent2/hand/` 公共生产入口、ep4 双手交接和五样本回归仍待验收。HOT3D 002078 的执行快测可直接使用官方双手与相机。

已有镜像的 dgx56 可从本地创建固定版本 checkout。其他环境执行同一命令并省略最后的镜像路径，从源码锁登记的 GitHub 获取。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
bash pipeline/dependencies/fetch_source.sh ViDiHand2 /cto_studio/linzhengan/mano_ws/ViDiHand
```

直接复跑已有 002088 推理时，使用带本地权重的 checkout：

```bash
REPO=/cto_studio/linzhengan/3d_ws/Real2SimGripper
CASES="$REPO/examples/r1_multicontact/runs/five-case-review"
MODEL=/cto_studio/linzhengan/mano_ws/ViDiHand
VPY=/cto_studio/linzhengan/home/miniconda3/envs/vidihand/bin/python
RUN_ROOT=/cto_studio/linzhengan/3d_ws/Real2SimGripper_artifacts
mkdir -p "$RUN_ROOT"
OUT=$(mktemp -d "$RUN_ROOT/vidihand2-002088.XXXXXXXX")
cd "$MODEL"
GPU=0  # 按 nvidia-smi 选择空闲 GPU
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$MODEL" HF_HUB_OFFLINE=1 \
  "$VPY" -u "$CASES/vidihand2/hot3d-002088.4H9h9Gyv/run_vi.py" \
  "$CASES/round3/hot3d" "$OUT"
```

## 数据和验收工具参考

- [HOT3D 官方工具](https://github.com/facebookresearch/hot3d) 提供官方手、物体和相机数据读取及鱼眼投影。用于 Agent 2 的双手回投与 Agent 3 的冻结 GT 快测。
- [HOI4D 官方说明](https://github.com/leolyliu/HOI4D-Instructions) 用于按序列核对相机、手和物体标注。当前本地纸盒片的缺项记录在[五样本核查](../../docs/mobile/LAYOUT_AND_VALIDATION.md#6-双手输入与阶段0快测)。
- 项目自己的 VLM 站位指导、模型服务与旧实验脚本有[独立归位表](../../docs/mobile/LAYOUT_AND_VALIDATION.md#vlm-旧代码归位)。
