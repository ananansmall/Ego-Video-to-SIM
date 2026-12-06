# 新服务器安装与运行

只核对发布内容，可先用一个 CPU 环境完成 [覆盖 Agent 1–6 的发布检查](../README.md#从发布分支开始)，依赖见 [requirements-release-checks.txt](../pipeline/dependencies/requirements-release-checks.txt)。这条路径能读回已发布的物理数据。运行新的物理、渲染或模型推理时，再按本页相应环境安装。


## 最快从哪里开始

下面所有命令使用 Linux Bash，工作目录为含 `pipeline/` 和 `inputs/` 的 Real2SimGripper 根目录。已有 Ego-Video-to-SIM 时进入其 `Real2SimGripper/` 子目录即可。单独下载可以执行：

~~~bash
git clone --depth 1 --branch agent456 --single-branch https://github.com/ananansmall/Real2SimGripper.git
cd Real2SimGripper
~~~

| 今天要回答的问题 | 环境 | 对应实现与通过证据 |
|---|---|---|
| 下载是否完整、入口能否记录失败？ | 系统 Python 3，零新增环境、零 GPU | [公共入口](../pipeline/video_to_r1.py)和[失败传播测试](../test/pipeline/run_summary_smoke.py)。桌面 9 项 SHA 匹配，测试打印 PASS。 |
| 五条冻结数据齐不齐？ | 系统 Python 3，零新增环境 | [清单核对器](../pipeline/validate_mobile_suite.py)校验文件、配置哈希、引用网格与碰撞体。干净克隆需另补 ep4 原片。 |
| 移动抓放的接触窗是否真的写入新 pair？ | 复用 R1 环境；此例只做 Stage 1 合并 | [合并实现](../pipeline/agent3/stage1/merge_agile_contact_windows.py)消费仓内已有 AGILE 结果，生成 pair、来源清单和逐帧差分。 |
| 这台机器能否实际运行物理？ | 同一 R1 环境 + NVIDIA Vulkan | [桌面 7 入口](../examples/tabletop/7/run_frozen_replay.sh)读取冻结 IK，[回放器](../examples/tabletop/7/replay_frozen.py)推进动态刚体并记录双指与支撑接触。 |
| 移动机器人能否根据新目标完成抓放？ | R1；当前五样本默认物理配置另用 Pink worker | [五样本清单](../configs/mobile/mobile_suite.json)启用 `--pink-acquire-ik`，[接近抓取求解器](../pipeline/agent3/stage2/pink_acquire.py)通过 PINK_PYTHON 启动子进程。 |

### A · 系统 Python 先做快速检查

~~~bash
sha256sum -c examples/tabletop/7/FROZEN_INPUTS.sha256 &&
R1_PY="$(command -v python3)" python3 test/pipeline/run_summary_smoke.py
~~~

预期看到九个 OK 和最后一行 PASS。中间的阶段失败和退出码是测试刻意产生的，用来验证失败会覆盖旧成功记录并阻止后续物理执行。这个命令只产生临时测试文件。

五样本完整检查使用：

~~~bash
R1_PY="$(command -v python3)" bash pipeline/run_mobile_suite.sh check
~~~

成功时最后一行是 `Checked 5 cases: files and configured SHA-256 digests match`。只读检查会继续检查队列中的其余样本，并在任一样本失败时返回 2；正式回放在所选输入全部通过后才创建批次目录。缺少 `inputs/frozen/ep4/file-003.mp4` 时，根据[输入说明](../inputs/README.md)恢复授权原片并核对 SHA。只想验证桌面 7 或 HOT3D 接触窗时，可直接进行 B、C；这两个例子都不读取 ep4。

### B · 复用一个 R1 环境做真实物理

先激活已有的 Python 3.10 R1 环境。下面的导入检查通过，就使用这个解释器。新机器可用 `nvidia-smi` 和 `vulkaninfo --summary` 核对 GPU 与 NVIDIA Vulkan 设备；单张 RTX A6000 对应索引通常为 0。

~~~bash
python -c 'import sys, numpy, scipy, imageio, cv2, trimesh, sapien.core; print(sys.version, sys.executable)'
~~~

如果还没有合适环境，首次只建这一个。已经有专用的 Python 3.10 环境但缺包时，在该环境里执行最后一行即可。

~~~bash
conda create -y -n r1-physics python=3.10
conda activate r1-physics
python -m pip install -r pipeline/dependencies/requirements-r1-physics.txt
~~~

在同一终端执行：

~~~bash
source pipeline/portable_env.sh
export R1_PY="$(command -v python)"
export PYTHON="$R1_PY"
export CUDA_VISIBLE_DEVICES=0
bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim &&
bash examples/tabletop/7/run_frozen_replay.sh &&
"$R1_PY" -m json.tool examples/tabletop/7/portable-rerun/verdict.json
~~~

桌面 7 使用 `inputs/tabletop/7/frozen/ik_plan.npz`，因此可以跳过 Pink 和所有上游模型。先检查本轮的 `frames`、`physics_substeps` 和 `physics_frames.csv`，再从 `training_data_pass` 看抓放质量。运行后目录里有新 trace 与判定；仓内展示视频来自历史运行。Vulkan 建场失败时先检查驱动和容器图形设备可见性。

### C · 用同一环境验证移动管线 Stage 1

下面只执行已配准的 HOT3D 002078 抓放窗合并。原片、原始重定向包、Stage 0 轨迹及 AGILE 原生结果均随仓提供，整个试验使用 B 中的 R1_PY。每次在独立输出目录运行。

~~~bash
mkdir -p outputs/experiments
RUN="$(mktemp -d "$PWD/outputs/experiments/hot3d-merge.XXXXXXXX")"
"$R1_PY" pipeline/video_to_r1.py \
  --video inputs/frozen/hot3d/hot3d_002078_214camera.mp4 \
  --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz \
  --retarget-package inputs/agent3/hot3d-002078/original \
  --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json \
  --contact-windows-only --out "$RUN" --stages merge_pair &&
"$R1_PY" -m json.tool "$RUN/pair/agile_pair_manifest.json"
~~~

用清单里的 `pair_sha256` 对照 `sha256sum "$RUN/pair/paired_targets.npz"`。逐帧表 `pair/handoff_frames.csv` 标出源帧、是否在窗外、指垫位姿变化及命令是否一致。窗外行应保持一致。此例消费已有窗口并输出新目标；物体离台、承重和放稳需要后续的物理回读才能验证。

### D · 需要执行新的移动抓姿时，再启用 Pink

R1 依赖清单固定 Python 3.10、NumPy 1.26.4；Pink worker 清单固定 Python 3.12、NumPy 2.4.6。现有发布把两套依赖放在不同进程。复用已有 Pink 解释器即可；新建方法在[单卡手册](agent3/SINGLE_GPU.md)。完整单次 HOT3D 交接还要传 `--execution-events`，生成执行初值，命令见[Agent 3 手册](agent3/r1_replay_setup.md)。五样本串行使用 `physics 1` 复核历史包，或 `both 1` 验新的运动学与接触窗。[批跑脚本](../pipeline/run_mobile_suite.sh)

## 修改代码时，从哪一层开始读

| 想查的行为 | 读代码的顺序 | 最快的复核 |
|---|---|---|
| 为什么某阶段被跳过、为何没继续跑 | [video_to_r1.py](../pipeline/video_to_r1.py) 的 _stage_identity、_blocked_reason、_stage_command；对照本次 .pipeline/summary.json | A 的失败传播测试。修改生产者逻辑后另建 RUN 再测，避免旧产物掩盖变化。 |
| 手轨迹或相机从哪里来 | [ViDiHand2 适配](../pipeline/agent2/hand/run_vidihand2.py) → [同源注册](../pipeline/agent2/hand/register_video_observations.py)。查看 hand_observations.npz 和 registration.json | 已有同片观测就先核对源帧、手侧、坐标与注册状态。确需重算双手时再按[Agent 2 手册](agent2/hand_hoi_setup.md)配对应模型。 |
| 哪些接触帧改变了夹爪目标 | [AGILE 窗口执行](../pipeline/agent2/hoi/run_agile_window.py)负责计算修正；[merge_agile_contact_windows.py](../pipeline/agent3/stage1/merge_agile_contact_windows.py)负责把已保存的修正写入 R1 pair | 跑 C 并读 handoff_frames.csv。若 C 通过而抓不起来，再查下游。 |
| 为什么新目标能或不能进物理 | [validate_mobile_suite.py](../pipeline/validate_mobile_suite.py) 的 promotion_blockers、validate_case → [执行交接](../scripts/analysis/prepare_execution_handoff.py) → [R1 回放器](../pipeline/agent3/stage2/replay_multicontact.py) | 在已装 NumPy 的 R1 环境执行下方交接单测；真实抓放再执行 D。 |

~~~bash
"$R1_PY" -m unittest discover -s test/pipeline -p 'test_validate_mobile_suite_handoff.py' -v
~~~

## 原片重建所需模块

以下仅用于需要重算原片观测或场景的任务。A、B、C 均可跳过本节。需要重算哪个阶段，就按[固定版本表](../pipeline/dependencies/sources.tsv)准备相应模块。已有源码时，fetch_source.sh 核对快照；缺失时获取固定提交并应用项目补丁。

| 重算任务 | 取哪些源码 | 指向现有兼容解释器的变量 |
|---|---|---|
| 双手 + 接触观测 | EgoFound3R、ViDiHand2 | EF3R_PY、VIDIHAND2_PY |
| 接触窗的原生修正 | AGILE；同窗比较 4D-HOF 时再加 4D-HOF | AGILE_PYTHON、HOF_PYTHON |
| 场景与物体重建 | 按[Agent 1 手册](agent1/scene_setup.md)准备 ReplicateAnyScene、VGGT-Omega、SAM3、SAM3D-Objects | RAS_PY |

例如，只重算双手和接触观测时：

~~~bash
for component in EgoFound3R ViDiHand2; do
  bash pipeline/dependencies/fetch_source.sh "$component" || exit 1
done
~~~

这些变量接收 Python 可执行文件路径。已安装的 Conda 环境可用 `conda run -n 环境名 which python` 查询。各上游的 CUDA 与依赖版本按其发布说明配置；各模型共用同一 Python 环境的兼容性尚未实测。

ViDiHand2 的源码和安装参见 [官方仓库](https://github.com/NTUYWANG103/ViDiHand)。在其 Python 环境安装 requirements 后，在项目根目录执行：

```bash
hf download WANG-XIXI/ViDiHand vidihand_v2/vdm.safetensors vidihand_v2/projector.safetensors --local-dir third_party/ViDiHand2/checkpoints
```

MANO 需按发布方许可取得，放至 `third_party/ViDiHand2/checkpoints/mano/MANO_RIGHT.pkl`。EgoFound3R、SAM3、SAM3D、VGGT-Omega、AGILE、4D-HOF、CLIP 的权重来源、目标位置和权限要求见 [权重清单](../pipeline/dependencies/requirements-weights.txt)。从原片做 RAS 时按其上游文档配置场景模型、相机模型、语义模型和 GPU 环境。

## 启动顺序与结果

按根 [README](../README.md) 先检查输入和桌面例子，再执行 Agent 1 场景、Agent 2 双手及接触窗、Agent 3 Stage 0/1/2。新原片需提供同源的配置、重定向包和接触证据，具体参数见各 Agent 的 README。输出按运行写入 `outputs/`。完整的新视频到物理抓放链尚未在全新服务器端到端验证，请以各阶段日志为准。

## 快速测试的实测参照

下表来自 2026-12-02 的 Linux 复核。桌面 7 和 HOT3D 窗口合并使用同一个已有 R1 Python 3.10；这两项没有运行 Pink 或上游模型推理。用时是该次运行的墙钟时间，不含首次安装。

| 项目 | 本次结果 | 下一步怎么判断 |
|---|---|---|
| 系统 Python | 桌面 9 项输入哈希与公共入口失败传播测试通过；禁用 site-packages 后，单独选择随仓四条的清单仍通过检查。完整五样本清单准确指出缺 ep4 原片。 | 五样本的验收需补齐 ep4 后用原清单重跑。 |
| R1 交接单测 | 4 项通过。 | 可以继续用真实的接触窗做 C。 |
| 桌面 7 | 单张可见 A100，14.26 秒，113 帧、941 个物理子步；F42 离台、F96 开爪。末 15 帧漂移 3.801 mm，训练判定 false。 | 该机能实际运行物理；漂移仍需单列。隐藏所有 GPU 时 SAPIEN 未能创建渲染设备。 |
| HOT3D 002078 | 合并约 1 秒。150 帧中 18 帧命令有变化，128 个窗外帧全部一致；输出 pair 哈希与清单相符。夹持几何检查为 **0/14** 个确认帧对齐。 | 接触窗写入已验证；下一步核对夹爪与物体的夹持几何，不能凭合并成功判为抓取成功。 |

单张 RTX A6000 的本机实测、全新环境安装耗时和新原片全链推理仍需在目标机器核验。[单卡测量方法](agent3/SINGLE_GPU.md) · [阶段验收与后续计划](plan/阶段验收与后续计划.md)
