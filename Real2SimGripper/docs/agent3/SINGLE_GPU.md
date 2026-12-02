# 在单张 NVIDIA RTX A6000 上运行冻结回放

独立仓从仓库根目录运行；Ego-Video-to-SIM 用户先进入仓内的 `Real2SimGripper/`。两种下载方式使用相同的命令。这里假定使用 Linux、Bash 和一张 RTX A6000（48 GB）。已保存的场景、手轨迹和接触窗可直接交给 R1。新原片推理需要另外配置各模型环境。

## 1. 检查目标机和资产

在图形驱动安装完成后运行以下命令。无显示器的服务器也需要 NVIDIA Vulkan 设备；如果 vulkaninfo 只列出软件渲染设备，先修复 Vulkan 驱动或容器的图形设备透传。

~~~bash
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
vulkaninfo --summary
ffmpeg -version | head -1
~~~

系统需要 Conda、ffmpeg 和 Vulkan 工具。五样本的几何、轨迹和配置从[冻结清单](../../configs/mobile/mobile_suite.json)读取。按[输入说明](../../inputs/README.md)恢复 ep4 原片到 `inputs/frozen/ep4/file-003.mp4`。只运行仓内桌面 7 冻结例子时无需 ep4，也无需重新下载视觉模型。

## 2. 按测试选择解释器

只核对输入与入口时，照[快速测试 A](../INSTALL.md)使用系统 Python。桌面 7 物理回放和 HOT3D 纯接触窗合并共用[快速测试 B、C](../INSTALL.md)的 R1 环境。完成 B 后保留同一终端中的 R1_PY、PYTHON 和 CUDA_VISIBLE_DEVICES。

运行当前五样本默认的移动物理配置时，再配置 Pink。如果已有可用 worker，设置 PINK_PYTHON 为对应 Python 的绝对路径并跳过创建命令。新装仅执行一次：

~~~bash
conda create -y -n pink python=3.12
conda run -n pink python -m pip install -r pipeline/dependencies/requirements-pink-worker.txt
export PINK_PYTHON="$(conda run -n pink which python)"
~~~

在已完成 R1 配置的同一会话继续。重新打开终端时，先激活原 R1 环境，再执行下段；若自定义了 Pink 环境名，按实际安装位置设置 PINK_PYTHON。

~~~bash
source pipeline/portable_env.sh
export CUDA_VISIBLE_DEVICES=0
export R1_PY="$(command -v python)"
export PYTHON="$R1_PY"
export PINK_PYTHON="${PINK_PYTHON:-$(conda run -n pink which python)}"
export R1_SUITE_MANIFEST="$PWD/configs/mobile/mobile_suite.json"
export R1_RUN_ROOT="$PWD/outputs/regression"
"$R1_PY" -c 'import sapien; print(sapien.__file__)'
"$PINK_PYTHON" -c 'import pink, pinocchio; print(pink.__file__)'
~~~

## 3. 在目标机分清三种验证

| 要验证什么 | 命令 | 结果 |
|---|---|---|
| SAPIEN 是否实际执行物理 | `bash examples/tabletop/7/run_frozen_replay.sh` | 读取仓内冻结 IK，查看 `examples/tabletop/7/portable-rerun/` 的新结果。 |
| 五条输入是否齐全 | `bash pipeline/run_mobile_suite.sh check` | 逐条核对清单和文件哈希。先处理缺失或不匹配的输入。 |
| 单卡能否回放和渲染 | `bash pipeline/run_mobile_suite.sh physics 1` | 每次只运行一个样本。打印本批次目录，每条的 execution/physics/ 保存物理证据及成功生成的视频。 |
| 从运动学预检走下游 | `bash pipeline/run_mobile_suite.sh both 1` | 查看 preflight/；批准条件和依赖满足后进入下游。 |

先看当次的 verdict、trace 和视频，再判定是否夹稳、搬运和放稳。若要记录本机显存，在第二个终端运行下行命令，随回放一起开始，结束时按 Ctrl+C。数据为整卡逐秒采样，记录其他 GPU 进程情况以便解释峰值。

~~~bash
mkdir -p outputs
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > "outputs/gpu-$(date +%Y%m%d-%H%M%S).csv"
~~~

## 4. 从原片计算时复用同片缓存

已有同片场景和配准产物时，Agent 2 的 EgoFound3R、ViDiHand2、AGILE 及可选的 4D-HOF 按阶段串行启动，分别使用各自的解释器。沿用同一视频和运行目录，核对源帧、手侧、物体 ID 和缓存身份。各阶段命令见[双手与接触配置](../agent2/hand_hoi_setup.md)。接下来用[新 pair 与 R1 回放](r1_replay_setup.md)执行。上游缺少的场景或权重按[安装指南](../INSTALL.md)准备。单个模型自身超出可用显存时，即使串行也需要使用已交付的同片缓存或在足够显存的设备上生成它。

## 已验证范围

仓内留存的单卡记录来自 A100 40 GB 上的 456 冻结回放。以下数据用于对照目标机的输出。RTX A6000 的驱动、实测峰值与从新原片到抓放的完整链路仍需在该卡上验证。

- 输入 SHA-256 校验通过，耗时 0.09 s。Stage 0.0 预检生成了 300 帧回放、头部和右腕视频。
- Stage 2 完成 300 帧物理回放，读回 pair SHA-256 前缀 d2a39cfa。双指接触 229 帧，确认搬运 109 行，机器人碰支撑 15 帧，独立放稳未通过。
- 首次 180 s 短测时间上限在成片阶段触发。已保存最终物理 trace、verdict 和逐帧审计。随后只续跑 compose 和 report，两阶段均完成。原片对照、四视图、独立头部和右腕视频均逐帧解码为 300 帧。每秒采样的显存为整卡占用，起始 426 MiB，首段峰值 1,505 MiB。
