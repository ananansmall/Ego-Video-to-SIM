# Agent 1 · 从视频到可配准的场景

从 Real2SimGripper 根目录运行以下 Bash 命令。下一阶段需要同一次运行的相机、场景对齐和原片。先按[安装指南](../INSTALL.md)准备 Linux 环境，按[权重清单](../../pipeline/dependencies/requirements-weights.txt)恢复本阶段的模型。

## 配置实际执行的 RAS

项目调用 `$RAS_ROOT/mainv3.py`。默认使用 `third_party/ReplicateAnyScene` 中的项目版；VGGT-Omega 负责几何与相机，SAM3 与 SAM3D-Objects 用于分割与物体建模。源码的版本和补丁由[依赖清单](../../pipeline/dependencies/sources.tsv)管理。先激活 R1 环境。下面假定 RAS 环境名为 ras，可替换成安装时使用的环境名。

~~~bash
source pipeline/portable_env.sh
export R1_PY="$(command -v python)"
export RAS_PY="$(conda run -n ras which python)"
for module in ReplicateAnyScene VGGT-Omega SAM3 SAM3D-Objects; do
  bash pipeline/dependencies/fetch_source.sh "$module" || exit 1
done
test -x "$RAS_PY" && test -f "$RAS_ROOT/mainv3.py" && test -f "$RAS_CHECKPOINT"
~~~

| 设置 | 作用与核对位置 |
|---|---|
| RAS_ROOT、RAS_MAP_SCRIPT | mainv3 工作目录、项目的建图导出脚本。用 [portable_env.sh](../../pipeline/portable_env.sh) 设置默认值。 |
| RAS_CHECKPOINT、RAS_PYTHONPATH | VGGT-Omega 检查点及 RAS 适配代码搜索路径。切换源码目录时一并核对。 |
| RAS_VLM、RAS_CLIP_PATH | 语义模型和 CLIP 的本地目录。分词器、配置及权重需齐全。 |
| RAS_CATEGORIES、RAS_MAX_FRAMES | 本片类别清单、建图抽帧预算。复核两个版本时固定这两项。 |
| RAS_GPU、RAS_PY | 子进程可见 GPU 和实际执行解释器。单卡可以串行执行各模块。 |

## 用仓内 456 原片生成一次场景

~~~bash
mkdir -p outputs/experiments
export RUN="$(mktemp -d "$PWD/outputs/experiments/video456.XXXXXXXX")"
export VIDEO="$PWD/inputs/frozen/456/456483158.mp4"
export RAS_CATEGORIES="$PWD/inputs/agent1/456_scene_categories.json"
export RAS_MAX_FRAMES=8
"$R1_PY" pipeline/video_to_r1.py --video "$VIDEO" --out "$RUN" --stages ras_map ras_mainv3
~~~

8 帧适合检查入口和产物路径。用它判断整段移动场景质量之前，还要核对抽帧覆盖了哪些工位。建图交付 `ras_map/ras_raw.npz`；mainv3 交付 `ras/final_scene.glb` 和 `ras/coordinate_alignment.json`。三者均相对本次 RUN。检查同帧物体回投、重力、尺度和支撑面；只有 GLB 可见仍不足以证明桌面或椅面在物理执行器中承重。实际执行命令和产物判定见[公共入口](../../pipeline/video_to_r1.py)。

把 VIDEO 和 RUN 原样交给[Agent 2](../agent2/hand_hoi_setup.md)。如果配准缺输入，先核对上述文件来自同一原片与同一次建图。
