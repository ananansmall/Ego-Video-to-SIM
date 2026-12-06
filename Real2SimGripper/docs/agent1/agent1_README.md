# Agent 1 README · 场景

先看原片到操作物体网格的回投，再查注册验收。 [运行命令](scene_setup.md) · [阶段职责与交接](agent1_scene_notes.md)

## 调用效果与验收

### 通过示例 · 米制场景与碰撞体

456 冻结盒网格的回投与资产身份核对通过。 [原证据](../../outputs/regression/five-intake-20261202/456/anchor-source/verified-export.json)

![Agent 1 通过示例 · 米制场景与碰撞体](../../outputs/showcase/agents/agent1/success.gif)

### 失败或拒收示例 · 注册留出误差超限

同片新注册留出误差 172.6 mm／12.1°，超出 50 mm／8°。画面是原片，数值来自注册报告。 [原证据](../../docs/plan/validation/456-final/registration/registration.json)

![Agent 1 失败或拒收示例 · 注册留出误差超限](../../outputs/showcase/agents/agent1/failure.gif)

[本阶段下一轮的任务与放行条件](../plan/agent_acceptance.md#六个-agent-的展示与后续计划)

[Agent 1 场景配置与调用](scene_setup.md)

**输入**为同一段 RGB 原片、类别配置与模型权重。地图阶段写 `ras_map/ras_raw.npz`，保留源帧、VGGT 内外参、深度、点云和置信度。RAS 重建阶段写 `ras/final_scene.glb` 与 `ras/coordinate_alignment.json`。交给 Stage 2 的物理包另需 `geometry.json`、独立操作物体与初态、碰撞网格、支撑和地板。用同一源帧、米制世界和对象 ID 绑定地图、场景和物理包。

在项目根目录，用 456 的已保存类别跑 8 帧场景示例。

[从项目根目录运行](../../README.md)。

[地图导出代码](../../pipeline/agent1/export_ras_map.py) · [交互物体重建](../../pipeline/agent1/reconstruct_sam3d_track.py) · [场景验收与历史记录](agent1_scene_notes.md)

[主管线设计与三路交接](../workflow/agent_handoffs.md) · [数据格式](../data/format.md)

[修改代码后怎么测、怎么交付、最近一次验收](../../pipeline/agent1/test/REPORT.md)

原生标注可先独立检查物体与相机几何。HOT3D Aria 使用 [FISHEYE624 网格回投检查](../../pipeline/agent1/test/checks/check_hot3d_object_projection.py)；输入原 tar、米制网格、物体 UID 和新的 CSV 路径。使用授权原始标注包时，调用顺序见下文。

**用真实操作物体验支撑。** 在项目根目录激活 R1 的 SAPIEN 环境后运行下列命令。程序复用 Agent 3 的动态物体与支撑建场函数，读取配对文件中的起始姿态、历史物理回合实测开爪时的姿态。在同一姿态上方 20 mm、零初速下做两次落体。保留指定支撑运行 2 秒，检查末 1 秒逐子步向上的载荷与平移范围；去掉支撑运行 0.1 秒，拟合自由落体加速度。两次都隔离机器人、地板和其他支撑，覆盖实际碰撞几何、物体质量和重力。输出还记录落定时的横移与转角，便于识别物体是否在另一个姿态上停稳。

~~~bash
source pipeline/portable_env.sh
BATCH=outputs/regression/five-intake-20261202
python pipeline/agent1/test/checks/check_object_support.py hot3d \
  "$BATCH/hot3d/episode/evidence" outputs/experiments/support-test/hot3d/support.json
~~~

加 `--drop-mm 0` 可用同一执行行和姿态进行零高度偏置的静置对照。其余三个单工位样本使用各自的 evidence。Chairbottle 的连续回合在 `outputs/experiments/chairbottle-episode-20261202/chairbottle/evidence`。同帧回投、实际几何尺寸和原始初态的穿透量需独立检查。

## 发布检查与下一次交接

~~~bash
"${R1_PY:-python3}" test/pipeline/test_input_receipts.py
~~~

上述检查验证刚体注册与反射反例。单独取得 HOT3D 原生 tar、对应米制网格、官方物体 UID 并准备 Project Aria 环境后，可以从仓根运行原生鱼眼回投，三个环境变量分别指向这些输入。

~~~bash
mkdir -p outputs/experiments
batch=$(mktemp -d "$PWD/outputs/experiments/a1-project.XXXXXXXX")
python pipeline/agent1/test/checks/check_hot3d_object_projection.py \
  "${HOT3D_TAR:?set clip tar}" "${HOT3D_MESH:?set metric mesh}" "${HOT3D_UID:?set official object UID}" \
  "$batch/projection.csv"
~~~

> 给 Agent 1：接手已有场景版本，记录原片 SHA 和同帧相机。交付米制操作物体网格、6DoF 位姿、动态刚体、重力方向和任务支撑碰撞。先验留出帧回投及同帧尺度，再做有／无支撑落体对照，给出首个偏差及单位。456 的已有留出误差为 172.6 mm／12.1°，超过登记门槛。交接失败时为下游提供已登记 GT 或冻结场景的独立测试路径，同时保留本次状态。[456 注册证据](../plan/456-final.md)
