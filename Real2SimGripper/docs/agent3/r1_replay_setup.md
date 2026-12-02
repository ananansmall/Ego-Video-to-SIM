# Agent 3 · 从已确认的交互窗到物理回放

运行目录为 Real2SimGripper 根目录。新片从[手与相机配准](../agent2/hand_hoi_setup.md)取得同源输入；测试 Stage 1/2 可以从仓内冻结的 HOT3D 002078 开始。实验记录须标明使用哪条路径。

| 阶段 | 输入与调用 | 读什么结果 |
|---|---|---|
| Stage 0 | 同片配置传给公共入口的 `--config`，依次运行 stage0_trace、stage0_render。已有冻结 trace 可通过 --handoff-stage0 交付。 | stage0/stage0_trace.npz、stage0/render/stage0_replay.mp4。核对同帧手侧、进爪轴、开合轴和跟随偏差。 |
| Stage 1 | 原重定向包、原生优化窗口、Stage 0 与执行事件交给 merge_pair。 | pair/paired_targets.npz 及本轮清单。审计纯窗内变化时启用 --contact-windows-only 并另建 RUN；默认模式还包含接近、撤出过渡。 |
| Stage 2 | 同一 RUN 的新 pair、机器人资产、R1 物理环境和 Pink worker。 | physics/verdict.json、trace、接触审计和视频。分别确认双指接触、真实离台、目标支撑承重、开爪、撤腕和放稳。 |

## 固定同一份输入执行 Stage 1 和 Stage 2

按[安装指南](../INSTALL.md)配置 SAPIEN、Vulkan、R1 资产和 Pink。先激活 R1 物理环境；下面 pink 是示例环境名。当前示例事件构建器支持一次已确认的右手抓放。

~~~bash
source pipeline/portable_env.sh
export R1_PY="$(command -v python)"
export PINK_PYTHON="$(conda run -n pink which python)"
bash pipeline/dependencies/fetch_source.sh GalaxeaManipSim
mkdir -p outputs/experiments
RUN="$(mktemp -d "$PWD/outputs/experiments/hot3d002078.XXXXXXXX")"
args=(--video inputs/frozen/hot3d/hot3d_002078_214camera.mp4
      --handoff-stage0 inputs/frozen/hot3d/stage0_trace.npz
      --retarget-package inputs/agent3/hot3d-002078/original
      --contact-windows inputs/agent3/hot3d-002078/windows/agile_windows.json
      --execution-events inputs/agent3/hot3d-002078/windows/execution_events.json
      --out "$RUN")
"$R1_PY" pipeline/video_to_r1.py "${args[@]}" --stages merge_pair
~~~

先确认本次 pair 和事件，再在同一 Shell 执行下行。这里依靠 RUN 找到刚生成的执行包。

~~~bash
test -s "$RUN/pair/paired_targets.npz" &&
"$R1_PY" pipeline/video_to_r1.py "${args[@]}" --stages physics audit compose report --runner-args "--contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config $PWD/configs/mobile/mobile_physics_gates.json"
~~~

在多接触渲染路径中看 `physics/source_and_sim.mp4`、`physics/four_views.mp4`、`physics/robot_head.mp4` 和 `physics/robot_wrist.mp4`。头部视角绑在 zed_link，右腕绑在 right_realsense_link。要从原片相机的位置和朝向渲染，把同片已配准相机传入 --registered-cameras，另外读取 source_camera_sim.mp4 和 source_camera_sync.mp4。源相机与机器人头相机的姿态分别保存在各自记录中。[公共入口与渲染参数](../../pipeline/video_to_r1.py)

## 五样本回归与故障定位

~~~bash
export R1_RUN_ROOT="$PWD/outputs/regression"
bash pipeline/run_mobile_suite.sh check
bash pipeline/run_mobile_suite.sh both 1
~~~

check 对照[冻结清单](../../configs/mobile/mobile_suite.json)检查输入；缺少 ep4 原片时按[输入恢复说明](../../inputs/README.md)补齐。both 先做运动学预检，按批准证据决定下游是否执行。单独使用 physics 复核冻结包时，在报告中标明其来源。若 Stage 1 完成而 Stage 2 未夹起，先比较同一源帧的原目标、新 pair、IK 解及物理回读；若只有头部画面异常，先核对 physics 下的相机姿态和视频帧，再判断是否需要改 IK。详见[既有执行说明](agent3_README.md)。
