# Agent 2 · 双手观测、接触帧与局部优化

本页承接 [Agent 1 的 VIDEO 和 RUN](../agent1/scene_setup.md)。在同一 Bash 会话、项目根目录下执行。双手 3D 由 ViDiHand2 提供；EgoFound3R 提供同片观测和接触证据。未观测的手、未确认的接触和确认无接触应分别记录。单手接触任务仍要保留另一只手的有效观测。

## 环境与运行

先按[安装说明](../INSTALL.md)安装上游依赖。以下 Conda 名称是示例，替换成各模块实际安装的环境名。ViDiHand2 子进程在离线模式下启动，先准备 vdm、projector 和获许可的 MANO 模型。

~~~bash
source pipeline/portable_env.sh
export EF3R_PY="$(conda run -n egofound3r which python)"
export VIDIHAND2_PY="$(conda run -n vidihand2 which python)"
for module in EgoFound3R ViDiHand2; do
  bash pipeline/dependencies/fetch_source.sh "$module" || exit 1
done
test -s "$EF3R_ROOT/checkpoints/EgoFound3R.pt"
test -s "$VIDIHAND2_ROOT/checkpoints/vidihand_v2/vdm.safetensors"
test -s "$VIDIHAND2_ROOT/checkpoints/vidihand_v2/projector.safetensors"
test -s "$VIDIHAND2_ROOT/checkpoints/mano/MANO_RIGHT.pkl"
"$R1_PY" pipeline/video_to_r1.py --video "$VIDEO" --out "$RUN" --hand-source vidihand2 --stages ef3r vidihand2 register
~~~

| 检查点 | 本次 RUN 内的文件 | 交接时核对 |
|---|---|---|
| 同源推理 | ef3r/inference_output.pt | 原片身份、源帧和接触证据 |
| 双手 | vidihand2/prediction.npz、hand_observations.npz、inference_summary.json（均在 vidihand2 下） | 分手侧核对有效观测与同帧回投 |
| 场景注册 | registration/registration.json、registered_hands.npz、registered_cameras.npz（均在 registration 下） | 核对手与相机进入同一世界坐标系，检查注册结果 |

只复核双手缓存时可选 `--stages ef3r vidihand2`。换片或换模型后核对本次输入记录。HOT3D **002088** 是双手短片示例；Agent 3 发布的抓放窗属于 **002078**，两条记录各自使用其原片。见[双手示例](agent2_README.md)。

## AGILE 和可选的 4D-HOF

为确认的接触窗准备原生序列目录，记录源帧范围、手侧、物体 ID 和锚点在裁窗内的零基索引。在下面的 Bash 中先设置 WINDOW_DIR 为该序列绝对路径，ANCHOR 为窗内锚点。原始视频帧号须另存以便写回同一时间轴。

~~~bash
bash pipeline/dependencies/fetch_source.sh AGILE
export AGILE_PYTHON="$(conda run -n agile which python)"
bash pipeline/agent2/hoi/run_hoi.sh agile --data-dir "${WINDOW_DIR:?set prepared window directory}" --start-frame "${ANCHOR:?set local anchor index}" --result-dir "$RUN/agile/window-$ANCHOR"
~~~

多窗运行使用各自独立结果目录；上面是单窗示例。AGILE_ROOT 指向源码，HO3D_MANO_ROOT 指向获许可的 MANO 资产，DINO_MODEL_PATH 指向 DINOv3 模型。调试路径可加 `--dry-run` 查看配置；优化结果由实际运行产生。[AGILE 参数与执行器](../../pipeline/agent2/hoi/run_agile_window.py)

同窗做 4D-HOF 对照时，按[模型清单](../../pipeline/dependencies/requirements-weights.txt)准备模型，在独立环境设置 HOF_PYTHON。按准备初始化、推理、导出结果包三个入口查看各自接受的参数。

~~~bash
bash pipeline/dependencies/fetch_source.sh 4D-HOF
export HOF_PYTHON="$(conda run -n 4dhof which python)"
for mode in 4dhof-init 4dhof 4dhof-bundle; do
  bash pipeline/agent2/hoi/run_hoi.sh "$mode" --help || exit 1
done
~~~

HOF_ROOT 指向源码，bundle 导出还依赖 AGILE 的 result_bundle.py。[后端分派](../../pipeline/agent2/hoi/run_hoi.sh)。向 Agent 3 交付原始重定向包、已确认窗口清单及其引用的原生结果。公共入口的 merge_pair 消费这些资产；单独运行该阶段不会启动 AGILE 优化。参见[真实窗口合并与物理执行](../agent3/r1_replay_setup.md)。
