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

## 从 Agent 2 到执行的逐阶段核对

排查顺序沿同一原片与源帧。每次实验先记录第一个超差的手侧、源帧、量纲和对应文件，再决定回查哪一级。回放、优化器初值或平滑参数的调整应在输入检查之后进行。

| 交接 | 两端如何对照 | 偏差的处理 |
|---|---|---|
| ViDiHand2 原始预测 → 双手观测包 | 从原生关节顺序重排到 OpenPose，逐帧分别对照左右手有效位和 21 个米制点；对照 EgoFound3R 的同源帧、时间、接触有效位和候选 | 坐标互换、缩放、错帧或候选错位时，回查导出与源视频身份 |
| 相机系双手 → 世界系双手 | 先查留出帧配准残差和相机刚体变换，再逐点比对同观测经外参变换后的世界坐标，保持原手侧、缺测和接触证据 | 查单位、外参方向和来源；矩阵自洽仍需独立场景锚或真值验证 |
| 世界系手 → Stage 0 夹爪 | 在共同世界系和同源帧核对双指中点、带左右符号的闭合轴和观测位；逐手列出误差，记录最差帧 | 大偏移先查配准、手侧和工具轴；留存输入不足的状态，不以旧 pair 补证 |
| Stage 0 → 接触窗 → 执行 | 按源帧、手侧和物体 ID 验窗口、锚点与修改范围；单列明确启用的走廊修正。Stage 0 单列目标到双臂 FK 偏差，Stage 2 核对实际加载的 pair 与物理回读 | 归属到首次发生变化的一层。历史冻结输入可单独做下游回归，原片到世界系的质量另验 |

官方 GT 对照和相邻文件的一致性分别报告。两份产物可以完全相符，同时继承同一个错误的上游预测。

### 从原片运行与续跑

原片入口在每一级生产完、恢复缓存或直接启动下游时做同一套检查。已有 Agent 2 运行可以直接复查；从仓库根目录设置本次原片、上游运行目录和样本配置。EF3R_PY 使用能读取原生张量并提供 OpenCV、NumPy、SciPy 的解释器，R1_PY 保持原执行环境。

~~~bash
"${EF3R_PY:?}" pipeline/agent2/hand/handoff_checks.py \
  --video "${VIDEO:?}" --run "${AGENT2_RUN:?}" --stage observation
"${R1_PY:-python3}" pipeline/video_to_r1.py --video "$VIDEO" \
  --agent2-run "$AGENT2_RUN" --config "${SAMPLE_CONFIG:?}" --out "${RUN:?}" --stages stage0_trace
~~~

读 `$RUN/.pipeline/summary.json` 定位首个失败的交接，到 `$RUN/.pipeline/hand_checks/` 查看相应 JSON。默认退出码 0 表示所请求的检查通过，1 表示数据矛盾或运行错误，3 表示所需输入缺失。RAS 原始相机和重力对齐文件各自需要同源视频哈希，或生产此文件的对应收据；注册还会复算留出相机的位置和方向误差。新批次用独立运行目录。续跑沿用首次登记的 Agent 2 数据源和独立参考，重新检查当前文件。窗口检查核对同一侧的观测和接触候选；接触的物体 ID、源帧范围、修正包和原轨迹哈希还要通过 Stage 1 的合并检查。Stage 2 的实测误差、接触和承重另见 Agent 3 的物理报告。[公共入口](../../pipeline/video_to_r1.py) · [逐阶段检查](../../pipeline/agent2/hand/handoff_checks.py) · [原生窗口合并](../../pipeline/agent3/stage1/merge_agile_contact_windows.py)

### 偏离时如何读数

- 原生预测和观测包同时发生孤立突跳时，检查连续有效三帧的掌心。两侧步长均超过 60 mm、方向折返、相对按源时间插值的位置也超过 60 mm，记录源帧并停下复核。优先看同帧画面、手侧和相机是否快速转头。缺帧两端单独计数。
- 全段固定平移可能保留良好的平滑度。有独立标签时，用 `--hand-reference reference.npz` 交给公共入口，或用 `--reference reference.npz` 交给独立检查程序。NPZ 需要 `video_sha256`、`reference_source`、`source_frames[N]`、`hand_side=["left","right"]`、`joint_order="openpose"`、`valid[N,2]` 和 `joints_camera_m[N,2,21,3]`。坐标是相机系、单位米。每帧先求 21 个关节的平均三维距离，再逐手报 P95、最大值、帧号和有效覆盖数。无参考时在收据注明 `not_supplied`。
- 本次把既有 Stage 0 的 30/60 mm、12/25°（P95/最大值）沿用作数据复核预算。独立手部参考只用位置预算；手到已冻结指垫的对照同时看位置和姿态。60 mm 折返用于定位疑点。三项数值检查都在求解器之外。使用其他工具坐标约定时，应先交付其已验证的刚体变换。[原跟随口径](../agent3/stage2/21_retarget_render_acceptance.md)

只持有公开冻结 pair 或官方轨迹时，仍可做下游回归；报告用 `external_or_frozen` 标记该入口。原片链则需要推理文件中的源哈希，或生产者同时记录的视频哈希和推理输出哈希。历史片段即使时长、名称和手侧都相同，也应先对照哈希和源帧。
