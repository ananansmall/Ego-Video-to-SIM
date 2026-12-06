# 第一视角人体先验 A/B 计划

**目标**是验证人体先验是否让移动操作的双臂和机头更协调，同时保住原有接触窗、抓姿和物理结果。此项从 Agent 2 的测试读取观测，在 Agent 3 做下游对照。正式入口继续使用 ViDiHand2 双手、EgoFound3R 接触、AGILE 接触窗与现有 R1 Stage 0 到 Stage 2。

## 方法和判断

| 方法 | 在本项目的用途 |
| --- | --- |
| SMPL | 表达全身姿态和体型，可以提供肩、肘、躯干的方向或活动范围。[SMPL 项目](https://smpl.is.tue.mpg.de/) |
| MANO | 表达腕与手指局部姿态和手形。抓取所需的拇指、食指和手掌观测继续由现有手部估计与接触检测取得。[MANO 项目](https://mano.is.tue.mpg.de/) |
| SMPL+H 或 SMPL-X | 提供身体加双手的参数化表示。第一视角遮挡段的质量取决于观测和估计算法。[SMPL-X 项目](https://smpl-x.is.tue.mpg.de/) |
| EgoAllo | 第一视角候选估计器，利用注册后的头戴相机轨迹，图像手部估计可作附加约束。肩、肘和身体朝向用作候选软先验。[EgoAllo 项目](https://egoallo.github.io/) |

人的全身和 R1 的自由度、活动范围不同。位于米制世界的手、物、相机沿用同一注册尺度。机器人头部高度由自身几何和可达性求解，源相机 XY 和光轴按现有规则参考。人体估计的手腕用于审计，身体朝向和肩肘只有在 A/B 有收益时才考虑交给全身 IK。接触窗继续锁定物体系夹持锚点与已验证的手侧。

## 怎么测试

1. **冻结同源输入。** 首轮用 HOT3D 002088 的同一段原片、官方手部与相机标注，核对实际视频 SHA、裁剪、图像方向、鱼眼或矫正模型、真实左／右手以及腕点定义。重复使用同一米制注册，同帧回投，并用独立物体尺度确认米制深度。HOT3D 可以核对手、物和相机。肩肘与躯干精度另需有全身动作捕捉或同步外部视角的参考。[HOT3D 官方标注范围](https://facebookresearch.github.io/hot3d/)
2. **先比观测。** A 用现有注册双手，B 用带人体先验的候选腕点。每只手在相同源帧上报告覆盖率、相对真值的腕点 P95、最大值、相邻源帧位移 P95。可见、遮挡和接触段另分开看。双手同时可见时也查两手的相对位置；拇食指距离、掌轴及物体表面距离沿用现有手部检查。只有 A、B、真值共同有效的帧用于精度排名。若缺独立真值，只报告分歧大小。报告保留每一阶段的首个偏差。第一次候选实跑需要实际估计缓存和已验证注册。
3. **再比执行。** 仅在同源审计通过后，用 HOT3D 或 Chairbottle 的固定场景与同一份腕目标、接触窗和物体系抓姿，切换肩肘／躯干软先验。第一轮只切这一个开关，冻结相机软代价、几何、物理和初态。以同动作进度对齐，交双腕位置／姿态、相邻下发跳变、底盘和躯干运动、机头光轴与目标物可见率。检查双指夹稳、承重后开爪、撤腕净空和独立放稳。收益以机头取景或运动连续性改善且既有物理与手部证据通过为准。视频和逐帧结果写原运行的 REPORT。

## 候选估计器的运行条件

EgoAllo 官方实现使用 Python 3.12+、检查点和 16 形参的 SMPL+H 权重。模型权重按原项目许可取得。先在独立环境用官方 coffeemachine 样例确认推理，运行 `python 3_aria_inference.py --traj-root ./egoallo_example_trajectories/coffeemachine`。官方推理入口需要 Aria VRS 和 MPS 轨迹；仓内矫正 MP4 要先核对对应的原始数据是否可取，另行适配其相机轨迹后才能公平比较。样例推理通过也只证明该候选环境可用。[官方安装、权重与数据入口](https://github.com/brentyi/egoallo#running-inference)

## 已有 CPU 入口

在项目根目录运行，要求 NumPy。--baseline 读取已注册的 registered_hands.npz。--body 和可选 --reference 各提供 source_frames（递增的整数源帧）、video_sha256（原片 SHA）、registered_hands_sha256（冻结基线 NPZ 的 SHA）、hand_side（按 left、right）、wrist_world_m（F × 2 × 3 米制腕点）、valid（F × 2 布尔掩码）。候选与真值由各自生产器按同一独立注册导出，写入基线 SHA 仅用来绑定输入版本。世界系和尺度仍需用外参及物体锚点独立查验。先按源帧把相机系官方腕点通过同一 T_world_camera 转到已注册米制世界，保留缺测。候选使用头戴相机轨迹时，也要核对模型的头部／眼中心定义和原相机的安装变换。--reference 应来自独立标注。

~~~bash
"${R1_PY:-python3}" -m pipeline.agent2.test.checks.audit_body_wrist \
  --baseline "$AGENT2_RUN/registration/registered_hands.npz" \
  --body "$BODY_WRISTS" --reference "$GT_WRISTS" > "$RUN_DIR/body-wrist-ab.json"
"${R1_PY:-python3}" -m unittest pipeline.agent2.test.checks.test_audit_body_wrist -v
~~~

对照未配齐时可读已有的 [002088 手部与相机系真值复核](../../pipeline/agent2/test/REPORT.md#hot3d-002088--逐级交接复核)。该次 48 帧仍需补世界注册与候选人体输出，二者到齐后才能用上面的入口做真实比较。另一条 002078 的 HOT3D E 已有物理与 HDF5 冻结对照，释放阶段机头看到操作物的行数为 0/51，可作为身体先验之后的执行指标。[既有 E 回放及证据](../../outputs/experiments/observed-hand-object-20261204/REPORT.md#两项改善合跑-e)
