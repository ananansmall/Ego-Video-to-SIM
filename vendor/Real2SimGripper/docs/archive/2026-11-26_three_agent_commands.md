> 已归档。以下命令保留作历史复现。现行任务入口为 dgx56 项目的 docs/00_管线总览.md。

# dgx56 三路执行指令

从下面选择一节完整交给执行 agent。三个任务可各自启动。场景和手部的独立产物验过后，再交给执行任务做联合回归。

## A · 场景与碰撞任务

你负责在 dgx56 跑通场景交接。进入 Real2SimGripper，读取 `docs/workflow/mobile/contract.md` 和 `docs/archive/mobile_pipeline_failures.md`。先用现有 456、ep4、Chairbottle 复现实际加载身份和支撑，随后用同一流程补缺。你负责的是可供 R1 使用的场景资产、目标物体和支撑证据。

```bash
ssh dgx56
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
FC="$PWD/examples/r1_multicontact/runs/five-case-review"
OUT="$(mktemp -d "$FC/scene-validation.XXXXXXXX")"
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
for package in "$FC/round13/456/pair" "$FC/round13/ep4/pair" "$FC/round6/chairbottle/stage1-r2/pair"; do
  test -s "$package/geometry.json" && test -s "$package/paired_targets.npz" || exit 1
  sha256sum "$package/geometry.json" "$package/paired_targets.npz"
done | tee "$OUT/input-hashes.txt"
"$PY" scripts/analysis/probe_scene_floor.py --help
```

- 核对 RAS mainv3 的 `final_scene.glb`、相机外参和源帧对应。456 用原片 `/cto_studio/linzhengan/3d_ws/456483158.mp4`，ep4 用 `/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-003.mp4`，Chairbottle 用 `/cto_studio/linzhengan/mano_ws/HaWoR/example/chairbottle.mp4`。已有相同源片且哈希可追溯的 RAS 结果可复用。需要新建图时，从本机已验证的 RAS 环境设置 `RAS_ROOT`、`RAS_PY`、`RAS_MAP_SCRIPT`、`RAS_CHECKPOINT`、`RAS_VLM` 和空闲的 `RAS_GPU`，执行 `"$PY" examples/egoexplore/video_to_r1/run_pipeline.py --video "$SOURCE" --out "$OUT/$SAMPLE" --stages ras_map ras_mainv3`。在复现命令中落盘实际环境路径。
- 核对同一原片的目标实例、源相机与世界变换、米制尺度、世界 −Z 重力和 z=0 地板。列出 RAS/SAM3D 网格、显示背景、动态物体和承重／障碍碰撞各自的加载路径、位姿与哈希。ep4 用右手操作的小烧瓶。Chairbottle 分别核对桌、木椅和白椅，记录留出帧配准误差。地板和支撑高度从同帧深度、网格和世界变换取证，避免写死样本高度。
- 用 `scripts/analysis/probe_scene_floor.py WORLD_MESH OUTPUT_JSON --height SOURCE_TOP_Z` 做静态三角网格落球及抬高网格对照。对盒状碰撞或有位姿偏置的网格，按照 `examples/r1_multicontact/replay_multicontact.py` 内实际 actor 构造及变换验证。随后用任务物体、原片确认的初始姿态及抓放点做无机器人落体，另做移开承重体的负例。保存物体底面与支撑净空、首接触面、法向、竖向承重、末态倾角与漂移。局部台面通过、完整场景配准失败时，分别登记结果。
- 把可直接加载的资产目录、源帧与世界变换、`geometry.json`、清单、落体逐帧证据、原片与三维场景或碰撞对照 MP4、实际复现命令写进 `$OUT/REPORT.md`。只把经过对应支持面检查的包交 C。缺同帧支撑证据时写明该处阻塞，继续完成其它可验证的资产。

## B · 三维手、接触与映射任务

你负责在 dgx56 打通双路观测交接。ViDiHand2 提供 3D 手，EgoFound3R 提供接触候选。读取 `docs/workflow/mobile/contract.md` 和 `docs/archive/mobile_pipeline_failures.md`。冻结 HOT3D `002088` 的官方相机、源帧和手部真值作为第一条对照，公共映射代码用同一份。阶段验收以三维手、带真实物体的 R1 指垫目标及接触证据为准。

```bash
ssh dgx56
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
REPO="$PWD"
FC="$REPO/examples/r1_multicontact/runs/five-case-review"
OUT="$(mktemp -d "$FC/hand-validation.XXXXXXXX")"
REF="$FC/round3/hot3d"
V="$FC/vidihand2/hot3d-002088.4H9h9Gyv"
C="$FC/vidihand2/ef3r-contact-002088.wEDPwWKE"
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
sha256sum "$REF/calibration_gt.npz" "$V/prediction.npz" "$C/contact_candidates.npz" | tee "$OUT/input-hashes.txt"
"$PY" "$C/render_comparison.py" "$REF" "$V/prediction.npz" "$C/contact_candidates.npz" "$OUT/three-way-hand-comparison.mp4"
```

先用上面的冻结输入跑下游，避免推理排队阻断核验。需要重跑模型时，先用 `nvidia-smi` 核对空闲卡，设定 `V_GPU`，并执行：

```bash
MODEL=/cto_studio/linzhengan/mano_ws/ViDiHand
mkdir -p "$OUT/inference"
(
  cd "$MODEL"
  CUDA_VISIBLE_DEVICES="${V_GPU:?set free GPU}" PYTHONPATH="$MODEL" HF_HUB_OFFLINE=1 \
    /cto_studio/linzhengan/home/miniconda3/envs/vidihand/bin/python -u "$V/run_vi.py" "$REF" "$OUT/inference"
)
```

- 建一个共用的注册适配，复用 `examples/egoexplore/video_to_r1/register_video_observations.py` 的世界系约定和 `scripts/compat/large_range_track.py` 的 `mano_gripper_pose`。核对原始 MANO 关节顺序、左右手、腕点／双指语义、米制外参方向、工具偏置、开口与闭合轴。每帧保留相机标定、源时间、观测／补帧／缺失和接触分数来源。GT 只注入本次测试所需字段，并登记官方与重建字段。
- 用同一映射比较 GT、ViDiHand2 与已有 EgoFound3R 3D 基线。在全段、候选窗和确认窗分别统计有效覆盖、指垫位置、完整旋转、进爪轴、闭合轴、开口、相邻帧变化。逐帧找右手姿态翻转首次发生在关节、坐标变换、工具轴还是分支选择。在没有确认证据时记录歧义。
- 接触候选要关联具体物体、手侧、同帧表面、物体运动与撤手。用 `002088` F100 等高分离物帧做负例。附上接触候选、确认、拒绝列表和理由，可供 AGILE 读取。用 ep4 同一公共适配再检查右手是不是对到小烧瓶、左手在哪些帧有可信观测。已有长度和时间不能替代真实覆盖。
- 在 `$OUT/REPORT.md` 交付可读的双路注册包、Stage 0 可加载输入、逐帧误差与窗口证据、真实物体和双手／R1 指垫的三维对照 MP4、命令和哈希。HOT3D `002088` 是持物开始的映射样本，完整从支撑取放用有完整事件的 `002078`。把可加载包交 C，物理抓放由 C 单独判定。

## C · Stage 0–2 公共入口和五样本物理任务

你负责在 dgx56 复现并打通 Stage 0 冻结 → Stage 1 AGILE 接触窗 → Stage 2 R1 的公共入口。读取 `docs/workflow/mobile/contract.md` 和 `docs/archive/mobile_pipeline_failures.md`。先用已有冻结输入隔离验证执行链，再接 A、B 已审核的包。先跑 456、ep4 对照，随后同代码同配置跑 HOT3D、HOI4D、Chairbottle。用 7 号既有版本做独立桌面回归。

```bash
ssh dgx56
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
REPO="$PWD"
FC="$REPO/examples/r1_multicontact/runs/five-case-review"
OUT="$(mktemp -d "$FC/stage012-validation.XXXXXXXX")"
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
PIPE="$REPO/examples/egoexplore/video_to_r1/run_pipeline.py"
RUNNER="$REPO/examples/r1_multicontact/replay_multicontact.py"
cp "$FC/round11/shared_stage2_config_round11_physonly.json" "$OUT/shared_stage2_config.json"
CFG="$OUT/shared_stage2_config.json"
sha256sum "$CFG" "$PIPE" "$RUNNER" \
  "$FC/round13/456/pair/paired_targets.npz" "$FC/round13/ep4/pair/paired_targets.npz" | tee "$OUT/input-hashes.txt"

for sample in 456 ep4; do
  "$PY" "$PIPE" --package "$FC/round13/$sample/pair" --out "$OUT/$sample/diagnostic" \
    --runner "$RUNNER" --r1-py "$PY" \
    --runner-args="--config $CFG --contact-policy --speed 0.5" --stages physics audit
done
```

上面的 `CFG` 只用于硬姿态包络对照组 A。该配置的 `torso_pitch_relax=false`，倾角和摆动软权重均为 0。B 组需要先实现真正的软姿态路径并单独生成 `CANDIDATE_CFG`。沿初值、站位搜索、主 IK、固定站位重解、平滑及下发逐条检查，姿态参考只进入代价和实测统计，机械关节限位、速度和碰撞继续生效。证据需包含实际模式、软代价权重、进入求解器的硬姿态包络是否为空，以及物理收到的关节目标。单开软权重或只打开误差触发的放松回退，仍属硬包络路径。

先在同一个冻结 pair 上对照 A/B 的实际物理。A、B 两路上游的场景和手部交接通过后，再用同一个入口做合并与物理。设置 `SOURCE`、`STAGE0_TRACE`、`RETARGET_PACKAGE`、`CONTACT_WINDOWS` 为审核后的对应路径。每组用新的 `CANDIDATE_OUT`，按本次模式显式传 `CANDIDATE_CFG`，保存解析后的命令。

```bash
"$PY" "$PIPE" --video "$SOURCE" --out "$CANDIDATE_OUT" --r1-py "$PY" \
  --handoff-stage0 "$STAGE0_TRACE" --retarget-package "$RETARGET_PACKAGE" \
  --contact-windows "$CONTACT_WINDOWS" --runner "$RUNNER" \
  --runner-args="--config ${CANDIDATE_CFG:?select verified policy} --contact-policy --speed 0.5" --stages merge_pair physics audit
```

- Stage 0 的同帧手和物体以三维回放验收。Stage 1 只优化有原片支持的接触窗，保存原生 AGILE 结果与输入哈希。按源帧和物体 ID 验证新 pair，窗外逐元素一致，接缝门仍为 50 mm。空窗或人工几何修正按各自来源登记。验收前核对最终 pair、manifest、trace、verdict 和资产指向同次执行。
- Stage 2 优先复核 456 的计划后下发和 ep4 的目标到 IK。用上一帧实测或上一可行解延续全身 IK，底盘提前到支撑站位，抓放窗驻停或小幅调整，窗外局部限速和平滑。接触锚点固定，夹住后锁物体系抓姿。先检查前帧弧度是否误送入归一化解码，以及记录的最终目标是否等于物理子步实际收到的目标。完成单变量对照时，A 保留原硬姿态包络，B 在规划和下发中采用连续软姿态代价。两组保持相同机械关节限位、碰撞及接触门，并按原 `[12,16,18]°` 单独报告实测姿态。开跑前核对几何配置对姿态参数的覆盖。
- 用物理回读验证双指夹稳、原支撑卸载、物体实际净空、载物搬运、指定支撑连续承重后实测开爪、撤手后独立放稳至少 1 s。配置中应明确启用离台净空 50 mm 和搬运保持净空 40 mm，核对 verdict 的实际生效值。接缝 50 mm 单独验。多段接触按源片顺序连续执行，重抓有新一轮闭爪持物和离台证据。
- A/B 固定源片、冻结 pair 或唯一指定的接触窗变更、资产、速度和配置。每次只改一个公共变量，报告其实际生效和跨样本结果。遇到首处失败时记录层级和证据，继续用同一方案完成其它样本。按实际结果填各阶段 PASS、FAIL 或 BLOCKED。
- 每条交付同源帧连续的左原片右三维四视图 MP4、真实机身第一视角、独立右腕，以及逐帧 CSV 和 trace。黑线为 Stage 0 指垫目标，红线为实测指垫，命令和计划单列。公共 `render_multicontact.py` 的旧 `robot_fpv.mp4` 是实际挂在右夹爪的视角，机身另挂躯干并核对非黑屏。复用已验证的双相机姿态，渲染输入必须来自这次 trace。报告写在 `$OUT/REPORT.md`，汇总五条、各窗证据、产物和完整命令。
