# RAS mainv3 使用与验收

## Agent 1 唯一主管线与成果复用

**先查成果，再决定是否需要计算。** Agent 1 是 RAS 在项目中的职责名。唯一视频生成入口为本仓库 mainv3.py。测试仿真 agent 负责核对、调用和验收同一实现。tools/run_ras.sh 是环境启动器，--export_agent1 是同一次建图的交付开关，均不构成第二条管线。下文完整生成命令仅供确需新建且已派发的场景使用，不能作为接手默认动作。

| 已接入主线的位置 | 负责内容 |
|---|---|
| mainv3.run_stage1 → tools/generate_scene_json_stage1.py | 默认视频经 SenseNova 6.8 Flash 识别，类别与帧证据落盘。支撑关系留给 A03 |
| run_stage2 → src/vggt_omega_predict.py、src/object_segmentation.py | Omega 重建、重力对齐、SAM3 分割。开启导出时 tools/agent1_export.py 从同一次预测保留原始地图 |
| run_stage3、src/pick_place_detector.py、src/egofound_pick_place.py | 资产、首次摆放、抓放候选。tools/rescale_meshes_by_pointcloud.py 检查相对尺寸 |
| tools/stage5_a03.py → tools/mobrt_a03.py | 默认 mobrt。6.8 看带实例 ID 的帧，先判断一次，异常才补帧。按支撑层级调整已有资产 |
| tools/agent1_export.py、run_view_posthook → view/render_case.py | 交付最终 GLB 和身份清单，按开关执行 SAPIEN 和渲染。已有回放直接读取 |

旧 tools/asset_reuse.py 按类别导入历史网格。mainv3 中只有 stage5_method 不等于 mobrt 且未禁用时才调用。它不负责本节的同源成果复用。禁止从别的场景按名称拼入网格或位姿。

### 已验证成果登记（在本表原位维护）

以下路径以服务器 src/agent合集/测试仿真agent 为根，B = test/output/2026-12-14/agent1-twenty-01。实物保持原路径，通过此表读取。表中局部通过不代表端到端通过。

| 案例与身份 | 直接读取 | 已验证范围与缺口 |
|---|---|---|
| RCH / R Chair / 双椅 / omega_2chair，RAS assets/example/2chair-bottle.mp4，SHA256 b66e5b8d2b1fa8a00da25031cffcf75c584add279f48f515dc6f75ca629ca355 | success/2chair-bottle_old-candidate/ 下的 input.json、scene.glb、comparison.mp4、check.json | vv16a9 五刚体局部接触通过。源相机深度差 0.4276 m，旧展示 GLB 与物理 GLB 不同。直接用原回放，缺配准证据单列，不重建 |
| 三椅 / omega_3chair | success/2026-12-12-3chair-contact-only/ 下的 color_asset_manifest.json、comparison.mp4、source_camera_replay.mp4 | 彩色材质与接触对照。瓶子手动抬高约 7 cm，不能标自动通过 |
| HOI4D 112 | success/2026-12-12-6.8-a03/112-a03/metrics.json | 仅瓶子释放接触 600/600，禁止混用手调版 |
| HOI4D 092 / grip_092_C9，源 SHA256 前缀 e006b7548787 | B/grip_092_C9/R_sourcefix/ 下的 agent1_manifest.json、ras_map/ras_raw.npz、ras/final_scene.glb、ras/view/media/simulation/ | 使用修正来源的这一份。七件物理检查通过。剪刀形状、初始摆放、相对尺度和交互归属待修，不得用旧 R 替换 |

更多局部证据见 [原成果索引](../../agent合集/测试仿真agent/success/README.md)。100、116 可复用现有 GLB 与失败回放，不认作物理成功。082 为离线局部布局，121 已有点云。新开批次不会注销旧成果。

### 每次接手与交回

1. 查本表、原成果索引、当前报告、实际进程及该案例原片 SHA256。核对同一跑次的采样、坐标、实例、模型和产物摘要。按模块复用，不把同名当同源。未登记先查该例记录，不自动判为未运行。
2. 有成片直接看，缺媒体才调用下文渲染入口。只缺接口时先核原始数据，能无损补交就不重新推理。缺原始数据或版本不兼容时明确记录最早缺项、影响和最低补算范围，等待单独派发。已有进程不得重复启动。
3. 测试成功后，协调者把可泛化修复合入原有 RAS 模块，更新上表的源身份、代码版本、证据路径、验收范围和未决项。实验证据与人工修正保留原位，不能把试验脚本另立为生产入口。失败只追加报告。角色任务书只派发本次差量，禁止复制另一套流程。


**A1 尺度边界**　只交付资产与点云统一的相对尺度、原始相机和源帧映射。按场景单位列逐实例尺寸、网格与点云尺寸比、校准是否通过和拒绝原因。全局米制换算和验证归 A2，缺少米制因子不阻塞 A1 交付。禁止把相对数值直接标为米。

[测试仿真角色和固定调用](../../agent合集/测试仿真agent/README.md) · [实景对齐](plan/scene-validation.md) · [查看器](../view/README.md)

本版保存已运行的代码和已知失败。入口为仓库根目录的 `mainv3.py`。历史样例的成功项不能替代当前提交的独立复跑。

## 从原视频到仿真的文件地图

默认视频流程从 `mainv3.py` 启动。给每个源视频分配全新的绝对路径 `--output_path`。下表所有路径相对该目录。测试仿真使用 `agent合集/测试仿真agent/test/output/日期/批次/案例/`。先比对原片 SHA256、运行参数和实例 ID，再看渲染。没有显式指定输出目录时，历史默认仍指向 output_v2，验收时务必指定。

| 要回答的问题 | 读取文件 | 判断方法 |
|---|---|---|
| 识别读了哪些帧 | `keyframes/keyframes_metadata.json`、`keyframes/frame_vid*.jpg`、`keyframes/vlm_conversation.jsonl` | keyframe_indices 为抽帧清单，keyframes[].vid_idx 对应原视频帧，frame_visibility 记录类别。实际请求还要核对调用日志，批量调用可能含多帧 |
| 识别到了什么 | `scene_*_stage1.json`、`stage1_vlm_provenance.json` | 默认视频 MobRT 路径的 unknown 表示支撑待判断。手工 scene_json 不算重新识别 |
| 重力与相机怎样复现 | `coordinate_alignment.json`、`point_cloud.ply`、`intrinsic.txt`、`extrinsics/`、`color/`、`depth/` | 核对 R、t、地面与坐标单位。已对齐点云不能重复旋转，相机位置不充当地面原点 |
| 哪一帧出现、从哪一帧建模 | `optimal_frames/instance_visibility.json`、`optimal_frames/`、`instance_masks.mp4` | 按类别和实例序号读可见帧序列。最早可见需再核对遮挡与是否已拿起。建模选图用于外观，初始摆放应对照首次可见且未移动的观测 |
| 何时抓起、何时放下 | `pick_place_frames.json`、`dynamic_detection_status.json`、`egofound3r/` | 见下节。检测缺失、未归属和确实没有交互应分别登记 |
| 资产和尺度是否可靠 | `final_scene_initial.glb`、`final_scene_basic.glb`、`scale_calibration_report.json`、`all_instances.pkl` | 查拒绝实例及保留原尺度原因。Stage 5 可能覆写 pkl，不能默认当成 Stage 3 快照。去重前掩码编号不能直接套用到最终实体 |
| 谁支撑谁 | `a03-*/support.meta.json`、`support.txt`、`support_check.json`、`support_map.json` | 同一 a03 目录内看请求帧、原答、异常 ID 和实际求解输入。仅有新证据时对异常 ID 追加 review.meta.json 和 review.txt。旧 vote 文件仅追溯 |
| 调整后是否能仿真 | `a03-*/metrics.json`、`transforms_before_after.json`、`relations_scene_graph.json`、`final_scene_stage5.glb`、`view/` | 前两项在同一 a03 目录。核对位姿变化、穿透、支撑间隙及未决节点。SAPIEN 用最终 GLB 与同源图，单独检查释放漂移、颜色、接触及第一视角 |

## 如何读取抓取帧与放置帧

Stage 3.7 入口为 `src/pick_place_detector.py`，最终读取本跑次落盘的 `pick_place_frames.json`。按 interactions 数组逐次取 instance_name、pick_frame、place_frame。存在 pick_window、place_window、confidence 时一并记录。同一物体可能多次抓放，不能只保留最后一条。帧是模型估计，验证时回原片查看动作前后。

- 读取原视频时按原片帧号定位。固定帧率秒数约为帧号除以 FPS，变帧率要查时间戳。抓取和放置帧已经换算到原片尺度，不要再乘 frame_ratio。
- 采样 RGB 序号与原片帧号要分列。优先使用实际采样对应表。只有缺表时才按 frame_ratio 近似换算，并注明 ratio_source、n_frames_rgb、total_frames。不要把 Stage 1 关键帧列表当作 Stage 2 全部采样帧的映射。
- 例子来自历史 run-11 EgoDex 14。原片 61 帧，采样 16 帧，比例 3.8125。检测到一次接触候选，归属到实例的事件为零，interactions 为空。此例没有可报告的抓放帧，不能填第 0 帧，也不能据此断言场景静止。

## 复用与归档边界

新 mainv3 的 Stage 1 临时抽帧和持久关键帧均留在本跑次 keyframes 下，结束时清理独立临时目录。不要从共享 assets/key_frames 下按同名视频补帧。旧 outputs、output_v2、output_v3 仅作历史对照。默认 MobRT 不触发旧 RAS 的出口资产替换，旧方法对照另加 --no_asset_reuse。保留原片、标注、成功样例、失败证据和仍被引用的缓存。迁移前先查 view、脚本及 agent 的引用。服务器归档索引在 `agent合集/测试仿真agent/archive/ras-legacy-20261213/manifest.jsonl`，按 original 与 archive 字段恢复，遇同名目标先停止。

## Stage 2.5 分割失败时先检查什么

Stage 1 仍使用 CLIP 做类别名去重。Stage 2 跨类去重使用三维重叠与体积约束，不加载 CLIP。SAM 文本分割需要补框时，检查本跑次 vlm_conversation.jsonl 的 stage2_5_box_provider 调用。地面参照调用为 stage2_5_floor_reference。两者均通过 src/vlm_logger.py 请求最终答案，tools/sensenova_client.py 默认关闭思考。检查 request_metadata 中的 answer_only、finish_reason 和 usage。空答案或截断要单列，禁止将推理文本当作 JSON。合法空框与格式错误分别记录。未触发补框时不能宣称补框已通过。

## 环境和输入

从干净目录部署时，先检查以下相对路径。隔离副本也需要保持相同布局。仅复制 Git 跟踪文件会缺少外部依赖。

```bash
test -f ../VGGT4D/vggt4d/models/vggt4d.py
test -d ../vggt-omega
test -f sam-3d-objects/notebook/inference.py
test -d models/SAM3D/checkpoints
```

src/vggt4d_predict.py 在启动时就导入 vggt4d。即使选 vggt_omega，也要先能导入 VGGT4D。运行环境以实际推理目录的 --help 检查为准。该检查不会验证模型权重、联网认证、渲染或 GPU 容量。

在已配置权重的 Linux 服务器，从 RAS 根目录执行。先阅读 [环境说明](ENVIRONMENT.md)。使用 ReplicateAnyScene 环境的 Python 3.11，确认 GPU、VGGT-Omega、SAM3 和 SAM3D 权重可读。在线语义阶段使用 SenseNova 6.8 Flash，从环境或现有凭证配置读取认证。仅处理获准发送到该服务的视频帧。不要把密钥写进命令记录或版本库。

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1
python mainv3.py --help
python view/render_case.py --help
: "${SOURCE_VIDEO:?请指定原片绝对路径}"
: "${CASE_RUN:?请指定本次独立输出目录}"
test -f "$SOURCE_VIDEO"
mkdir -p "$(dirname "$CASE_RUN")"
mkdir "$CASE_RUN"
python mainv3.py --input_video "$SOURCE_VIDEO" --output_path "$CASE_RUN" \
  --vggt_model vggt_omega --max_frames_stage1 4 --max_frames 16 \
  --stage5_method mobrt --enable_mobrt
```

只跑到初始摆放时，把最后一行替换成 `--skip_stage5`。使用已有场景描述可传 `--scene_json FILE`，记录来源和跳过的步骤，不能计作本轮 VLM 新识别。独立复跑可加 `--no_asset_reuse`，同时使用空目录。不要复用同名 image.mp4 的缓存。

## 模块调用与判断

| 模块 | 怎么用 | 可以验收什么 |
|---|---|---|
| 1 语义 | run_stage1 按视频抽帧识别类别，默认把支撑判断推迟至 Stage 5。用 --max_frames_stage1 控制帧数 | 文件名常与画面不符。确认目标、同类数量、支撑体。手保留为遮挡信息。类别命中不等于实例召回 |
| 2 重建 | run_stage2 配合 --vggt_model vggt_omega，检查 point_cloud.ply、相机和分割。标准 Agent 1 输出默认复核，普通跑次可加 --stage2_geocalib_crosscheck | 平面法向需定号。桌面可参考方向，地板高度需另验。GeoCalib 只做独立对照，失败不覆盖主变换。深度分位数与 SAM 分割概率分开记录 |
| 3 建模 | run_stage3 生成资产，留存当前入口的 final_scene_basic.glb（旧批次可见 final_scene_stage3.glb）、实例变换、首帧掩膜和源帧映射 | 建模可用清晰帧，动态物体放回首次可判定位置。比较原机位投影、点云距离、尺度与颜色。避免把手持帧当起点 |
| 4 旧优化 | 两个 Stage 4 开关仅为兼容保留 | 当前禁用，不能列为已运行 |
| 5 关系 | 默认 --stage5_method mobrt，查一次完整判断及按需补帧记录、relations_scene_graph.json 和 final_scene_stage5.glb | A03 布局与后续 SAPIEN 单独验收。旧 RAS 对照显式指定 scene_graph 或 per_object |
| 6 材质及验证 | --enable_stage6 用于可选材质标注，--enable_physics_validation 受入口条件限制 | 与 MobRT 回放分开记录。检查日志是否实际调用 |
| MobRT 与 SAPIEN | --enable_mobrt 需要视频、Stage 5 和带 scene_graph_objects 的有效关系图 | run_view_posthook 调用渲染入口。默认由 MobRT A03 求解布局。核对导入数量、刚体类型、碰撞体、接触对象、漂移和源视角 |

## 复用 view

```bash
python view/render_case.py --case-id "$CASE_ID" --run-dir "$CASE_RUN" \
  --source-video "$SOURCE_VIDEO" --mode cloud --pointcloud "$CASE_RUN/point_cloud.ply"
python view/render_case.py --case-id "$CASE_ID" --run-dir "$CASE_RUN" \
  --source-video "$SOURCE_VIDEO" --mode mesh --glb "$CASE_RUN/final_scene_stage5.glb"
```

CASE_ID 应包含数据集、视频编号和源文件摘要。仿真优先使用主管线后处理，单独使用 --mode simulation 时按 [渲染入口](../view/README.md) 核实同批关系图和 GLB。固定页面为 view/index.html。只有在服务器已有模板、案例注册和媒体时才运行 python view/refresh_view.py。刷新不会重新推理。测试时隔离注册文件，避免并行覆盖主页面。

[渲染配置](../view/renderer_registry.json) 引用了仓库外的服务器点云脚本、GLB 备用渲染器和 simulation_generation/run_mobrt_scene.sh。GitHub 快照未打包外部脚本、模型、原片、案例注册表和成品页面。缺少依赖时记录阻塞模块，不用旧动图补位。历史说明里的服务器路径仅用于定位当地证据。

## 一致性与失败基线

统一使用 p_world = R p_raw + t 和 E_world = E_raw inv(T)。相机内参随缩放裁剪同步调整。GLB 的 Y 向上转换只执行一次，所有物体、背景、相机和仿真使用同一尺度。未标定的距离只能报告重建单位。每个阶段记录输入摘要、实际后端、输出和耗时。

- HOI4D 002 旧批次的玩具首帧投影 IoU 从 0.790 降至 0.053。几何间隙为零，仿真接触仍为 0/120。该次关系求解为旧 RAS 与本地 9B，不能归为本版 API 或 MobRT 求解结果。
- 082 平面候选未通过。112 历史瓶子投影偏差大。151 人工参考只验证方向与局部原点。双椅旧物理基线和展示资产摘要不同。
- 点云、GLB 和仿真分项验收。背景覆盖和光照测试单列。缺少任何关键证据都不能标为全流程成功。

## 新批次

输出统一位于 agent合集/测试仿真agent/test/output/日期/批次/数据集_编号_摘要/。记录代码提交、源 SHA256、采样映射、命令、日志、失败阶段和媒体路径。失败保留原目录，重试使用新目录。报告追加到该 agent 的 report/REPORT.md。只将验证过的组件登记到 success。

[历史调用约定](PIPELINE_CONTRACT.md) 与 [历史复跑记录](PIPELINE_VERIFICATION.md) 用于追溯。旧版 mainv2 文档、设计草案与早期物理流程不能直接当作 V3 操作步骤。

## Real2SimGripper 的 A1 交付

在测试仿真 agent 根目录启动。先检查同片同源完整包，已有合格包不跑重建。以下命令会向 SenseNova 发送必要帧，仅限明确授权的原片。每次新建 RUN，包装器使用 RUN，场景输出必须是 RUN/ras。示例 50 帧沿用夹爪建图默认值，不能替代逐帧手部跟踪。

```bash
set -euo pipefail
RAS=$(realpath ../../ReplicateAnyScene)
VIDEO="$RAS/assets/example/2chair-bottle.mp4"
DAY=$(date +%F)
mkdir -p "$PWD/test/output/$DAY"
RUN=$(mktemp -d "$PWD/test/output/$DAY/2chair-a1-XXXXXX")
mkdir -p "$RUN/logs"
echo "$RUN"
bash tools/run_ras.sh "$RUN" "$RAS/mainv3.py" --input_video "$VIDEO" --output_path "$RUN/ras" \
  --vggt_model vggt_omega --max_frames 50 --max_frames_stage1 4 \
  --use_api_vlm --vlm_checkpoint sensenova-6.8-flash --stage5_method mobrt \
  --enable_mobrt --no_asset_reuse --export_agent1 2>&1 | tee "$RUN/logs/mainv3.log"
```

1. Stage 2 在重力变换前将同一次 Omega 的 source_frames、w2c、K_mean、depth、rgb、confidence、points 保存到 ras_map/ras_raw.npz。帧号为解码后实际采样索引。不能从已对齐 PLY 猜回原始置信度。
2. Stage 5 导出 ras/final_scene.glb，与 ras/final_scene_stage5.glb 字节一致。ras/coordinate_alignment.json 用于将原始地图转至场景坐标，避免重复变换。查看 ras/relations_scene_graph.json 以及原片回投，确定瓶子和实际支撑 ID。
3. agent1_manifest.json 记录视频和文件摘要。该文件在 view 和物理验收前生成，pending 只表示交付待核。另查 ras/view/render_case.json 和本跑次物理 check.json。partial、缺帧、原片不符、坐标不符均不可登记成功。
4. 夹爪测试在自己的新 RUN 中按相同相对路径只读链接 ras_map、ras 和清单，校验摘要。用清单中的 VIDEO 在 Real2SimGripper 根目录按 docs/agent2/hand_hoi_setup.md 激活环境后执行以下命令。不要重复执行 ras_map 或 ras_mainv3。若公共入口要求额外来源凭证则记录缺项，不伪造缓存标记。

```bash
"$R1_PY" pipeline/video_to_r1.py --video "$VIDEO" --out "$RUN" --hand-source vidihand2 --stages ef3r vidihand2 register
```

检查 registration/registration.json、registered_hands.npz、registered_cameras.npz。留出误差上限 50 mm 和 8°，另查双手身份、米制尺度、相机方向和接触窗口。A1 抓放预测仅作候选。通过后另派 A3。双椅、三椅 7MwMMB 与 R Chair 分开记录。

## Agent1 二十例定位与调用

服务器 SRC 为 `/mnt/data_8THDD/lza/workspace/robot_world_ws/src`，RAS 为 `$SRC/ReplicateAnyScene`，A 为 `$SRC/agent合集/测试仿真agent`。本轮 B 为 `$A/test/output/2026-12-14/agent1-twenty-01`。读取 `$B/manifest.json` 的 cases，以 case_id 选行，核对 source_video 与 source_video_sha256。缺源先读 `$RAS/view/cases.json` 的 source_frame_evidence.source_video 和 source_sha256。禁止按文件名或仅按 media_sources 断言丢失。

- omega_2chair  `/mnt/data_8THDD/lza/workspace/robot_world_ws/src/ReplicateAnyScene/assets/example/2chair-bottle.mp4`  SHA256 `b66e5b8d2b1fa8a00da25031cffcf75c584add279f48f515dc6f75ca629ca355`
- omega_3chair  `/mnt/data_8THDD/lza/workspace/robot_world_ws/src/ReplicateAnyScene/assets/example/3chair-bottle.mp4`  SHA256 `b258a5cafa37590e528c9218987c9a923cbdcec47c6c107ed5584cf98f335c5b`
- omega_weixin  `/mnt/data_8THDD/lza/workspace/robot_world_ws/src/ReplicateAnyScene/assets/weixin_195833_224_small.mp4`  SHA256 `a76c626689c810f191eb619812a1721b26337cf33afb13588d3edefc51bece7e`

- R 路线按 MAINV3.md 的 --export_agent1 示例调用，令 RUN=$B/案例ID/R，包装器使用 RUN，输出参数为 RUN/ras。目录已有内容先核进程及日志，不重复启动。重试另建目录登记到清单。视频经 6.8 识别、Omega 建图、重力对齐、SAM3 分割、SAM3D 或点云建模、尺度与初始位姿校准形成 ras/final_scene_basic.glb。支撑图经原生 A03 几何调整导出 ras/final_scene_stage5.glb 与 ras/final_scene.glb，再由 view/render_case.py 调用 SAPIEN。原始地图为 RUN/ras_map/ras_raw.npz，清单为 RUN/agent1_manifest.json。布局查 RUN/ras/a03-*/metrics.json，物理查 RUN/cache/sandbox/**/scene_checks/*/check.json，媒体查 RUN/ras/view/。有地图不等于最终交付。
- M 路线根目录为 $B/案例ID/M。从授权原视频取一张有确切帧号的参考图，按任务书调用 $SRC/simulation_generation/MobRT/src/mobrt/scripts/pipelines/A_scene_synthesis/run_reconstruction.py。01 解析、02 按 body_type 分派、03 布局、04 导出 native_export/task.json 和 native_export/scene/{scene_cfg.yaml,task_roles.json}。依据 MobRT 的 src/mobrt/pipelines/scene_synthesis/reconstruct/acquire_assets/manager.py 与 config/02_acquire_assets.yaml，配置了生成器的刚体直接生成，关节物体走检索。没有通用检索失败转生成。若要求库优先，先核同源现成资产包，未支持的逐件检索策略交回协调者。原生单图场景默认 scene_only，完成同视频映射与独立验收后才可交接。原生导出不等于通过 SAPIEN。
- 原页为 $RAS/view/index.html → scenes.html，登记前检查 GLB 哈希和仿真来源，运行 python3 view/refresh_view.py。资产、布局、物理、视频配准分别标记。

### Agent 1 标准交付与复核（2026-12-15）
新视频输出到全新 RUN/ras 自动开启 --export_agent1。标准命令仍显式带 --export_agent1 --enable_mobrt。其他输出路径没有自动导出。Stage 5 发布后先记 pending，view 完成后更新同一清单的 checks。failed 表示自动检查发现问题，incomplete 表示证据不足，review_required 仍须人工检查物体完整性、首帧、颜色、点云贴合。渲染中断时待核对，不能凭文件存在判通过。旧结果按原始证据复核，不覆盖。

### Stage 5 导入对照
默认 RAS_IMPORT_POSE=refit。设为 stage5 时仅用于 custom final_scene_stage5.glb，保持 GLB 各实例初始中心，碰撞体构建与物理求解仍执行。需配套服务器 simulation_generation/ras_layout.py，核对 placement.json 的 import_pose 和 initial_center。不同策略使用独立输出，禁止复用旧仿真。查看 checks.settling_motion_scene_units，末秒 drift 不能代表全过程。100 出现大位移，因此 stage5 仅用于诊断。

### 003 复核与默认配置
标准 RUN/ras 输出自动启用 GeoCalib 对照。先看 coordinate_alignment.json 的 alignment_stage 和 method_detail，再读 independent_geocalib_crosscheck 的 independent、direction_difference_deg、geocalib_failure_reason。若主对齐已经用 GeoCalib，复用同一次估计不能计为第二次独立验证。当前 Stage2 优先 RAS 平面拟合，Stage5 使用 MobRT A03，物理回放仍须 --enable_mobrt。不要把 A03 success 写成物理通过。view/scenes.html 仅展示 RAS 路线，Astra 独立结果在仿真agent目录。

## 12-22 运行与复核补充

- 测试仿真agent 的 tools/run_ras.sh 默认使用服务器共享 Hugging Face 缓存并离线加载。可显式设置 HF_HUB_CACHE 和 HF_HUB_OFFLINE。模型缺失时核对缓存及实际加载日志。旧 _pre_dedup_masks.pkl 没有完整置信度及去重结果，不能当 Stage 3 输入。
- tools/stage5_a03.py 把房间地板与桌面分开，缺少支撑实例时允许 unknown。全 floor 时优先使用尚未询问的补充帧复核一次。仍无物体支撑边时检查 support_check.json 与 support_map.json。A03 不支持全地面图，不能仅据此断言识别失败。
- view/viewer_pages.py 在第四项优先展示同源 mesh，原相机回放由 media_sources.source_camera 指向本次物理目录中的 source_camera_replay.mp4。分别核对同一 run 的 render_case.json、review.json 与 check.json。源视角自动通过不等于人工确认几何质量。
