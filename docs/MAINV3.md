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

### Stage 5 首次放置与复核证据

在 tools/stage5_a03.py 中，request_support 接受同一次 Stage 3 的实例、去重后掩膜和采样图。首问最多 4 对原图和标注图。优先覆盖实例，同覆盖时选择能显示更多首次定位的帧，剩余名额用于补足首个位置。first_observation_anchor.frame_id 必须匹配该实例的有效掩膜，缺失时取最早非空掩膜作为候选。编号属于采样序列，需用同跑次 ras_map/source.json 对回原片。

当子物体的水平包围盒与父物体相交面积低于自身面积的 35%，或父节点疑似抽屉、门、把手时，追加复核标记。此比例仅用于筛查，不能替代碰撞检测。复核最多带两对初始上下文和两对未使用视角，未回复的请求项标 unknown。查看 a03-*/support_check.json 中 initial_mapping、anchor_sample_frames、initial_sample_frames、review_sample_frames、anchor_not_shown、review_without_extra_view、review_omitted。relations_scene_graph.json 的 integrity 保留剩余警告。缺证据时字段可为 null。solver 成功只代表求解完成。

旧跑次的 _pre_dedup_masks.pkl 与去重后 ID 不保证相同。禁止按下标直接拼接。已执行 Stage 5 的 all_instances.pkl 可能已写回最终位姿，禁止再次叠加调整。只查关系时使用 request_support，在隔离工作目录的上一级放同源 final_scene_basic.glb。传入 relation_map 会跳过 VLM。

### 抓取前的关系与物理诊断

mainv3 将本次抓取候选与 Omega 采样到原片的映射传入 stage5_a03.run。每个目标取最早 pick_frame / pick_window 起点作保守边界。只将早于边界的帧送给该目标。候选不等于接触真值。无映射或没有抓取前证据的动态目标记 unknown。静态目标仍可补视角。不同允许帧集合分组请求，可能增加请求次数。检查 support_check.json 的 pick_cutoff_source_frames、sample_frames_by_target、no_pre_pick_evidence。前两项分别用原片和采样编号。

新 all_instances.pkl 保留 support_masks_v1、support_source_frames、support_pick_candidates。仅加载受信任的本地缓存，用 tools.stage5_a03.unpack_support_masks 恢复去重后布尔掩膜及帧号。保留同源 RGB、GLB、指纹和实例对应性核对，不能由掩膜恢复未保存的位姿。旧文件缺字段时不得拿去重前掩膜直接对号。

仿真端 RAS_DETAIL_COLLIDERS 仅作诊断，逗号分隔实例 ID，按局部凸块生成碰撞体并区分缓存。未指定仍沿用原策略。固定家具诊断在 scene_verify 输出 fixed_supports，不能计作自由落地通过。先查接触历史、父体角度，再查表面间隙。背景优先用同坐标系下剔除动态目标和手的静态观测作视觉层，默认不进碰撞。地面和桌面需有几何与接触证据才能参与物理。这是后续设计，当前不自动生成背景。

### 落地与背景候选（12-26，尚未做物理回归）

- 默认 A03 用 _snap_to_surface 平移到最近顶点接触 Z=0，再按父子层级就位。旧 add_ground_and_legs 仅非 MobRT 分支调用，含固定米制桌高，不能直接用于 A1 相对尺度。A03 没有默认执行完整 _settle_furniture。
- 单变量 RAS_FLOOR_FIT=1 只为落地且托住其他物体的实例尝试倾角修正。底部薄层接触投影是否覆盖包围盒中心仅是稳定性的几何近似。原有支撑充分时保持姿态。使用相同实例、至少两个采样帧的高置信点与网格对照，在凸包底面候选中找不超过 12° 且配准残差增量不超过短边 0.5% 的旋转，再执行原落地与逐层求解。查看 A03 metrics.json 的 floor_fit、floor_snap_translation 和 transforms_before_after.json。复核真实接触、倾角、物体原位。没有点云证据就不转，不补虚构桌腿。不能靠固定家具通过。
- 新物理记录 check.json 的 support_motion 每 10 步及末步采样。落地支撑相对起始局部 Z 轴倾斜超过 5° 时标记自动复核异常。5° 是本轮预警阈值。原物理接触标准保持不变。历史结果没有此字段，不能当作已通过这项复核。
- 单独设 RAS_STATIC_BACKGROUND=1，mainv3 用校正后点云、墙地掩膜、置信度和去重后前景排除生成 view/static_background.npz。仅保留至少两帧支持的体素。通过原 view/render_case.py 调用仿真，原机位回放在非实体像素投影观测颜色，source_views.json 记录背景覆盖。纯物理轨道视频和审核图不加背景。只读回放模式不会补渲染。不可见区域保留空白，错分或静止的人手仍可能残留。背景不改变碰撞、GLB 和验收。
- 以上开关默认关闭。本轮四例交接保持原成功版本。不可将这四例作为新策略的成功证据。

### MobRT A03 求解与中断恢复

主线单次求解上限 1800 秒。082 的 25 个节点实测共 701 秒，包含距离场构建约 194 秒和布局求解约 445 秒。求解成功写出文件后仍需检查未决节点、同源 GLB 和 SAPIEN 接触。

仅在原生 A03 已经写完而标准导出中断时使用 `tools.stage5_a03.finalize(output, work, instances, masks, stage1_json=None)`。output 为隔离的空白导出目录，含同源 final_scene_basic.glb 及 Stage 1 清单。work 为其直接子目录，含原生 metrics.json、relations.json、transforms_before_after.json、final_scene_mobrt_a03.glb、support_map.json 与可用的 support_raw_map.json。传入同次求解前的实例和去重后掩膜，函数会更新内存实例位姿。先核实帧映射与实例身份。函数核对输入、求解关系、输出网格的哈希及关系图并调用与主线相同的收尾逻辑。缺少实测依据时不得填充掩膜或沿用旧物理通过记录。

### 从支撑关系到物理回放

1. Stage 3 清晰帧建模，最早可靠观测定位。先核源帧映射、点云与相对尺度。错误掩膜或过大的支撑资产要回查上游。
2. Stage 5 的 6.8 支撑判断会标记水平包围盒面积大于父级 1.5 倍的物体及抽屉、门、把手等可能附着部件。有额外视角时合并进既有复核请求。检查 A03 目录 support_check.json 的 initial_geometry_review 和 remaining_geometry_warnings。包围盒仅提示复核。固定连接无法用自由放置表达时保留未决。
3. 仿真入口仍为 view/render_case.py 调用 simulation_generation/run_mobrt_scene.sh。自定义 final_scene_stage5.glb 用 RAS_IMPORT_POSE=refit 时，RAS_REFIT_POLICY 默认 auto，先走原摆放，只有同一支撑面上物体碰撞导致准备中止才在新临时目录重试一次。强制对照时分别设 legacy 或 observed_first。原姿态直放 stage5、初始快照和预置场景不触发重试。
4. observed_first 优先大件，先试随父物体平移的原水平位置。局部搜索半径为父物体较短水平边的 20%，足迹覆盖至少 35%。检查地面及同层碰撞体，阈值为试验参数。顶点穿入检查可能漏掉边面交叉，仍需物理验证。查 refit_retry.json 和 placement.json 中的 refit_search。仿真位置变化不会写回 Stage 5 GLB。
5. 核对导入数量、check.json、review.json 和源机位视频。物理接触通过不保证资产外形、漏件和原位正确。只读取本次创建的检查目录，历史结果用显式复用入口。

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

## 支撑关系检查与补救

以玩具车为例，箭头从物体指向直接承重者。正确关系应为“玩具车 → 床头柜 → 地板”。即使“玩具车 → 抽屉 → 地板”能走通，也要回看原帧，确认抽屉网格是否真的包含柜顶。关系完整、摆放正确、物理稳定分别验收。

### 主线现状（7d8e5f8 加服务器工作区修改）

1. Stage 1 识别物体，SAM3 分割实例。Stage 2 确定重力和点云坐标，Stage 3 在同一世界系生成并配准资产。先核对原帧里可见的目标与承重家具、掩码和 final_scene_basic.glb 实例。缺少柜体时，Stage 5 无法凭关系补出网格。
2. tools/stage5_a03.py 自动路径从带实例标记的图中选最多 4 帧，请 VLM 为每件物体给出直接支撑者，每帧按原图、同帧标注图成对发送。Stage 1 批量识别只附图，不将服务器文件路径写入提示词。Stage 5 可额外回答 missing:<家具名>，作为未验证线索回查类别、掩码和网格。求解器仅接收已有 ID、floor 或 unknown，缺失线索转 unknown，不自动创建资产。缺少带标记的证据会报错。人工 relation_map 仅作对照，单独登记。
3. issues() 沿父节点检查未知或不存在的对象、自环、循环和水平投影包围框分离。若全部指向 floor，也触发复核。有可用补帧时最多另选 2 帧，对可见疑点复问一次，再检查。查看同次 a03-*/support_check.json 和 support_map.json。复核后仍全为 floor 会阻塞当前求解，水平重叠也不能证明竖直接触。
4. MobRT A03 按关系调整已有资产，核对 relations_scene_graph.json 和 final_scene_stage5.glb。SAPIEN 回放需另启 --enable_mobrt，核对实际导入名单、初始穿插、落稳位姿和指定支撑接触。仅有 GLB 或回放文件不能判定整场通过。
5. 12-24 新增诊断（已有离线证据，未整链验证）：`tools/support_integrity.py` 逐件走完支撑链，给出 `direct_breaks`（首个断点类型 unknown / missing_asset / cycle / self_loop，水平冲突单列 geometric_conflicts）、`affected`（连带缺失实例）与 `chains`；`tools/stage5_a03.py` 的 `request_support` 不再对引用缺失资产的节点重复问 VLM，改写 `support_check.json` 并保留 `support_raw_map.json`；`run()` 写 `a03-*/support_integrity.json`、`ras/instance_reconciliation.json`，在 `relations_scene_graph.json` 附 `integrity`；`tools/agent1_export.py` 把清点表与物理导入/落稳名单写入 manifest，并记录 `ras/instance_reconciliation.json` 哈希。均只落证据，不改变 MobRT 求解与现有 `status/unresolved` 语义。

### 验收与补救规则（含尚需人工核对的项目）

- 逐件对照原帧 → 识别 → 掩码 → Stage 3 → 支撑图 → 最终 GLB → 物理导入。记录首次丢失位置。从首个错误阶段修复，仅重算受影响的下游。API 限流、响应解析失败单列，不能当作画面里没有物体。
- 对每件自由放置的物体沿链追到有证据的地板。分别列出直接断点和受影响的所有物体。118 的积木 → 枕头 → unknown，直接断点是枕头，积木也受影响。不能只数 unresolved。复核仍无证据就保留未知，不自动接地。手持、穿戴、悬挂和固定物单列并说明证据，当前接口不能表达时标未支持。
- 关系通但位置错，先看原帧、点云和 Stage 3 网格的高度、尺度、承重面，再对比 A03 调整前后及仿真初始姿态。若仅仿真出错，检查导入变换和碰撞体。不得靠改相机掩盖偏差。
- 在原 REPORT.md 逐例写明应有、建成、导入、稳定的实例 ID 和数量，直接断点、连带缺失、补帧结果及证据路径。漏件仅报部分完成。完整通过须同时验证重力点云、彩色实体 GLB、同源物理回放。跨阶段清点与缺资产回查属于验收要求，已按上节写入诊断文件，尚未运行验证自动闭环。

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

### Stage 3.7 物体运动和接触的联合核对

以位移检测保留的各段实例和原片帧为单位。EgoFound3R 提供手顶点接触概率，SAM 掩码提供二维归属。投影得分仅留在 dynamic_detection_status.json 的 egofound.projected_contacts，不能改写运动物体或合并两次取放。只有接触投影、没有物体运动时，保留诊断，不推断抓取。VLM 单独补入的窗口标记 vlm_only。

VGGT Omega 传递实际抽取的源帧。对同帧、同手、同一实例，用可见且接触概率至少 0.5 的手顶点核对投影和物体点云。至少 3 个顶点落入实例掩码才记录该帧。按同帧相机中心估计世界单位到米的比例，至少 8 个相机对，拟合残差 P95 超过 30 mm 或尺度不可用时不判定三维接近。gap_m 取该帧第 3 小的顶点到物体点云最近距离。同侧至少 2 个不同源帧在 30 mm 内才标 motion_and_proximity_candidate。30 mm 是本轮诊断参数，尚未按实物标定。缺失帧表、深度、运动或尺度证据时不得计为已确认接触。

pick_place_frames.json 的 interactions 供动态场景处理，motion_only 只表示运动线索。contact_confirmed 保持 false。A2 还需按手侧、物体身份、原片和独立证据确认接触窗，A3 才能验证物理抓放。日志分列运动数和三维接近候选数。旧缓存如需重判，使用同一跑次的去重后掩码与原始采样表。预去重掩码只能用于排查。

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

## 12-26 原20例补缺说明（代码已改，未实测）

- 角色 tools/run_ras.sh 在没有显式 TORCH_HOME 时使用本次运行的 cache/torch。仅将与已登记 SHA256 一致的 GeoCalib pinhole.tar 链入空目标，来源 RAS_GEOCALIB_WEIGHTS 或 $HOME/.cache/torch/hub/geocalib/pinhole.tar。无匹配时保持库原有行为。旧下载进程不受影响。
- Omega 的 --export_agent1 在 ras_map/ras_raw.npz 增存 K_per_frame，保留 K_mean。ras_map/source.json 的 camera_motion 使用原世界系相机中心和相对单位，独立验证默认 unverified。它不替换轨迹，历史数据不补造。相机改变时须联动重投影、点云、资产和原机位回放。
- 新 ras/all_instances.pkl 的 room_masks_v1 由 tools.stage5_a03.unpack_support_masks 解包，wall、floor 各取第0组，搭配 support_masks_v1 使用。索引为采样帧，核对源帧映射和坐标变换。旧数据不自动补齐。背景仍由 RAS_STATIC_BACKGROUND=1 单独开启。
- RAS_FLOOR_FIT=1 仅对有子物体的落地支撑启用。初始点网残差大于0.10先检查Stage 3。其余在12度以内最多取64个方向，要求底面支撑裕度至少0.025且残差增量不超过0.005，依次优先残差小、裕度大、角度小。查看 floor_fit.reason 及候选计数，未找到候选时保留原姿态。几何筛选不代替真实仿真。

### SAPIEN 物理失败后的单次重试

在 --export_agent1 --enable_mobrt 运行环境设置 RAS_PHYSICS_RETRY=1，使用 RAS_IMPORT_POSE=refit 和 RAS_REFIT_POLICY=auto。首次失败且物体清单完整、父节点已知、没有固定支撑、存在非地面子物体接触/漂移/穿地异常时，view/render_case.py 复用相同视频、GLB、关系图和相机，在独立目录用 observed_first 从观测位置局部重排一次。已因摆放冲突切换过则不重复。原来的 Stage 5 GLB 不变。只有重试的对象和父节点完全一致、无固定支撑、无遮挡验收错误、物理与原机位自动检查通过、支撑峰值倾角不超过5度、视频存在且进程正常时才选择重试结果。查首轮目录 physics_recovery.json、view/render_case.json 的 media.simulation.physics_recovery 和 agent1_manifest.json 的 checks。导入或落稳名单缺失时不得进入 review_required。此开关不修复缺件、错误关系或错误几何，原机位复核不能单独验证真实轨迹。

## 12-27 Stage 2 地板复核（代码准备，未实测）
仅 mainv3.py --export_agent1。src/geometry_utils.py 的 verify_floor_alignment 在既有房间变换后按不同帧对水平掩膜做高度与法向一致性检查。每帧最多一票，至少3帧且不低于采样帧的25%。候选倾角≤5°，组内法向差≤3°，高度容差为场景稳健跨度的1.2%，若平面下两倍容差之外的点超过5%则拒绝该组。相机侧、原点和有效独立GeoCalib方向（分歧超过10°）冲突时暂停。阈值为待标定初值。几何一致时修正原始R/t后统一应用到点云与相机，method_detail 为初选信息，最终值读 coordinate_alignment.json 的 R、t、floor_alignment_audit。未通过保留诊断点云、相机及JSON，停止建模。未见地板时可能无法判定，仅台面可见仍可能误判，几何一致不代表已验证真实地板或家具稳定。

### 重力优先验收
--export_agent1 先在 ras/view/gravity/floor_profile.gif 输出等比例旋转侧视，黄色虚线为Z=0，青色为通过复核的掩膜采样点，未确认时只显示观测。Stage 2 未确认时停止。导出成功再由同一个 view/render_case.py gravity_profile 叠加原始点云和同坐标Stage 5橙色网格顶点，保存 mesh_profile.gif。需要服务器DroidSansFallbackFull和DejaVuSans字体。静态几何与动力学分开验收。before_profile 和 holdout 仅为068对照实验。

## 落地家具与点云的联合对齐（已改代码，未实测）
Stage 2 floor_alignment_audit.status 为 geometry_consistent 时默认开启 A03 的 RAS_FLOOR_FIT，显式0关闭用于对照，旧证据须显式1。仅处理支撑其他物体的落地根节点。按同一实例去重掩膜取多视角高置信点，交替分组，拟合组按底面旋转并模拟原生贴地，水平位移不超过较短边5%。复核组比较原始位置、原生贴地和候选位置，任何视角归一化误差超过原生贴地0.005则拒绝。保留尺寸和材质，不把低精度网格强行拉伸。原生实际贴地量与预测不一致则报错。查 metrics.json.floor_fit、agent1_manifest.json 中 checks.floor_fit_review。未决只输出诊断，不签收。需核对启用前后相同点云、GLB、掩膜与支撑图下的底面接触、点云距离、子物体漂移和倾倒。

## 桌柜水平面和初始碰撞
开启 RAS_FLOOR_FIT 时，落地且支撑其他物体的桌柜优先使用网格上部面积加权平面法向对齐+Z，点云约束平移，子物体保持原观测位姿再由A03求解。level_review 需检查物理，不能仅以近底覆盖代替接触。图中 integrity.gravity_leveled_supports 非空时 view/render_case.py 默认设置 RAS_FLOOR_CLEARANCE=1，显式0关闭。该项只对custom refit导入有效，使用实际凸碰撞体检查，沿水平轴移动一组落地物体及子节点，限制在短边15%以内，失败时报错。位置差见 placement.json 的 floor_clearance。主GLB未烘焙此平移，交接需带placement。068实测为显式开关，自动传递分支未全流程重跑。

## 落地家具验收口径（本次代码准备，未运行）
- tools/ground_fix.py 对标为 floor 的 table、cabinet、desk、nightstand、dresser、sideboard 均检查，不要求有子物体。无可靠顶面不强制调平。其他类别只沿用有支撑子件时的底面拟合。不能假设所有实例都有水平顶面。
- tools/stage5_a03.py 对 A03 导出 GLB 再拟合，图内 integrity.floor_surface_audit 保存初始角、导出角、最低 Z、拟合状态。导出角缺失、超过1°或最低点偏差超过0.0001场景单位进入 floor_fit_review。status=success 只说明关系求解，不等于验收。
- view/render_case.py 对 floor_fit_checked 或已有扶正记录默认启用初始解穿，显式0可做对照。simulation_generation/ras_layout.py 只处理 custom refit 场景中识别到的落地根节点碰撞，不保证所有子件或视觉网格无交叠。scene_verify.py 对全部导入的落地实例记录相对于初始姿态的峰值倾角。峰值超过5°按已有 scene_review.py 判问题。tools/agent1_export.py 将 placement 路径、哈希、解穿位移与 support_motion 收进 checks。新规则待068回归，绝对角、稳定性、完整性分别验收。


### 068 分阶段对照
沿用 view/scenes.html 的五个标签。在同一原片、帧映射和世界系下，依次核对 SAM3 分割和实例编号、抓放前后原帧、地面修正前后点云、Stage 3 与 MobRT A03 网格叠加点云、仿真导入与落稳。候选帧不算接触真值。记录最早偏差与下游影响，不能用扶正替代支撑复核。
mainv3.py --export_agent1 在有重力剖面输入时复用 view/render_case.py 的 gravity_profile，将基础 GLB 叠加图写入输出目录的 view/gravity/basic_profile.gif，与 floor_profile.gif、mesh_profile.gif 使用相同点云。view/refresh_view.py 从当前 run_dir 读取这些文件，显式 media_sources 优先。对照分支另在 view/cases.json 登记 floor_before、labels_start、labels_later、before_pick、after_pick、before_place、after_place、physics_compare，并在 stage_notes 标明方法、源帧与范围。仅刷新网页执行 python3 -B view/refresh_view.py。缺素材不跨跑次补图。

### MobRT A03 后的落地物解穿
mainv3.py 启用 Stage 5 并用 mobrt 时，tools/mobrt_a03.py 在分层贴合后、写位姿和 GLB 前调用 tools/refine_inter_object_placement.py 的 separate_floor_groups。复用旧 Stage 5 的 AABB 与 FCL 表面相交检测，限定一次遍历、48 次检测、25 秒软预算，单次底层调用不能抢占。只尝试小幅 XY 位移，整组子节点跟随，不改变高度、姿态或关系。需 python-fcl。未完成或未解记录到 integrity.floor_fit_review。网格相交不能证明实体穿透深度，也不能排除完全包裹。仿真碰撞体仍独立复查。以 check.json 的逐步倾角、review.json、导入前后位置及完整性共同判定。


RAS_FLOOR_FIT=1 时，A03 分层贴合后、解穿前，用 ground_fix.seat_floor_leaves 检查没有子节点的落地物。仅在 32° 内寻找凸包质心投影落在支撑面内的邻近姿态。凸包为近似，须核对点云和动态偏转。没有候选时保留原几何并记入 floor_fit_review，不自动横放或固定。


## 五例配准与可选 3DGS（代码已接入，等待实测）

主入口 mainv3.py 在 Stage 3 原尺寸校准后、基础精修前调用 tools/rescale_meshes_by_pointcloud.py 的 refine_first_frame_registration。RAS_FIRST_FRAME_REFINE=0 关闭整段，RAS_RELATIVE_SCALE=0 只关闭新增的等比例修正。默认先做首个可靠帧的受限平移，再用同编号去重掩膜的 3–6 个观测，遇明显位移停止。至少两个轴跨度稳定且一致才尝试以底面包围盒中心为锚的统一缩放，单次限制在 0.85–1.15，禁止分轴拉伸。首帧分块留出和末个独立观测的点到最近网格顶点距离中位数都须下降超过 5%，90 分位不增，且中位数均小于原网格对角线的 6%。这些是候选筛选阈值，不能当作真实尺寸精度。证据不足或失败保持平移结果，查 stage3_registration.json 的 scale_status、scale_applied 和 scale_validation。离线复核用同模块 refine_cached_stage3，禁止二次缩放已处理的网格。Stage 5 落地扶正仍依赖已验证地面和 A03 完整入口。

背景默认关闭。新场景需要时，在原 mainv3.py 视频命令前设 RAS_ROOM_3DGS=1，配合 --export_agent1 --enable_mobrt 和 RUN/ras 输出。tools/room_3dgs.py 复用 068 的 gsplat 1.5.3 训练实现，要求 CUDA、去重实例及墙地掩膜、对齐指纹、帧映射、相机和原始地图。按训练帧生成初始点，隔四帧留一帧，不使用留出帧初始化。默认 6000 步，输出 ras/view/room-3dgs 下的 checkpoints、logs 和 views。缓存独立调用 python -m tools.room_3dgs --ras-dir RAS_DIR --out NEW_DIR --iters 6000。外置视角缓存仅供相同源和相机使用，以 RAS_ROOM_VIEWS=NEW_DIR/views 和 RAS_ROOM_3DGS=1 传给现有 view/render_case.py --mode simulation。不得对成功案例强制重新仿真。无背景保持上述开关关闭。只用彩色点云设 RAS_STATIC_BACKGROUND=1。

view/render_case.py 检查原片、变换和相机，simulation_generation/scene_camera.py 将预渲染的高斯颜色合成到原机位空白像素，保留实体分割区域，背景不参与物理。主管线基础版使用 13 像素前景膨胀，不含 068 实验中特定场景的掩膜补洞，不能假定达到同样精度。已有 068 四画面与高斯环绕直接用原 view/cases.json 媒体。新增实验仍需单独核验重影、覆盖、实体像素、接触和漂移。

## Stage 5 实例点云约束与物理导入（代码已写，未实测）

mainv3 → tools/stage5_a03.run → tools/mobrt_a03.py。沿用 Stage 3 去重实例、首个可靠锚帧和同世界系点。RAS_INSTANCE_REFIT=1 默认开启，0 供同输入对照。先按父子层级求解。只对原来贴合且明显偏离自身观测的子物体，以原世界位姿相对已落稳父物体重新播种，同层最多再解一次（300 次评估）。以观测到网格顶点的距离除以原网格对角线，监看中位数与 P90。目标中位数须改善至少 5%，其他已观测物不得退化，父子穿透抽样不增加，丢件或未观测同层物移动则回退。落地根节点仅复核，未自动修正错误关系。最终检查含解穿后的结果。缺点不算通过，审计见 anchor_sources.json、metrics.json 的 instance_fit 和 relations_scene_graph.json 的 integrity.instance_fit_review。此检查不替代 SAPIEN。
view/render_case.py 生成新回放时，带非空 instance_fit 的 final_scene_stage5.glb 默认使用 stage5 位姿，其他沿用旧策略。显式 RAS_IMPORT_POSE=stage5 或 refit 优先。必须核对实际 import_pose、excluded.json 和 check.json，禁用旧回放替代本次结果。

## 关系复判与地面检查（待实测）
Stage5 默认新查关系。外部固定关系须 RAS_SUPPORT_RECHECK=1 才会复核，RAS_SUPPORT_REVIEW_IDS 可指定额外 ID。复判从已有采样中选首帧、最大可见掩膜与时序补充帧，依赖可靠的抓取界线；未采到的帧需上游补采。RAS_REQUIRE_FLOOR_FIT=1 要求已验证地面及应拟合支撑面记录。检查 floor_check.json、support_check.json 与 seat_audit。


## 原 20 例按模块续跑

先读 inputs_inventory20.json，核原视频 SHA、抽帧、阶段代码与参数、地面审核、实例和同源性。只使用可信本机跑次的 pkl。以下变量由执行者按已核实记录填入。OLD 是旧 ras 目录，VIDEO 是绝对原片路径，ID 是原 case_id，STEP 按下表选择。保留成功范围，先执行一例，失败不得自动改成全量重建。

| 首错 | STEP | 实际执行范围 |
|---|---|---|
| 标签或实例分割 | masks | 可追加 --scene_json 修正类别。复用房间与相机，重新分割所有候选类别并去重 |
| 资产生成 | 3 | 重建该场景的资产。旧 all_instances.pkl 可能已经删减实例，缺件应回 masks |
| 基础网格位置 | register | 基础 GLB 加掩膜重新首帧配准，不生成网格，不重估全部尺寸 |
| 支撑或穿透 | 5 | 复用基础位姿，只做 MobRT A03。人工直接父表用 --support_map 及 RAS_SUPPORT_RECHECK=0 |
| 只缺展示或回放 | 不进 mainv3 | 沿用 view/render_case.py，核对 GLB 和碰撞体来源 |

```bash
ROLE=/mnt/data_8THDD/lza/workspace/robot_world_ws/src/agent合集/测试仿真agent
JOB="$ROLE/test/output/2026-12-29/agent1-placement-20-01/${ID:?}/repair/${STEP:?}"
export RAS_REQUIRE_FLOOR_FIT=1 RAS_FLOOR_FIT=1 RAS_INSTANCE_REFIT=1
bash "$ROLE/tools/run_ras.sh" "$JOB" mainv3.py --input_video "${VIDEO:?}" --output_path "$JOB/ras" --export_agent1 --vggt_model vggt_omega --stage5_method mobrt --resume_ras "${OLD:?}" --resume_from "$STEP" --stop_after 5
```

按需要把停止点改成 2（分割后）或 3（基础 GLB 后）。停止点 5 只导出，不算物理通过。需要连续回放时将 --stop_after 5 换成 --enable_mobrt。仅缺回放不要重复跑 5。地面错误禁用旧变换，核对类别后用 --scene_json 从 Stage 2 重建。

输出目录须全新。保留 resume.json 指向的源目录和软链接目标，跨机器交付需带齐引用。room.pkl 在房间审核后保存，stage2.pkl 在生成资产前保存。旧跑次缺缓存、地面审核或映射时先找同源证据。新 Agent 1 默认省略重复 RGB 与点云的 _pre_dedup_masks.pkl，确需旧版去重调试时才设置 RAS_KEEP_PRE_DEDUP=1。人工核对阶段版本，文件存在不等于通过。

### Stage 5 部分修正与回退诊断

传入 --support_map 时默认复用父表。RAS_SUPPORT_REVIEW_IDS 与已有父表一起使用必须显式开启 RAS_SUPPORT_RECHECK=1。先确认模型可用及发帧授权，404 不重试同一请求。首轮与复核各选最多四个视角（按目标组），优先使用抓前图像，未决项不能算物理通过。手工修正请传完整实例父表并清空复核 ID。

同层重新贴合会记录各候选的点云误差、父面穿入和 retry_reasons。整体被拒时，仅保留通过原误差检查且与所有回退同层物体包围盒分离的目标。该检查只防混合位姿引入同层重叠，仍需检查实际碰撞、指定父件接触、倾倒、漂移和导入数量。修改尚待实际仿真验证。

### 按指定父件零接触记录复核落点（试验开关）

仅给已确认的可移动子件设置 RAS_CONTACT_REPAIR_IDS（英文逗号分隔的实例 ID，默认空）。输入为原 Stage 3 基础网格、直接支撑表、实例锚点与同源坐标变换。先核对原视频中承托实体是否真的被建出，不能用就近物体代替。保持相同支撑表只适用于隔离几何算法效果。

tools/mobrt_a03.py 按支撑深度调用 MobRT 的 _settle_manipulands。原算法提取朝上表面、对齐底面高度，再用 CEM 优化平移，损失含初始位置偏移、穿透和支撑。新增 reseat_contact 在同层重试后处理指定节点，限制在同一高度附近，检查底部采样覆盖、对父件的有符号距离、邻近对象及该件点云锚点，记录 a03-*/contact_retry.json。coverage 是表面网格邻域覆盖估计，不能替代 SAPIEN 接触。阈值按当前 RAS 数值尺度，未做绝对尺度标定。检查发生在最终地面组平移之前。

下游仍使用相同 GLB 的 custom 回放核对每个物体的父接触、位移、倾倒。新增接触但明显偏离源点云仍判失败。缺父件回分割或资产生成，附墙件要核安装约束，不可按普通可移动物体贴到地面。

仅验证叶节点时，可把 RAS_CONTACT_BASE_A03 指向已完成的同源 a03-* 目录。须与原基础 GLB、父表、地面拟合、锚点一致，复用已求解位姿并核对输出边界，不重复全层求解及地面组平移。SDF 仍重建。主管线对求解子进程限制 600 秒。若仅局部接触改善但实例偏离点云，仍标未通过。

零接触局部复核 v2 在底部采样外要求包围盒中心投影周围两圈网格都有支撑，减少柜沿误判。中心投影只作稳定性近似。锚点中位误差超过物体包围盒对角线时记 parent_or_asset_review，不继续在可疑父面微调。先用抽样筛选并排序，再按序对最多六个候选用全顶点验证，找到首个合格位置即停。若依旧无解，核对真实承托面、掩膜和实际碰撞体。不得降低接触要求换通过。

### 静态承托面首帧误分修正（实验，默认关闭）

仅给人工确认静止、直接落地且网格只剩顶板的家具指定 RAS_STATIC_SURFACE_IDS。禁止用于抓取物、活动部件、悬挂物或搁板。使用原 mainv3.py --resume_from register --resume_ras OLD，打开 RAS_FIRST_FRAME_REFINE=1。不能同时复用 RAS_CONTACT_BASE_A03。若上游标签或网格错误，本开关无法代替分割建模。

tools/ground_fix.restore_static_surface 对照首次掩膜与网格来源帧，要求首次掩膜很小且高度冲突，至少四个大面积近水平视角、尺寸相容、至少三个独立验证视角且通过比例不低于 75%。保留网格颜色和尺度，以来源帧观测的顶面高度和水平范围配准，并用原 _synth_legs 按相对高度补四个推断支脚。支脚仅为模拟几何，不是实测结构。变换与各帧误差见 ras/stage3_registration.json。须复核支脚在地面、原物体与台面实际接触、相邻物体碰撞和原片投影。仅为受控试验，未通过不得发布为成功。

## 同一实例的四阶段对照

沿用 mainv3.py 和 view/render_case.py 的 SAPIEN 回放。按 Stage5 位姿导入后，默认从本次配置和 check.json 输出快照。RAS_EXPORT_SIM_GLB=0 关闭。先核对 input.json 指向的网格哈希、配置、placement 与实际 actor 集合。角色缺失不能推定为识别失败。

| 观察点 | 文件 | 查什么 |
|---|---|---|
| Stage 3 | ras/final_scene_basic.glb | 首次静置帧、多帧掩膜点云、底面与水平面、相对尺度 |
| Stage 5 | ras/final_scene_stage5.glb | 父表、位置变化、支撑覆盖和穿透 |
| Stage 6 导入 | 回放输出/stage_snapshots/stage6_import.glb | 实际导入可视网格与初始位姿，核对 excluded.json |
| Stage 6 末帧 | 同目录 stage6_settled.glb | 末帧可能已经倾倒。检查峰值倾角、位移、指定父件接触和源视角 |

快照为可视网格，碰撞几何另查。snapshots.json 记录哈希。当输入旁有同源基础网格与关系图时生成 stage_trace.json。已有同源回放可用 view.render_case.export_physics_stages(output, glb, sha256(glb)) 和 stage_trace(glb.parent, output) 补展示。禁止拼接不同跑次。核对源片、帧映射和世界变换后，在 view/cases.json 原条目填 trace_source、trace_profile、trace_label，运行 python view/refresh_view.py。scenes.html 第四、五标签的联动预览是 GLB 顶点抽样，虚线从包围盒中心投影，不代表真实质心。回放成功、接触存在、全场通过分别记录。
