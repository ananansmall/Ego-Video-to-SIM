# RAS场景生成：固定调用链、复用与三维验收契约

## 当前执行入口

[主管线](MAINV3.md) · [实景对齐](plan/scene-validation.md) · [脚本和发布](../view/README.md) · [任务卡](../../agent合集/测试仿真agent/prompt/CURRENT.md)

默认执行 Stage 5 的 MobRT A03。--skip_stage5 跳过布局，旧 RAS 需显式指定。--enable_mobrt 控制视频输入的仿真后处理。历史八例、二十例和 API 预检属于原批次，下面的固定目录与旧默认值仅用于复现旧结果。世界系、同一资产、真实观测和物理验证仍按各自证据签收。

## 早期基线和原批次约定

本文件记录统一入口及截至 2026-12-12 的核验范围。API-only 路由与固定 view 包装已进入当前源码；单次 API 请求、静态隔离、渲染器复用和场景级全流程分别记状态，不把局部通过写成整管线通过。历史结论保留，状态不倒填。

## 当前状态与证据（2026-12-12）

| 范围 | 状态 | 证据与边界 |
|---|---|---|
| SenseNova API 客户端 | 已通过单请求 smoke | 只发出此前获准的 threechair source frame 0 一张图。HTTP 200，响应模型 sensenova-6.8-flash，客户端 2607.7 ms、服务端 2602.5 ms，返回可解析关系 JSON。图片 SHA256 为 eb624b5ae98da2f15d7bc97bf5533ddb289e298a7a32768ccc38aab6bb9a442c。[请求记录](../../agent合集/测试仿真agent/test/output/2026-12-12/sensenova-closeout-01/artifacts/client_threechair_source0_smoke.json) |
| API-only 静态隔离 | 已通过 | 当前源码 19 个模块 AST 可解析；未发现聊天模型权重加载器；保留 CLIP embedding；本地/其他 VLM ID 被拒绝。[回归结果](../../agent合集/测试仿真agent/test/output/2026-12-12/sensenova-closeout-01/artifacts/static_vlm_pipeline_isolation.json) |
| mainv3 view case ID | 已通过定向回归 | 同名 image.mp4、不同内容 SHA 生成不同 case ID；同源 cloud/mesh 两个调用保持相同 ID。回归 stub 掉 renderer 子进程，只验证 hook 参数，不渲染或启动模型。[回归结果](../../agent合集/测试仿真agent/test/output/2026-12-12/sensenova-closeout-01/artifacts/view_case_id_collision_regression.json) |
| 固定渲染器入口 | CLI 与复用 smoke 已通过 | view/render_case.py --help 可运行。渲染负责人报告 EgoDex 11 cloud 复用、threechair mesh 与 simulation 复用、errors=[]；入口记录见 [view manifest](../view/manifest.json)；simulation 原有失败验收状态继续保留，复用不代表仿真通过。 |
| 既有 Stage5 112 记录 | 历史阶段运行通过，非本轮新版全流程 | 2026-12-11 HOI4D112 Stage5 日志记载 Stage5 完成；同跑次 SenseNova 关系调用记录为 6.8、HTTP 200、5 个目标均有解析结果。[Stage5 日志](../../agent合集/测试仿真agent/test/output/2026-12-11/eight-full-acceptance-01/hoi4d112/logs/stage5_112_sensenova_launch.log)、[API 记录](../../agent合集/测试仿真agent/test/output/2026-12-11/eight-full-acceptance-01/hoi4d112/artifacts/vlm_sensenova_112/sensenova_relation_call.json)。这是已有历史证据，不扩大为当前源码下 Stage5–6 全链路验收。 |
| 新版完整 mainv3 | 未验证 | 本轮没有重跑八例，也未执行全新 mainv3 场景。Stage1、Stage3.5、Stage5、Stage6 的新版本整阶段 API 运行结果未由单请求或静态隔离替代。系统 /usr/bin/python3 执行 mainv3.py --help 因缺少 torch 导入失败；入口应使用已配置 RAS 环境 /mnt/data/lza/conda_envs/ReplicateAnyScene/bin/python3.11。 |

本轮 smoke 与回归文件位于 [API-only 收尾运行目录](../../agent合集/测试仿真agent/test/output/2026-12-12/sensenova-closeout-01/)。它们验证客户端、路由静态条件和 hook ID 隔离；不构成 Stage 1–6 全流程质量验收。

## 主管线固定调用

1. Stage1：mainv3.run_stage1 → tools/generate_scene_json_stage1.py，视频关键帧→VLM物体/关系JSON；统一SenseNova sensenova-6.8-flash。已有直接API成功脚本可作为接入证据，已有sensenova_client应集中复用；框/mask仍归SAM3。只看抽样帧不能声称全视频真实首观测已找到。
2. Stage2：mainv3.run_stage2 → VGGT-Omega/SAM3跟踪去重→点图、深度、相机、实例mask与坐标矩阵。复用已核同源矩阵；MobRT A结构几何可作为对齐候选，方向、真实地板高度、单位尺度分别验。未经确认写unverified，不能只凭z轴朝上说地板已正确。
3. Stage3：mainv3.run_stage3 → 已有SAM3D/原尺度校准/首观测锚点/基础精修。清晰可靠建模帧和最早可见摆放帧分开。参考点云与mesh必须同系，SAM3D到点云的尺度/姿态变换留痕。Stage3.5的视觉验证也使用6.8，不再加载本地VLM；API不可用记录failed而非静默换模型。Stage4禁用。
4. Stage5：原run_stage5关系与几何助手；明确on_top/inside/held/unknown和具体parent实例。可用已接MobRT原生支撑面/SDF/位置优化做固定条件候选。600秒未收敛保留失败状态/中间几何，不在同一例无限反复跑。不要把inside再重贴到顶面，不以固定0.75米桌高推翻源观测。
5. Stage6原职责是材质/物理参数标注，启用与否明确记载，不把MobRT重编号伪称原Stage6。
6. 仿真与固定 view 出口：mainv3.main 收尾调用 run_view_posthook，依次走 view/render_case.py --mode cloud 与 --mode mesh；只有 --enable_mobrt 且同跑次 relations_scene_graph.json 含非空 scene_graph_objects 时才走 --mode simulation。hook 将输入视频、最终 GLB 和关系图 SHA 写入 simulation 输入副本。渲染器继续检查源 SHA、关系实例与 GLB 节点匹配，再调用 simulation_generation/run_mobrt_scene.sh → scene_input.py / scene_check.py prepare → scene_export.py 调 MobRT A04 → scene_verify.py / SAPIEN PhysX。实际入口默认录制视频；comparison.mp4、check.json 与 review.json 分开判定。八例中的 HOI4D112 graph 实际含 5 项 scene_graph_objects，每项有 instance/category/inst_idx/relation/parent 字段；hook 检查非空列表，render_case 再核关系实例名与 GLB 节点匹配。当前固定仿真调用路径为 run_view_posthook → view/render_case.py。

现有独立回放命令形态：
```bash
SCENE_RECORD_VIDEO=1 MOBRT_ROOT="$RUN_LOCAL_MOBRT_ROOT" SCENE_PYTHON="$VERIFIED_MOBRT_PYTHON" bash simulation_generation/run_mobrt_scene.sh --video "$SOURCE_VIDEO" --ras-dir "$CASE_RUN" --mesh final_scene_stage5.glb
```
变量必须指同run隔离根和已验环境，不能把占位符当实际命令。输入目录要有同来源关系图、最终关系、相机/点云等既有adapter所需文件。非零退出也保留媒体，区分导出失败、接触失败、源视角失败，不能仅看退出码。

## 统一入口的可执行命令

下面是一次新运行的入口模板。先填入经授权的原片和唯一运行目录；RAS Python 与依赖使用服务器已配置的项目环境。SENSENOVA_API_KEY 可由环境变量提供，也可由 ~/.config/opencode/opencode.jsonc 中 SenseNova 配置提供；不要把密钥写进命令日志。

~~~bash
RAS_REPO=/mnt/data_8THDD/lza/workspace/robot_world_ws/src/ReplicateAnyScene
RAS_PYTHON=/mnt/data/lza/conda_envs/ReplicateAnyScene/bin/python3.11
VIDEO=/path/to/authorized/source.mp4
RUN_ID=unique_run_name
RUN_DIR=/mnt/data_8THDD/lza/workspace/robot_world_ws/src/agent合集/测试仿真agent/test/output/YYYY-MM-DD/$RUN_ID/ras
mkdir -p "$RUN_DIR"
cd "$RAS_REPO"
PYTHONPATH="$RAS_REPO" "$RAS_PYTHON" mainv3.py \
  --input_video "$VIDEO" \
  --output_path "$RUN_DIR" \
  --vggt_model vggt_omega \
  --vlm_checkpoint sensenova-6.8-flash \
  --enable_stage5 \
  --enable_mobrt
~~~

--enable_stage6 会额外启用 Stage 6 材质与物理参数标注；默认关闭。--enable_mobrt 必须同时指定 --input_video 和 --enable_stage5。Stage 1 至 Stage 3.5 由 mainv3 正常入口执行；Stage 4 固定禁用。普通调用不传 --scene_json，否则 Stage 1 使用手动 JSON，stage1_vlm_provenance.json 会标为 manual input。若只需从已有合法产物刷新固定 view，使用 python view/refresh_view.py 更新已有媒体链接；该命令不会运行模型或新建渲染算法。

## 固定view与结果

主项目view/保留已验证渲染模块/最小调用封装、唯一index.html、案例manifest。调用者向manifest提供合法run的source/hash/模型/坐标/实例计数/状态/媒体路径，重复打开只读已有文件。输出证据仍在agent test/output日期run，不移动旧产物。HTML固定三项：重力对齐后的点云、关系调整前后实体GLB、SAPIEN实拍渲染回放；GLB必须真实不透明三角面而非顶点scatter。显示时GLB Y-up导出矩阵和内部Z-up只转换一次，不能把显示修正写回资产。原帧图仅作辅助。缺文件占位明确未执行/失败阶段，不能换历史视频或旧GLB。

## 成功组件与未通过边界

已验可复用的是上述调用入口、成功API输入格式、已解码表面渲染和原生SAPIEN导出/录像；不等于八例场景质量通过。双椅物理接触曾通过，但不同GLB哈希/源深度复核未过仍需分项。151等不收敛/被排除对象必须记录。

成功基线冻结视频/帧/mask/模型版本、原始和最终资产SHA、前后T、运行命令/配置、代码版本、GLB节点和物理actor覆盖、触地/漂移/穿模/源观测一致性、渲染模块和媒体解码校验。首次成功可复现后才登记golden，不把仅有文件当success。

## 性能probe的范围

性能agent审计八例全部日志和资源，初次有控制的优化实验只选1个冻结代表例（必要时再加1个回归例），不是把八例全部重新生成。候选通过同源等质量检查后，再验证八例缓存/实例/媒体清单不回退；若性能改动影响算法或输入需跑对应受影响用例，不无限泛测。计时区分单阶段和整管线，仿真12秒不是墙钟12秒。

## 新HOI4D独立验证

八例之外选一个此前未使用的原片，保留选择依据和SHA。待统一API-only与view入口完成后，用同一主管线运行一次，所有VLM走6.8，输出三视图。源身份/坐标/依赖预检失败就停止，不拿别的视频缓存继续；质量失败只保留诊断结果并具体归因。新例跑通并严格验收后冻结为成功复用案例，失败不得换例掩盖，后续修复沿用同一run断点和调用。


## 同源坐标与三视图复核

Stage 1 清点可见对象。Stage 5.1 使用实例级证据和 6.8 判定 child / parent / on_top / inside / held。Stage 5.2 是几何布局，可以比较 RAS 与 MobRT 的方法；后续 MobRT 导出和 SAPIEN 步进独立记录。手持、未知父物体及匹配不到实例时保留未确认状态。

Stage 2 唯一世界变换以已核地面和重力为凭据。黄色标记是世界 (0,0,0)，世界 Z 向上、重力向 -Z。相机外参只控制视点。点、资产姿态、相机外参以及 SAPIEN 的地面从同一世界转换，GLB 导入导出轴约定各转换一次。只有平行法向、临时基面或地板高度不明时，显示为候选/未通过。

固定 view 的 GLB 视图并排显示源帧、Stage 3、Stage 5、MobRT 仿真前布局。比较实体时共用机位与取景范围。缺少同源 GLB 或同机位证据则明确标注。仿真展示同一最终 GLB 的 SHA、实例导入数、可视网格及材料来源、初始姿态和任何尺度/坐标转换。物理简化只能作用于碰撞体。环绕与第一人称分开，第一人称使用原始采样帧 K 和对齐后 w2c，不用自动后退取景。按实际有外参的帧标注覆盖，不能把静态截图或改变机位的预览算作原相机回放。

双椅旧页面的展示 GLB 与物理输入 SHA 不同，该回放仅作为历史参考。若姿态漂移发生在物理步进前，归入导出/布局差异；步进后再检查接触、穿模和漂移。源一致性和场景质量须独立验收。


## 2026-12-12 当前优先任务与两项不可分离约束

本节按用户最新要求覆盖历史派发的优先级。先完成至少20个不同源视频的Stage2重力方法对比与真实三维点云渲染。一个视频的不同帧、编码、缓存或方法不得重复计为多个案例。允许复用同源VGGT点图，重跑既有重力方法；逐项记录复用来源、方法源码入口、R/t、法向定向证据、相机变换与渲染路径。不得把原始相机坐标点云标成重力对齐结果。151与002必须实际修复并呈现旧新对比。

1. **唯一世界系。** 每案例建立明确T_world_from_raw；点云、Stage3、Stage5、MobRT布局、相机外参和SAPIEN从这一变换派生。内部Z向上、重力-Z；GLB导出Y-up仅为格式适配，读回只逆一次。原点可以不同，不强制位于相机或真实房间地板；黄色O就是所记录世界零点。重力方向、原点/地板高度、物理尺度分别验收，不能因缺墙面或地板绝对高度否决已经验证的方向，也不能因平面拟合成功就忽略法向正负。缺主墙只阻塞依赖主墙的完整房间定位法，不阻塞其他已有重力法。支撑面可以提供水平方向证据，不能冒充真实房间地板。
2. **同一视觉资产。** 视频实际RGB→GLB材质/顶点色→SAPIEN可视网格须可追溯；逐实例记录输入GLB SHA、节点、可视几何/材质、世界初始变换与导入差值。碰撞简化不得替换可视资产；物理步进前的额外重摆放必须归入显式布局步骤并另存候选GLB，不能隐藏在仿真导入中。仅有材质不等于颜色与原片一致，必须实看源帧对照。原始点云可作可开关视觉背景，不能无依据添加承重碰撞面。

固定HTML沿用ReplicateAnyScene/view/index.html和本地管线验收/index.html。第一项呈现20视频各重力方法三维点云、黄色O/XYZ/重力箭头和方法记录；第二项为原片、Stage3、RAS Stage5、MobRT仿真前布局，同世界机位并可叠加点云；第三项为同最终GLB的SAPIEN环绕与原相机第一视角。回放按源帧时间戳，明确静态结算场景相机轨迹与真实物体动作的区别。ISO是斜视机位，不是另一套坐标系或算法。

VLM Stage1物体清单与Stage5实例关系是两次独立调用，统一sensenova-6.8-flash。Stage5是功能阶段，内部可比较并采用MobRT A原生关系布局；A04导出或SAPIEN录像不等于调用了A03布局求解。RAS与MobRT比较须同资产、关系、初始位姿、尺度和坐标，分别计求解/碰撞/物理时间及支撑间隙、穿模、漂移，不能仅用重力方向正确宣称位置正确。

执行输出唯一目录：agent合集/测试仿真agent/test/output/2026-12-12/stage2-twenty-01/。执行组提交实际JSON/日志/媒体，根复核后发布固定HTML；页面不再以“待登记”代替具体错误或迭代动作。部分通过保留但不当完成，修复沿同源输入继续。

物理地板补充：世界原点可以任意，但房间地板或其他支撑面的平面方程必须随同T一起传递；SAPIEN地板高度由该世界系中的已验证平面决定，不得把任意z=0默认当真实地板。grid_z0等坐标辅助网格只作显示，不计为识别物体、真实承重面或碰撞体。重力方向通过不等于地板高度通过；方向有效、地板未知时可交Stage2方向，正式依赖该地板的物理接触仍需补证据。

### 2026-12-12 可复用成果与对照试验
每次先查 测试仿真agent/success/ 下的 README.txt 和 sources.json，按已验模块复用。固定展示入口 ReplicateAnyScene/view/refresh_view.py。新试验留在本 agent/test/output/日期/批次，禁止把对照分支、旧 GLB、没有来源的缓存直接升级为通过案例。
已确认的水平面提供法向，用相机所在侧辅助判定地面向上。以平面内点中心在面上的投影为局部零点，记录面类型与变换；桌面不能代替物理地板。若改零点或方向，应同时换算相机、点云、实例、支撑面和仿真，不得只移动黄点。
Stage 3 记录同一实例掩膜对应点云与网格的高度范围、中心差、首次可用帧和拟合分支。关系识别提供带实例编号的图；缺支撑物先补分割和建模，禁止强配远处同类。背景遮去人、手及移动物体。仅同源同系且姿态、材质和接触核验通过才可发布整例成功。
