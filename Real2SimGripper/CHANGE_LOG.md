# Change Log

## [2026-12-01] HOT3D 释放后尾段续验

**类型**: 新增（验证产物）  
**影响范围**: outputs/experiments/annotated-ab-20261201.ApsxqF/hot3d/

### 修改内容
- 为 strict 与 corridor 分别运行 observe_released_tail 续验；新增尾段输出位于各自 tail-run 目录。
- 更新 tail-prefix-comparison.json，沿 95 个每帧字段各自的时间轴比较 150 行原前缀，并把静态字段和 released_rest_records 汇总项分开记录。

### 验证结果
- 两个 public physics pipeline 结果均 physics_pipeline_exit=0；外层 shell rc 未单独捕获。
- 两版原150行逐字段完全相同（equal_nan=true，数值 max abs diff=0）；各追加15行没有重抓、双指接触或碰撞。
- Strict 静置验证 1.064s；corridor 1.000s；两版 3 个指定 MP4 均完整解码165帧。
- 未修改生产代码；README 与 docs/ 无需同步。

## 2026-12-01 HOT3D 释放后的物理观测

在 Agent 3 公共物理入口增加可选的已释放末态观测。默认沿用历史回放长度，打开后在原场景中延长最多约一秒。两份 HOT3D 002078 pair 各运行开关对照；严格窗与带过渡的 pair 分别测得连续独立支撑 1.664 秒与 2.336 秒。Chairbottle 与 ARCTIC 的输入诊断单列。[验收记录](outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md)


## [2026-12-01] HOT3D / HOI4D 标注源核验

**类型**: 新增（验证产物）  
**影响范围**: outputs/experiments/station-search-20261201.ZffjAC/annotated-input-audit.json

### 修改内容
- 记录 HOT3D 002078 原始 clip tar 的 150 帧官方物体位姿、右手 MANO 与 214-1 相机字段；以首帧单一刚体世界对齐逐帧核对冻结物体位姿。
- 记录 HOT3D 模型字节哈希、MANO/相机窗口文件形状，以及支撑几何属于本地模拟代理。
- 记录 HOI4D 深度拟合盒代理尺寸、两个 observed 物体锚点与 267 个 filled 帧，以及原生注释缺项。

### 验证结果
- bash pipeline/run_mobile_suite.sh check：rc=0，5 个样本几何文件与 SHA-256 校验通过。
- python3 pipeline/agent3/test/checks/check_suite_geometry.py：rc=0。
- HOT3D 源到冻结矩阵最大绝对元素误差 6.67e-16；HOT3D 两个资产副本哈希相同；HOI4D 碰撞盒与源深度尺寸最大差 5.75e-9 m。
- 未改生产代码；README 与 docs/ 无需同步。

## [2026-12-01] 四样本渲染回归与 Chairbottle 站位预览复核

**类型**: 新增（验证产物）  
**影响范围**: `outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/other-renders/`、`final-stance/`

### 修改内容
- [`outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/other-renders/results.json`](outputs/experiments/camera-follow-20261201-dgx59-F4yfIG/other-renders/results.json)：记录 456、ep4、hot3d、hoi4d 的原 compose 命令、rc、trace/verdict 来源及视频路径与解码信息。
- `other-renders/{456,ep4,hot3d,hoi4d}/`：生成四个标准渲染视频，并链接对应既有 `multicontact_trace.npz` 与 `verdict.json`；另存每样本命令和日志。
- `final-stance-manifest.json` 与 `final-stance/verification.json`：保存 Chairbottle 单样本配置副本与 CSV/视频核验结果。
- `final-stance/chairbottle/`：保存 public preflight 结果、CSV、metrics 和 replay/wrist/head 视频。

### 验证结果
- 四样本渲染顺序执行于 dgx59 GPU 4，所有命令 rc=0；`robot_head.mp4`、`robot_wrist.mp4`、`four_views.mp4`、`source_and_sim.mp4` 全部解码通过。相机字段缺省的四个样本未生成 registered-camera 视图；physics 未重跑。
- Chairbottle public `--phase preflight --plan-camera-stance` rc=0；候选 `base_fk`、头部角和 proxy clearance 与此前预览逐行一致，`base_ref` 与输入 package 路径逐行一致。没有运行 physics。
- 未修改 renderer 或其他生产代码；README/API 文档无需同步。

## [2026-12-01] Chairbottle 接触工位与转场预检

- Agent 3 在 `pipeline/agent3/stage0/station_search.py` 按复核窗和支撑 ID 搜索工位，以 R1 的关节、机身净空和头部视野检验站位与工位间路线。
- 公共预检 `stage0_render.py` 接入选项，头相机与物理渲染使用同一视场，逐帧输出目标可见像素。`pipeline/agent3/test/checks/check_contact_stations.py` 验证交互窗底盘保持、统计误差与净空。
- 同步 Agent 3 使用说明。592 帧预检，已验证 3 个工位、4 个接触窗。物理结论与复现命令见[批次报告](outputs/experiments/station-search-20261201.ZffjAC/REPORT.md)。

## [2026-12-01] 标注物体、冻结输入与执行验收

公共冻结套件校验 geometry 引用的资产和 SHA，五条清单共 17 个资产项。新增替换碰撞网格负例与 HOT3D 原生相机回投检查；公共视频入口支持显式仅合并接触窗。同步根 README、Agent 1/3 使用说明、移动工作流与交接文档。五样本输入检查、负例、HOT3D 150 帧回投和两次 Stage 1 复现结果见[批次报告](outputs/experiments/station-search-20261201.ZffjAC/REPORT.md#标注输入复核)。

## 2026-12-01 HOT3D 搬运路径与下放时序

**类型** 修改公共抓姿筛选、可选搬运几何修正和轨迹审计。涉及 `pipeline/agent3/stage2/{replay_multicontact,contact_replay_policy,audit_contact_replay}.py`。

source 与 reference 共用物理试抬；新增任务目标到下发 FK 的分层记录。在已有几何修正开关下按局部支撑净空生成搬运轨迹，并按实测网格运动分配对齐和下放时长。补充高低支撑扫掠的回归检查，同步 Agent 3 使用说明与三路交接文档。HOT3D 同一首抓从搬运到桌面独立支撑 2.204 s，落点误差 7.785 mm。[批次、逐帧证据及命令](outputs/experiments/annotated-ab-20261201.ApsxqF/REPORT.md#hot3d-搬运路径复测)

## [2026-12-01] 澄清移动抓放主管线与搬运对照

在 docs/workflow/agent_handoffs.md 和现有批次 REPORT.md 记录搬运默认值、复现参数、HOT3D 原片显示方向与头部 IK 状态。根据执行器、三份清单、解码元数据及渲染代码核对，加入主管线思维导图。

## [2026-12-01] 复核 Stage 0 前交接、两个 IK 与 HOT3D 原片转正

更新 agent_handoffs.md 和批次 REPORT.md，核对冻结输入的平滑标记、接触窗、Pink 帧和本次调度范围。交付十张思维导图及直立观看素材。

## [2026-12-01] HOT3D 002078 三模式对照源面板转正

**类型**: 新增（复核产物）  
**影响范围**: outputs/experiments/annotated-ab-20261201.ApsxqF/mode-review/、本机 outputs/ras-r1-mobile/annotated-ab-20261201/mode-review/

### 修改内容
- hot3d-three-modes-upright.mp4：仅将原四格左上 HOT3D RGB 显示区替换为原生 1408×1408 帧的顺时针 90° 画面；固定相机的三个模拟面板及面板布局均从原片保留，标签遮挡保留。
- hot3d-three-modes-upright-F090.png：保存与校正视频第 90 帧完全一致的 PNG 静帧。
- 远端原 hot3d-three-modes.mp4 从本机原素材恢复，SHA-256 与改动前一致；未改 render_modes.py 或其他原证据。

### 验证结果
- 新视频 1120×858、15 fps、165 帧、11.0 秒，完整解码通过；PNG 与解码后的 F090 帧逐像素相同。
- F090 可见源图区域与顺时针旋转参考的 MAE 为 3.73，与逆时针参考为 59.26；未改面板经重新编码后 PSNR 为 39.04–39.27 dB。
- HOT3D Aria RGB 原图 150 帧按既有帧索引映射，之后保持最后一帧；原视频共 165 帧。2D 像素点用 (u', v') = (H-1-v, u) 变换，掩码同向旋转；3D 数据与模拟未重算或变换。
- 未使用 GPU；README.md 与 docs/ 无需同步。

## [2026-12-01] 复核无接触运动学的验收范围

原批次 REPORT.md 增补五条预检的姿态与位置门、456 冻结输入的相邻帧旋转角，以及预检与执行包之间的交接范围。比对预检 trace 哈希，复算 F127→F128 目标转角并读取 F132 FK 误差。


## [2026-12-01] Stage0.0 kinematic jaw-axis diagnostic

**Type**: New diagnostic
**Scope**: pipeline/agent3/test/checks and outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/five

### Changes
- Added stage0_kinematic_axes.py to compare all five saved Stage0.0 IK rows with frozen trace targets and physical R1 pad collision geometry.
- Wrote per-frame pose, axis, pad-order, frame-flip and approach-path metrics; case summaries; input hashes; and a result report.

### Verification
- CLI self-check passed signed/unordered-axis math and rejected temporary bad-package-hash and source-frame-mismatch cases.
- Five-case Stage0.0 run passed package hash and FK-versus-prior recovery checks for 1,621 rows at 0.001 mm/deg tolerances.
- No physics steps, Stage 1, Stage 2 or production configuration changes.

## [2026-12-01] Gate fresh Stage0.0→Stage1→Stage2 handoffs

**Type**: Safety fix and targeted verification
**Scope**: pipeline/validate_mobile_suite.py, test/pipeline/test_validate_mobile_suite_handoff.py, and isolated HOI4D evidence under outputs/experiments/annotated-ab-20261201.ApsxqF/kinematic-axes/handoff/

- --phase both now blocks historical package fallback unless the caller explicitly selects --regression-replay; historical executions record historical_regression_replay.
- Promotion checks bind residual P95/max, exact Stage0 trace frame coverage, approved station and initial joint receipt hashes, Stage1 native identities, and the Stage2 seed/trajectory chain. Stage2 may preserve the Stage1 pair hash when its identity chain is valid.
- Targeted tests pass. HOI4D Stage0.0 passed the existing numeric gate, but Stage1 contact geometry aligned 0/10 confirmed rows, so no Stage2 or physics run was made.

## 2026-12-01 · 源码发布与历史归档交付

根 README、SOURCE_RELEASE.md 和 docs/plan 对齐了桌面两个并列目录、1 GiB 归档分卷及 GitHub 的发布范围。独立克隆 6e2a434 实跑桌面 7，9 个冻结输入哈希一致，113 帧、941 次物理步进，末 15 帧漂移 3.801 mm。

补齐正式 inputs，加入逐文件 SHA-256、数据署名、工作流文档的目录图。五样本共同入口需额外提供 ep4 原片。

补齐成功案例所引用的原始物理审计、负例、续跑判定、456 trace 与复现命令，以及历史 IK Agent 源码包。7 号成功页补充复现经验。

2026-12-02：增加独立恢复 README，列明五样本输入、成功版本、模型与历史分卷的用途及核验顺序。

## 2026-12-02 离线恢复说明

- 补充浅克隆来源 Git bundle 的恢复步骤。在 dgx59 /tmp 恢复到 f96a5f6，移出 archive 并补入 ep4 原片后，五样本输入和 SHA-256 检查全部通过。

## 2026-12-02 按需恢复权重

- 更新恢复 README 和权重清单，核对 ViDiHand2 模型占用与官方下载入口。正式归档交付保留实验结果与复现文件。

## 2026-12-02 新服务器安装说明

- 新增 docs/INSTALL.md，更新根 README 的运行路径及解释器选择。
- 新机器完整依赖安装尚待验证。

## 2026-12-02 · 子模块使用文档

补充场景、双手与 HOI、R1 执行三份配置和调用手册，链接到相关实现、输入和验收产物。

## 2026-12-02 · 首次运行、结果阅读与后续验收

- README 按首次部署、桌面回放、五样本冻结回归和新片接入说明命令及预期结果。
- docs/plan/阶段验收与后续计划.md 区分部署、冻结基线、新目标、原片配准和完整移动抓放，链接真实阻塞。
- 更新 outputs/README.md、inputs/README.md 和桌面 7 的使用说明，使用仓内相对路径及当次产物。
- Agent 3 使用说明纠正 both 与 physics 的区别。入口检查覆盖桌面 7 的 9 项冻结输入与五样本命令；公开源树缺少单独恢复的 ep4 原片时，五样本 check 如预期中止。

## 2026-12-02 · 最少环境快速测试

- README、docs/INSTALL.md 与 docs/agent3/SINGLE_GPU.md 按任务区分系统 Python、R1 和按需启动的 Pink，给出命令、代码入口、证据与实测边界。
- pipeline/run_mobile_suite.sh 的 check 默认选择 python3；pipeline/validate_mobile_suite.py 仅在读取运动学批准轨迹时导入 NumPy。执行与验收标准沿用原实现。
- 验证：禁用 site-packages 核对随仓四条，完整清单定位 ep4 缺片；4 项交接测试通过。同一 R1 环境完成桌面 7 真实回放和 HOT3D 单窗合并，数值见安装手册。

## 2026-12-02 · 当前执行计划与历史基线

- docs/plan/README.md 汇总当前优先级、三个 Agent 的交接、五条样本的下一步与交付要求。项目首页链接到主计划。既有计划、报告、恢复说明和验证材料保留原路径与内容。
