# Agent 3 测试 · 成功

一次连续回放中，按实际离台、搬运、承重授权、实测开爪和独立支撑审查执行。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| HOT3D 搬运期间按视野边界纠偏 | 确认搬运 60 行，机头见杯 53 行。F120 承重授权，F124 实测开爪，独立支撑满 1 秒，搬运滑移 0.65 mm。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-frustum/comparison.json) |
| HOI4D +25 mm 搬运期间朝向纸盒 | 搬运可见 80/83 行。F177 授权、F199 实测开爪，放稳满 1 秒，落点误差 3.05 mm。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/carry-gaze/comparison.json) |
| Chairbottle 历史双工位 | 局部几何对照的执行行 163/168 授权及开爪，224 重抓，603/608 再次授权及开爪；两处独立支撑各满 1 秒。 | [打开记录](../../../../outputs/experiments/mobile-iteration-20261203/REPORT.md) |

[复现入口与输入要求](../../../../docs/agent3/agent3_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

两组回放都保住离台、承重开爪和一秒独立支撑。 [两片同输入物理对照](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

HOI4D 移站试验保住 F177 承重、F185 开爪和满一秒独立支撑。[实测与媒体](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

- [固定站位的双腕运动学预检](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#固定底盘保持双腕的释放视野预检)保留 HOT3D 原解，HOI4D 23 行物体中心入画。物理默认配置继续使用已验证的 A 版。

- [五条双臂补偿测试](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#五条回放的双臂协调与提前量)中，提前一秒的限速候选在 61/61 个释放控制行达到双腕与视线容差。

- 固定发布环境后，Chairbottle 公共入口重现 637 行历史基线，木椅重抓和白椅放稳均保留。11 个记录字段逐元素相等。[执行记录](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#固定物理环境后的整段对照)

- [前桌取杯、转身、后桌放置及 40 mm 放置变体](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#单例后半链--前桌取杯转身后桌放置)（合成输入，真实 R1 仿真）。

- 2.60 m 双桌公共入口完成夹取、180° 转身、1.10 m 行驶、承重释放和独立放稳。双肘低位起步，空闲臂固定目标。[回归证据](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

- 距离、高度变体共四组通过物理回归，短距复跑同驱动。场景、站位和动作数据见[移动操作站位回归](../../../../outputs/experiments/mobile-station-matrix-20261204/REPORT.md)。

- 双桌杯从合成 3D 手部关键点生成夹爪目标，实测搬运、后桌承重开爪、撤腕和独立支撑满一秒通过。[输入和回放](../../../../outputs/experiments/hand-input-cup-20261204/REPORT.md)。

- HOT3D 同一双腕/圆柱输入通过 Stage 0 位姿门。B 物理回放确认离台、搬运、承重后开爪、撤腕后独立承重 1.004 秒。物理支撑碰撞和非同爪指对自碰都是 0。[前后对照和逐帧证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#连续物理抓放)

- HOT3D 同一冻结输入的 C 固定站位左腕补解降至 16.80 mm / 7.89° P95。D 局部支撑净空把物体同动作进度误差从 206.30 mm 降到 50.19 mm。两版均完成承重后开爪和独立支撑。[独立对照](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#物理执行的两项独立重跑)

- HOT3D 002078 的连续撤腕选项将 252→253 行的下发腕点步长从 17.32 mm 降至 8.75 mm。物体独立放稳 1.004 秒后，32 个控制行通过回接净空检查。[同一 pair 的实测 A/B](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#撤腕连续性与机头-ab)

- HOT3D 002078 的预选 XY／航向和双腕工位在实测停稳后下放，保留连续撤腕、开爪后独立支撑 1.064 秒，机头开爪时看到 131 个圆柱像素。[完整对照](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#到站前联合选位对照--b-与-d)

- HOT3D 002078 同一 pair 的 E 版在下放前到站，保留承重后开爪，撤腕后独立放稳 1.000 秒。第 279 行左臂第 2 关节实测上限余量 +0.293°，250 Hz 全段无机械越限。机头 41／41 个释放行看到部分圆柱。[整段物理与视频](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#遮挡选位和撤腕关节余量--dd-reserve-与-e)

- HOT3D 的同 pair A/B 在第 0–312 个执行行逐元素一致，B 放稳后从第 255 个源撤腕点连续回接，实测达到 44／44 个安全源点。原机械限位、撤腕净空和 1 秒独立承重通过。[逐帧证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#放稳后按源控制点续走撤腕)

- HOT3D 同一冻结 pair 的第 86–224 行按动作进度配对。局部接缝与实测滞后减速将水平实测误差 P95 从 16.04 mm 降到 9.69 mm，继续在到站停稳后下放，B 独立放稳 1.064 秒，255–298 的 44 个撤腕点均达到。[A/B 物理、视频和 HDF5](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运按源物体进度对齐)

- HOT3D 局部抬升 A/B 保持 50／40 mm 净空、9.69 mm 同进度水平 P95、实测到站后下放、独立放稳和 44 个源撤腕点。高于相邻扫掠余量的 22 行减少至 0 行。[逐帧物理与高度证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运高度按相邻扫掠安排)

- HOT3D 002078 固定工位释放构型。沿用同一 pair 和开爪前实测轨迹，共同释放区间机头见圆柱 17/27 → 27/27，独立支撑 1.004 秒，44 个源撤腕点全部达到。[数据、复现和视频](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#固定工位释放构型与右臂遮挡)

- HOT3D 沿用冻结 pair 和工位，以字节一致的最终回放验证 27/27 行机头可见、1.004 秒独立放稳和 44/44 个撤腕点。HOI4D 的 16 行搬运意图被锁定，物理搬运前的超阈下发和实测均为零，其躯干验收单独记录。[同批结果](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅开爪执行与底盘门控回读)

- 木椅独立几何检查。保留支撑时瓶底末秒 250/250 子步承重，移开实体后按重力下落。完整任务的验收结果单列。[实测 GIF 与 CSV](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅下放前的站位构型与独立承重)

### 木椅局部物理通过

固定原工位，从首次离台时实测的握姿构造连续下放。承重后实测开爪，独立支撑 250 个子步且状态跨度 0.135 mm。验收范围从已夹持的高位开始。[同批 HDF5、CSV 和 GIF](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#首次离台握姿的单测放行)

- Chairbottle 木椅实测 F217 开爪、F271 撤腕净空、1.000 秒独立支撑后 F286 接续原 F224 重抓意图，F289 双指重新接触，F297 再次确认离台。整段、白椅和限位验收单列。[原批次物理记录与视频](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-按实测时序重抓与片尾承重闭环)

- Chairbottle 的冻结整段确实两次夹起并搬运。在同一 PhysX 仿真重发 11,001 个子步至白椅后，连续承重允许先卸力，瓶速达标后开爪，撤腕净空达标后单独承重 250 个子步。另有首帧站位／躯干联合候选的静态实测。[逐子步 CSV、HDF5、视频及复现](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-白椅到站卸力尺寸运动学与首帧联合验收)

- Chairbottle 公共入口采用联合首帧解的保护版，从 F0 实际执行，木椅 F163 开爪、F212 撤腕达到净空，此后独立支撑满一秒、F229 重抓并送至白椅。全段碰支撑和自碰均为零；白椅稳定释放、取景和躯干单列验收。[实测证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-vggt-相机轨迹手到夹爪尺度与公共入口整段对照)
