# Agent 3 测试 · 失败与拒收

一次连续回放中，按实际离台、搬运、承重授权、实测开爪和独立支撑审查执行。

| 验收项 | 实测结果与适用范围 | 证据 |
|---|---|---|
| HOT3D 搬运期间持续朝向杯子 | F125 已授权，直到结束仍无实测开爪；有 8 行机器人碰支撑。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hot3d/carry-gaze/comparison.json) |
| HOI4D +25 mm 全程朝向物体 | 机头有 147/269 行看到纸盒，但没有确认搬运，有 234 行机器人碰支撑。 | [打开记录](../../../../outputs/experiments/agent4-1-20261203/followup/station-view/hoi4d/gaze/comparison.json) |
| HOT3D 双手 Stage 0 | 父仓 SVD 改善了开合轴，左手目标到 FK 姿态 P95 仍为 94.87°。上述冻结物理对照不能验收这条新双手映射。 | [打开记录](../REPORT.md) |
| 456 冻结五片回归，局部网格版 | F236 授权、F239 张开并放稳，但机器人碰支撑 3 行；锁底盘期间计划超差 8 行。 | [五片同批记录](../../../../outputs/experiments/mobile-iteration-20261203/REPORT.md) |
| ep4 同批局部网格版 | F853 授权、F858 张开并放稳，但实测关节越机械限位。此回合与 Agent 4 的落点变体分开计数。 | [五片同批记录](../../../../outputs/experiments/mobile-iteration-20261203/REPORT.md) |

[复现入口与输入要求](../../../../docs/agent3/agent3_README.md) · [后续计划与交接条件](../../../../docs/plan/agent_acceptance.md)

预选三个释放航向后两片均回退到原站，HOI4D释放端仍为0/23行可见。 [两片同输入物理对照](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

## 释放站位预测的实测边界

HOT3D 在 F120 的静态头姿预测与实际相差 50.5°，使站位筛选把实际可见目标判为画外。HOI4D 的释放实际出画。逐级检查连续下放解、下发 FK、实测 FK 的头姿，再引入 XY 候选。[逐帧复核](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#释放时究竟是头姿偏了还是物体偏了)

HOI4D 移站实测偏移 201 mm，释放仍 0/9 行可见，落点误差升至 12.10 mm；保留为失败对照。[物理 A/B](../../../../outputs/experiments/agent3-station-20261203/hoi4d/xy-test/physical_ab.json)


- Chairbottle 旧的 13/20 使用了相机父连杆的轴。修正光轴后同一离线检查为 20/20。公共物理 A/B 在释放窗均未实际开爪，头部均为 0/637 帧看到瓶子。[逐帧记录](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#chairbottle-双腕物理复跑)

- 固定环境的双腕取景对照从 F142 改变下发；木椅实际开爪后静置窗口位置跨度 342.50 mm。保留实验关闭的完整成功回合。[A/B 证据](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#固定物理环境后的整段对照)

- Chairbottle 原站位预检：连续限速保持双腕可行，但木椅只有一行露出 4 个瓶面像素，白椅也未全窗入画。两处真实头部安装的渲染、输入边界和逐行 FK 见[取景记录](../../../../outputs/experiments/agent3-station-20261203/REPORT.md#木椅与白椅的到站前取景预检)。

- 双桌杯的独立预检显示头部 0/169 行看见杯，二维底盘净空未达 40 mm。通过项与失败项分开见[同批报告](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)。

- 2.60 m 双桌回归仍记录躯干参考和最小机械关节余量超限。低位起手的笛卡尔腕部插值曾导致失夹，最终采用关节空间接近。[对照与限制](../../../../outputs/experiments/agent3-station-20261203/REPORT.md)

- 高桌首测触发片尾腕部缓冲区越界，同输入修复后通过。456 当前复跑 F233–234 失去椅面持续承重，未开爪；四组双桌变体的躯干质量门仍未通过。[本批证据](../../../../outputs/experiments/mobile-station-matrix-20261204/REPORT.md)

- HOT3D 双腕圆柱 B 的实测原片跟随与最小关节余量仍未达标。右腕大误差从搬运与撤腕活动目标开始，左腕大误差集中在固定站位与撤腕。运动学审计也复现了直接回接时末段碰取物台。[分层定位](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#连续物理抓放)

- HOT3D 002078 的连续撤腕候选仍有片末源腕点偏差，最后 7 行的躯干超过既有验收包络。该候选保持独立支撑与物理净空，继续用于对照，完整轨迹验收尚未通过。[同一 pair 的实测 A/B](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#撤腕连续性与机头-ab)

- HOT3D 002078 的下放视锥对照在 65 个实测释放行都看到圆柱，但物体中心仍在下沿外，且发生实测关节越限 0.000759°。已放稳的结果和该候选的质量失败都保留。[机头对照](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#b-与-c--只切换机头视锥代价)

- HOT3D 002078 联合站位候选的释放期仍有右臂遮挡，晚段撤腕时左臂第 2 关节实测微超机械上限。固定 B 躯干的首次筛选 125 个候选无一同时满足双腕与完整视锥。[完整对照](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#到站前联合选位对照--b-与-d)

- HOT3D 002078 的遮挡选位 E 仍有 33／41 个释放行的圆柱投影中心被右臂或夹爪挡住。右腕源目标到活动任务目标已有 599.53 mm P95，整段源动作保真验收仍有缺口。物理放稳和机械边界检查通过。[分层逐行证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#遮挡选位和撤腕关节余量--dd-reserve-与-e)

- HOT3D 片尾原计划在等待独立支撑时耗尽源时钟，续跑只收到重复的源末姿。同源行位置 P95 599.53 mm 仍表示原片与执行的时间和任务偏差。早期顺序回接试验另验证了取物桌扫掠会挡住源点 281，相关失败与净空修正已记录。[失效分析](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#放稳后按源控制点续走撤腕)

- 同进度搬运首个 B 在放稳后少走了撤腕源点 255。原因是按实测落点再加一步入口缓冲，让实测可达的源点恰好被筛掉。现用固定落点确定入口参考，以实测物体检查强制净空。整个搬运的 3D P95 仍接近 50 mm，主要是保留的支撑净空和预悬停高度。[复跑和回归](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运按源物体进度对齐)

- HOT3D 首个局部抬升候选撤腕实测净空确认过晚，只走完 29／44 个源点。修复控制边界后，最终版 44／44 达到，但右臂第 5 连杆遮住释放端画面 10 行；释放连续可见与关节余量列入下一轮回归。[高度实验与物理验收](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#搬运高度按相邻扫掠安排)

- HOT3D 002078 若从下放提前引入可见性构型，承重授权从第 260 行推到第 305 行，开爪后未形成独立放稳窗。该次用于界定构型切换的执行阶段。[失败摘要](../../../../outputs/experiments/observed-hand-object-20261204/release-posture-20261205/lower-posture-failed-summary.json)

- 固定工位的释放构型暂未推广。HOI4D +25 与 Chairbottle 白椅均未选出同时满足腕点与视野判据的候选。Chairbottle 当前公共入口在第一站木椅获得承重授权后缺少实测开爪，未进入重抓。[跨样本逐帧证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#跨样本回归)

- Chairbottle 木椅获得 F167 承重授权，45 mm 开口请求可追踪，执行稳定计数为零。垂直补偿增加接触行，尚未达到连续承重与静稳开爪，重抓和白椅未完成。[逐帧证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅开爪执行与底盘门控回读)

- Chairbottle 用冻结工位与候选躯干构型到站，F131 下放。独立瓶底承重通过，整段在夹持中仍无连续承重授权，且 F82 实测关节有微小越限。保留 HDF5、逐帧表和当前失败视频。[验收报告](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅下放前的站位构型与独立承重)

- Chairbottle 固定木椅工位保持原限位。实测瓶系握姿重解使瓶底触座，卸力使速度降至约 0.001 m/s，末态倾角约 6°，开爪执行门未通过。整段重抓与白椅未启动。[逐子步证据和 A/B](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#木椅握姿变化瓶底净空和带夹爪下放)

### 木椅整段握姿回接未通过

候选在固定工位能放稳。沿实际首抓搬运后，到站握姿相对搬运锚仍有 17.82 mm／21.81° 漂移，木椅承重后开爪、重抓和白椅因此未获本次认证。[实测证据与复现](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#整段回接对照)

- Chairbottle 白椅载荷闭环的隔离诊断确认实际承重，瓶底末态倾角约 0.54°。载荷与瓶速仍波动，实际开爪和独立放稳未通过。整段首次延后重抓版本另记录底盘与白椅接触及首帧躯干越限。报告中保留修前与复跑证据。[原批次逐帧证据](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-按实测时序重抓与片尾承重闭环)

- Chairbottle 白椅等待瓶速达标后才开始卸力的对照出现高支撑冲量和速度波动，开爪授权未通过。同一实测到站状态的连续承重后先卸力版本通过了工位单测。机头到站朝向仍看不到瓶子，联合新初态的整段重新执行仍待验证。[原报告](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-白椅到站卸力尺寸运动学与首帧联合验收)

- Chairbottle 相机全段约束会改变原已通过的木椅下放，未通过开爪。保护前序交互后能无碰撞到白椅，白椅承重仍断续，机头到站后 206 行均无瓶像素，躯干仍越限。旧手链到 VGGT 的留出配准也未通过，未加载统一缩放。[原报告](../../../../outputs/experiments/observed-hand-object-20261204/REPORT.md#2026-12-06-vggt-相机轨迹手到夹爪尺度与公共入口整段对照)
