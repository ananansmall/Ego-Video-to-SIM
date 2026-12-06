# R1 移动操作 · GIF 展示与实测

先看夹爪有没有落在原片中的物体上，再看物体在仿真里靠什么移动、由哪里承重。下面每段都注明动作来源、播放速度和验收范围。五个移动回归样本都有冻结物理记录，本页另收 file-015 回投和 7 号桌面作为参照。[五样本统一验收与 HDF5](../outputs/regression/five-intake-20261202/REPORT.md) · [六个 Agent 的分工](../docs/plan/README.md)

**本轮移动抓放对照。** 同一 Chairbottle 冻结轨迹、两次完整物理执行。按局部支撑几何规划后，首段同进度误差 P95 从 255 降到 63 mm，木椅重抓与白椅放稳仍可复现。[原片与 A/B 同行 GIF、四视图和逐帧表](../outputs/experiments/mobile-iteration-20261203/REPORT.md)

## 原视频里能看见 R1 夹爪吗？

![file-015 同帧左原片，右叠加 R1 夹爪和白盖瓶](../outputs/showcase/mobile/file-015/source-gripper.gif)

**file-015，F4278–4428。** 左边保留真人手，右边把 R1 的 URDF 外观网格和带纹理的 SAM3D 瓶子放回同一镜头。源视频 30 Hz，这段每六帧取一帧，按原时间播放。手伸向瓶盖时能直接比较两套指尖的位置。对整段 409 个采样帧，340 帧能同时看到两个机器人右指；在有同帧掩膜的 62 个样本上，瓶轮廓 IoU 中位数 0.356，中心偏差中位数 37.4 px（单栏 960 × 484，测瓶时关闭虚拟夹爪遮挡）。相机采用插值后的 RAS 位姿与平均针孔内参。真实背景的遮挡关系尚未逐像素校准。该视频按轨迹摆位；独立的 F4326 物理台架试抬仍未达标。[清晰 MP4](../outputs/showcase/mobile/file-015/stage0_source_regrasp_clip.mp4) · [投影统计](../outputs/showcase/mobile/file-015/source_reprojection.json) · [SAPIEN 回投代码](../archive/sample-history/egoexplore/ep16/file015-sapien-visual.po57pK/render_r1_visual_replay.py) · [台架实测与局限](../archive/sample-history/egoexplore/ep16/file015-sapien-visual.po57pK/RESULTS.md)

## 实际抓起来以后，能搬运和放稳吗？

**7 号完整桌面，固定侧相机。** 10 月的 RoboTwin/R1 桌面实验保留了粉鸭、蓝盘和原有桌面道具。机器人实际抬升 119.57 mm，末态进入蓝盘目标；持物滑移记录为 15.76 mm。这是历史选优回合。下图 2 倍速，原视频 19.83 秒。11 月的 7 号短窗另有承重和开爪记录，独立支撑 0.532 秒，续跑漂移未达当时的 3 mm 指标。[完整桌面 MP4](../outputs/showcase/tabletop/pickplace7/pickplace7_robotwin_full_table_side.mp4) · [同次物理指标](../outputs/showcase/tabletop/pickplace7/pickplace7_robotwin_best_v2_report.json) · [短窗与续跑](../docs/success/pickplace7/README.md)

![7 号 R1 在完整桌面上夹起粉鸭并放到蓝盘](../outputs/showcase/tabletop/pickplace7/full-table.gif)

**Chairbottle，桌 → 木椅 → 白椅。** 下面连续播放一次物理回放的固定前视，4 倍速，保留整条时间轴。木椅在执行行 166 承重授权、173 开爪、224 重抓；白椅在 599 授权、604 开爪。两次各有一秒独立承重证据，白椅释放发生在片尾续跑。物理记录可复现，但第一段搬运在行 97 距原瓶中心路径最近仍有 188.87 mm。视频显示机器人能把瓶子送到目标，也能看见过程与原片存在差异。[原速四视图](../outputs/experiments/chairbottle-episode-20261202/chairbottle/source_and_sim.mp4) · [头部](../outputs/experiments/chairbottle-episode-20261202/chairbottle/robot_head.mp4) · [右腕](../outputs/experiments/chairbottle-episode-20261202/chairbottle/robot_wrist.mp4) · [物理证据与 HDF5](../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)

![Chairbottle 同一物理回合中的两次放置和中途重抓](../outputs/showcase/mobile/chairbottle/two-placements.gif)

## 其余移动回归样本

**HOT3D 002078，双手运动学，原速。** 左侧是转正后的原片和官方双手观测，右侧是同源目标驱动的 R1 全身 IK。父仓加权 SVD 使双手目标开合轴误差 P95 都低于 2°；右手目标到 FK 的位置误差 P95 为 5.39 mm，左手为 80.80 mm。这版仍在 Stage 0 前的运动学验收。HOT3D 的历史物理抓放属于另一份冻结输入。[A/B 和逐帧结果](../pipeline/agent3/test/REPORT.md#hot3d-002078-双手映射)

![HOT3D 官方双手到 R1 的运动学跟随](../outputs/showcase/mobile/hot3d/two-hands.gif)

<details><summary>展开 456、ep4、HOI4D 的实测右腕 · 同一批冻结物理回合</summary>

以下三段均为原速 3.2 秒的释放窗口。黑线是 Stage 0 目标，红线是执行回读的指垫中心。执行行号见 HDF5；接触授权、实际张开和撤腕分别记录。近景中存在自遮挡或物体出画，受力与放稳以同步 trace 判读。

**456 耳机盒。** 腕部朝向盒子，执行行 233 授权、238 张开。该批历史回合有 3 帧机器人碰支撑。[完整右腕](../outputs/regression/five-intake-20261202/456/episode/robot_wrist.mp4) · [另一次历史成功与局限](../docs/success/456/README.md)

![456 盒子落座和释放处的腕部近景](../outputs/showcase/mobile/456/release-wrist.gif)

**EgoExplore ep4。** 烧瓶靠近台面，执行行 322 授权、327 张开；此时已进入片尾续跑。[完整右腕](../outputs/regression/five-intake-20261202/ep4/episode/robot_wrist.mp4) · [回合数据](../outputs/regression/five-intake-20261202/ep4/episode/episode.hdf5)

![ep4 烧瓶释放附近的腕部近景](../outputs/showcase/mobile/ep4/release-wrist.gif)

**HOI4D。** 执行行 146 授权、149 张开。此时腕部视角主要看到轨迹线和局部台面，难以靠画面确认指垫是否贴住纸盒，这属于相机可见性问题，可对照头部和物理记录。[完整右腕](../outputs/regression/five-intake-20261202/hoi4d/episode/robot_wrist.mp4) · [头部](../outputs/regression/five-intake-20261202/hoi4d/episode/robot_head.mp4) · [回合数据](../outputs/regression/five-intake-20261202/hoi4d/episode/episode.hdf5)

![HOI4D 腕部相机在释放段的实际可见范围](../outputs/showcase/mobile/hoi4d/release-wrist.gif)

</details>

## Agent 4 · 同一条真实物理轨迹，换一组灯光

![桌面 7 默认照明和实际 SAPIEN 暖色方向光的同帧对照](../outputs/showcase/tabletop/pickplace7/lighting-ab.gif)

左侧用默认照明，右侧降低环境光并加暖色方向光。两侧共用 7 号短窗的 113 帧、同一相机、R1 网格、实测关节和鸭子位姿。图中桌面、地板和机械臂的亮暗变化来自 SAPIEN 重新渲染。113 帧的平均 RGB 绝对差为 61.77/255；这个数衡量画面变化大小，判断与原片是否更接近还需同帧光照和材质参照。这组视觉条件未反馈到控制器。本页共 8 段 GIF，涉及 7 个不同样本；7 号的完整桌面与灯光短窗来自两次实验。[原速灯光 A/B](../outputs/experiments/agent4-20261203/tabletop7-light/lighting_ab_front.mp4) · [批次报告和复现](../outputs/experiments/agent4-20261203/REPORT.md)

## 仿真做到哪一层

| 能力 | 当前可以复核 | 仍需检验 |
|---|---|---|
| 图像与几何 | 原片回投可渲染 R1 真实网格；5 个移动样本均有操作物体网格及凸碰撞体。456、Chairbottle 使用家具碰撞网格；ep4、HOT3D、HOI4D 主要用静态盒近似工位。 | 真实遮挡、材质和完整房间的还原程度；相机是否在任务中能看见物体。 |
| 物理执行 | SAPIEN/PhysX 中记录关节、底盘、动态物体、双指与支撑受力。五份历史 HDF5 已读回；Chairbottle 同一次执行能复现两次释放。 | 新映射下的轨迹误差、碰撞、滑移、放稳要逐样本重验。 |
| 泛化与迁移 | Agent 4 对冻结基线逐项改光照、接触材料或布局；Agent 5 读取完整 episode，按固定协议评测；Agent 6 核对实机标定和时序。 | 整个房间换场景后的闭环成功率、官方 RoboTwin 策略得分和真实 R1 成功率待测。 |

[五样本的场景几何与支撑对照](../outputs/regression/five-intake-20261202/REPORT.md) · [Agent 4 变体实验](../docs/plan/deepplan/agent4_sim_augmentation.md) · [Agent 5 的独立评测](../docs/plan/deepplan/agent5_robotwin_eval.md)

## 旧实验与更新约定

7 号原片、独立腕相机及逐帧记录保留在[桌面示例](tabletop/7/README.md)。早期桌面 Agent 选工具实验及受控搜索结论保留在[历史报告](../docs/archive/08_IK与Agent受控实验.md)。历史 456 冻结正例可直接看[同版原片与仿真](../docs/success/456/source_and_sim.mp4)。

<details><summary>旧批次 five.oCmEMws5 的读回数字</summary>

| 样本 | 确认离台 | 释放事件 | 机器人碰支撑帧数 | 关节限位通过 |
| --- | --- | ---: | ---: | --- |
| 456 | True | 0 | 15 | True |
| ep4 | True | 1 | 0 | False |
| hot3d | False | 0 | 81 | False |
| hoi4d | False | 0 | 3 | True |
| chairbottle | True | 1 | 0 | True |

这些是旧执行批次的统计，其他批次和新映射各自保留对应报告。原始数据和恢复约定见[仓库恢复说明](../docs/plan/RESTORE_README.md)。

</details>

后续每轮沿用此页。每个新 GIF 同行写明样本、运行批次或源录像、播放速度、属于投影／运动学／物理、同批实测结果以及仍看不清的地方。完整 MP4、逐帧记录与复现命令留在对应运行目录。代表素材放在 `outputs/showcase/`，本页直接引用同一份文件。
