# 开题报告素材 · 从第一视角视频到 R1 抓放

[可预览的 GIF 与物理验收范围](../../examples/README.md)


## 图 1 · 456 耳机盒移动抓放

![456 源视频与 R1 四视图关键帧](456/keyframes.png)

**建议图注**  
图 1　第一视角视频到 R1 移动抓放的历史物理仿真示例。每个面板左侧为同帧原片，右侧依次为正视、侧视、右腕和俯视。F80 实际离台，F135 在两工位间持物搬运，F242 椅面开始承重，F270 已开爪且盒子由椅面独立支撑。

**口头说明**  
整段 300 帧，原片 30 FPS，SAPIEN 物理子步 4 ms。持物段底盘实测行走约 1.05 m，物体系最大滑移 4.90 mm。F245 开爪后独立支撑 1.836 s，末态平面落点误差 0.91 mm。指垫跟随误差 P95 为 74.10 mm，报告时与物体落点分别呈现。[完整对比 MP4](456/source_and_sim.mp4) · [独立右腕](456/robot_fpv.mp4) · [冻结复跑与物理回读](../../examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/RUN_REPORT.md)

## 图 2 · 7 号桌面抓放对照

![7 号桌面原片与 R1 四视图关键帧](pickplace7/keyframes.png)

**建议图注**  
图 2　桌面短程抓放的历史物理仿真示例。F38 双指接触，F60 持物搬运，F96 蓝盘承重后开爪，F112 物体由蓝盘独立支撑。各面板沿用图 1 的同帧和四视图布局。

**口头说明**  
用该案例说明局部夹持、抬起、承重与释放的物理时序。原短窗中独立支撑 0.532 s，末 15 帧漂移 2.631 mm，以历史 0.5 s／3 mm 试验口径通过。 [完整对比 MP4](pickplace7/source_and_sim.mp4) · [独立右腕](pickplace7/robot_fpv.mp4) · [冻结逐帧审计](../../archive/test-runs/tabletop/pickplace7-audit.tv5izS/audit.json)

[456 成功依据与未验项](456/README.md) · [7 号短窗通过与长尾失败](pickplace7/README.md)

## 技术路线页可以这样讲

原始视频与资产 → 场景重建及手物观测 → 米制重力坐标与源时间轴对齐 → Stage 0 原重定向 → Stage 1 接触窗优化 → Stage 2 底盘与全身协同、物理执行与回读。

近场夹取和放置时先停稳底盘。真实夹稳、离台后带物移动，到下一工位停稳再下放，目标支撑承重后开爪。两条历史实例分别展示移动操作与桌面短程操作。最新五样本公共入口回归都有真实抓放与至少 1 秒独立放稳证据，剩余碰撞和姿态项单列在[当前验收报告](../../outputs/experiments/release-test-20261130-60ca2487/REPORT.md)。 [管线、代码与当前样本状态](../workflow/mobile/README.md)

两张 PNG 从冻结回放的 MP4 提取，并加帧号和阶段标注。每个案例的 MP4 入口指向对应原始视频；文件名 `robot_fpv.mp4` 在这两个历史案例里均为夹爪安装的右腕相机。


## 单视图视频

- [7 号 RoboTwin 完整桌面 · 独立侧视](../../outputs/showcase/tabletop/pickplace7/pickplace7_robotwin_full_table_side.mp4)。10 月桌面实验原始侧相机，238 帧，19.83 秒。粉鸭、蓝盘及原桌面道具同场。[历史物理指标](../../archive/legacy-root/demo_output/duck/best_v2_report.json)。
- [7 号 11 月短窗回归 · 固定外部镜头](../../outputs/showcase/tabletop/pickplace7/pickplace7_original_single_view.mp4)。480 × 360，3.77 秒。从冻结验收视频导出固定外部镜头，保留原场景和粉色小鸭离台、搬运、蓝盘承重后开爪。[独立右腕](../../examples/tabletop/7/robot_fpv.mp4)
- [Chairbottle 持瓶移动](../../outputs/experiments/release-test-20261130-60ca2487/common-grasp-screen.0YUEayEU/five.XNXjFpRu/chairbottle/delivery/chairbottle_robot_travel_single_view.mp4)。1280 × 960，16.27 秒。展示木椅重抓后，底盘转向并向白椅移动的原物理回放。
