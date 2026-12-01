# file-015 配准复查

## 2026-11-16

上一轮在 28 个精确同源帧中得到三个局部网格配准候选。F2202、F4284、F4296 的点云残差为 11.0、11.3、8.9 mm；同一个拟合网格在三个视图的底端分别为 0.995、1.006、0.979 m。已有 7 条逐手夹持夹具记录。同一物体的源视频事件仍按两组观测审阅，夹具接触不用于标注源视频的抓取或释放。

`final-audit/footprint_support.json` 用 28 帧精确 RAS 点图与掩膜复核瓶底邻域。上述三帧的 RAS 主水平面分别比单帧网格底端低 148、153、121 mm。同帧 MoGe 对照在按瓶掩膜平移补偿后分别为 109、147、98 mm。少数高度接近拟合瓶底的深度点分布在近足迹区之外。绿色为桌面候选，青色外轮廓为可见青色架候选。

在原片中，白色带盖细管的下端邻近透明青色试管架的可见前缘。通用 SAM3 文本查询跟踪到右侧深色架；指向蓝架的文本查询没有取得掩膜。上述青色边界用颜色定位，深度来自相同源帧，可见几何不能给出架内槽底和内壁尺寸。

用三帧的掩膜下缘射线三角化，可见下端高 0.930 m，在 720×368 上回投偏差为 0.30–0.79 px。该点表示近似轮廓下端。共享网格通过三个轮廓拟合得到尺度 1.117×、底端 0.949 m。以同一光栅化方法比较，冻结 Stage 0 的 IoU 为 0.654、0.458、0.813，共享拟合为 0.785、0.764、0.809。逐次从轮廓目标中留出一张后的 IoU 为 0.673–0.766；共同轴和初值来自全部三帧，属于诊断对照。瓶姿候选改善了外观配准，承重几何仍待确定。

## 复现

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
E=examples/egoexplore/ep16
S=$E/file015-support-resume.VCJjTS
"$P" "$S/file015_support_footprint.py" "$E" \
  "$E/file015-contact-r1.4VoGeD/registration/registration_metrics.json" "$(mktemp -d)/audit"
```

渲染对照只更新三帧的瓶姿与网格尺度，由 `file015_render_support_ab.py` 准备输入，沿用 `stage0-replay/render_stage0_in_source.py` 和冻结 R1 关节日志。真实纹理网格渲染的 IoU 为 0.650→0.785、0.442→0.789、0.819→0.843。瓶轮廓中心误差为 19.1→5.0、33.2→2.7、9.1→2.3 px，按 960×484 画幅计算。两版均解码出三帧，`file015_texture_ab_sheet.py` 合成原片、冻结回投和共享拟合回投。支持复查与 A/B 都在隔离目录。

重抓的诊断输入 F4311、F4326、F4338 均具备 EgoFound3R 原始右手与有效相机内参，`file015_observed_hand_boxes.py` 输出原图坐标下的右手框。WiLoR 检测模式三帧都未检出手，使用原图与这些右手框重跑后得到三帧原生 MANO 预测。相同源帧的 L4 触觉审计中左手有 4、2、3 个活跃传感单元，右手均为 0。以上区分了可见右手围住瓶盖与触觉确认，未确认右手独立承载。触觉及出框的源帧可从 `tactile_regrasp_audit.json` 和 `wilor_ef3r_right_boxes.json` 复核。

## 原生 AGILE 两帧诊断

独立运行 `../file015-agile-regrasp-diagnostic-20261116-a/` 的原生结果覆盖 F4326、F4338。窗口内启用接触与相对位姿损失，物体尺度固定，无支撑初始化，关闭了 DINO 特征损失。两个物体求解都耗尽 32 次迭代，接触梯度有量级 1e9 的异常峰值，输出数组保持有限。独立原片掩膜复核在 F4326 得到 IoU 0.377→0.209，F4338 为 0.352→0.550。本次输出保留为诊断，暂无可供 R1 验收的接触 pair。

F4326 的初始化把原瓶种子向相机移了 116.7 mm。相同像素的 RAS 和 MoGe 在瓶可见区域的深度中位差，F4326 为 -198 mm，F4338 为 -181 mm，而两帧全图静态背景中位差分别为 -117 mm 与 +19 mm。使用静态背景的单个中位差无法表征物体处的深度差。数值见 `native_seed_depth_comparison.json`，图像指标见 `native-agile-audit/native_geometry_audit.json`。

## 保留原种子复跑与试管架同帧证据

Luna max 核对了 PID 615939 的完整两帧导出。移除共同深度平移后，F4326 的网格轮廓 IoU 从首次 AGILE 的 0.209 升至 0.646，F4338 从 0.550 变为 0.509。原始运动学种子分别是 0.377 和 0.352。复跑帧 ID 为 F4326、F4338，两个物体阶段仍跑满 32 步。F4326 接触损失 1.3476→1.4125，F4338 为 1.5521→1.6963，且均出现高梯度。未写入新 pair。结果见 `native-agile-preserve-seed/output-audit-v1/`；由 `file015_native_agile_render_input.py` 准备实际网格回投，视频和两帧对照在 `native-agile-textured-ab/`。F4326 纹理渲染的中心误差 58.7→6.3 px，夹爪显示原重定向关节角。

试管架审核从 RAS、MoGe 的精确同源帧和原片截图取证。自动图像匹配只有一个通过几何筛选的点，且没有落在管底邻域。随后在原片标出外缘候选，F4284、F4296 的青色前角三角化坐标为 [-0.3001, 2.9749, 0.9054] m，重投影残差为 1.25 和 1.46 px。该点与估计的管子可见下端水平相差 3.19 mm，竖直低 24.83 mm。该像素 RAS 深度中位数与三角化相差 0.55 和 4.46 mm，MoGe 相差 23.25 和 21.66 mm。其余候选角无法在原片视角间一致，未拟合出承重面。

提起后的留出帧 F4341 能看到试管架，但按 RAS 相机回投的候选前角与人工标出的可见前缘相差约 81 px。原片连续裁剪用于核对遮挡与手的撤离和闭合。现有证据把候选区域定位在青色架前缘，尚无法确定槽底、内壁或实际承重高度。没有使用预设高度生成碰撞体。由于接触优化和承重配准均未过验收，R1 连续物理抓放保持未运行，本轮无新的物理四视图或右腕。

复核脚本为 `file015_rack_multiview.py`、`file015_rack_temporal_views.py` 和 `file015_rack_clear_view.py`。前角的人工图像标注见 `file015_rack_corner_observations.json`，同帧及留出证据见 `rack-sameframe-depth-review/rack_multiview.json` 和 `rack-clear-rgbd-reviewed/depth.json`。
