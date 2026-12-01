# file-015 夹爪回投与连续抓放复核

本轮沿用 6079 帧原片和已冻结的 EgoFound3R 输出。回投与物理仿真分别验证，全部结果用真实源帧 ID 串联。审计窗口使用原片可见的搬运和重抓区间，在命令行选择回放范围。程序中没有按该片写死抓姿或帧号。

## 先看夹爪回投

`reprojection_with_bottle/gripper_reprojection.mp4` 有 352 帧。两边使用相同原片。左边 A 使用现有 SVD 重定向，右边 B 保持相同开合轴、进爪方向和开口，将夹爪中心放到两估计指尖的中点。细线是 R1 URDF 网格轮廓，箭头为进爪轴，连接圆点的是指关节中心。蓝色和橙色分别来自原片左右手，白点是 EgoFound3R 指尖观测，绿色是 SAM3 瓶实例。白点本身也可能有误，叠图可检查视觉位置，不能推断承重。

现有 SVD 用同一个 +Y 轴给两指加 q。URDF 的两个滑动轴为 -Y 和 +Y，等行程开合时真实两指中点不平移。搬运段较明显，右手候选的 A/B 中心位移 P95 为 45.9 mm，960 像素宽画面中 P95 为 64.2 px。重抓段相应为 42.5 mm 和 63.1 px。这些值是两种几何构造的差，无法测出与真人指尖或真实接触面的绝对误差。

- `reprojection/gripper_reprojection.csv` 保存全片有效、未补值的候选诊断。
- `identity_sam3` 保存 native SAM3 从同一个文本提示追踪的所有 ID。两窗可见样本为 40/45 和 35/40，均为 ID0。瓶子曾离开视野，同一性依据包含跨窗掩膜、外观与工作台上的可见停放位置。
- `identity_sam3_depthlinked` 另包含 exact EgoFound3R 深度时间戳，F2103 和 F4326 的两个瓶掩膜来自原始同帧像素。
- `bottle_sam3d/bottle_candidate.glb` 保存本轮纹理重建。按掩膜和同帧深度自动选中的 F4284 上，独立轮廓回投 IoU 为 0.7935。变换以源相机为参考，场景配准还要单独验收。

## 配准与连续物理

- 原 RAS 地图的 all-anchor PnP 相对初版找回更多画面。搬运段 26/33，重抓段 18/23。更严格的 SAM3 背景定位用不同的 91 个抽查帧，覆盖 38/47 和 34/44。现有局部解仍有定位断点和留出误差。
- 同一只瓶的深度比例从搬运 F2103 的 3.339 到重抓 F4326 的 1.971 m/RAS unit。用前一段拟合的尺度验证后一段，瓶面 P95 162.2 mm。排除瓶附近、图像底部和低置信区域后，背景候选的比例中值仍分别约 2.600 / 1.571。
- R1 回放入口支持 `--speed 0.5`。密集物理步长维持 250 Hz，每个源帧可增加仿真子步，源帧索引和瞄准几何保留。独立夹具验证 100 个源帧使用 200 个子步，时序参数生效，重抓与承重放稳未通过夹具验证。
- 本轮只有拿到公制位姿和手物配准通过的 pair 后才做连续抓放。左原片右四视图按源帧呈现，独立腕部视角按仿真运行速率播放。仿真轨迹还需逐窗验证实际关节闭合、双指接触、支撑冲量、实际开爪与落座后的漂移。

## 密集图与独立深度结果

`dense_map/ras_dense_raw.npz` 的 49 帧包含 20 个原参考锚点和 29 个 exact EF3R 深度源帧。保留锚点版本 `ras_dense_merged.npz` 的 20 行与旧图逐元素相同。密集图用同一批抽查时刻评估，跨工位 33/33、重抓 22/23，定位改善。用外部相机记录仅做留出验证，允许重拟合公制尺度后相机中心 P95 为 61.6 mm，锁独立背景深度得到的尺度后为 269.8 mm。

AGILE 原生 MoGe v2 在 49 个同源 RGB 帧上成功导出了深度。用瓶掩膜外的高置信背景估计公制比例，两窗是 1.753 和 1.727 m/RAS unit。冻结其中一窗比例验证另一窗，瓶区域的留出深度 P95 为 69.6 mm，低于 EF3R 的 184.2 mm，仍不足以稳定定位细瓶的两侧指垫。附 `moge_dense_metric_validation.json` 和 `camera_localization`。

固定从 F4284 得到的 SAM3D 瓶外形与世界位置，选同段未用来锚定的 F4269、F4296、F4311 复投影。轮廓 IoU 为 0.390、0.782、0.527。F4269 和 F4311 有手部遮挡，不能把这些残差全归因于相机。图和数据见 `bottle_crossview`。

## 可复现的回投命令

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
D=/cto_studio/linzhengan
E=examples/egoexplore/ep16
V=$D/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4
U=$D/3d_ws/Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf
export PATH=/home/linzhengan/miniconda3/envs/sam3/bin:$PATH
/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python examples/egoexplore/video_to_r1/project_r1_gripper.py \
  --video "$V" --checkpoint "$E/full_video/ef3r/inference_output.pt" --urdf "$U" \
  --out "$E/paired-followup/reprojection_repeat" --interval 2004 2214 --interval 4284 4424 \
  --mask-track "$E/paired-followup/identity_sam3_full_windows" --track-id 0
```

两个 interval 只选择可视化片段。切换输入视频或对象后使用各自生成的源帧映射和跟踪 ID。

## 短窗 EgoFound3R 复算

两段分别取连续 110 个源帧，FFV1 解码哈希和原片逐帧一致。两个 native EgoFound3R 推理运行完成，精确深度交集为搬运 F2103、再抓 F4326 和 F4380。用同一版 SAM3 瓶掩膜做独立复核，锁搬运尺度后短窗的重抓深度 P95 约 **64.8 / 83.0 mm**，全片原输出对应约 **185.9 / 184.6 mm**。短窗仍没有建立可信的接触面，且相同尺度下搬运锚帧内部瓶面 P95 约 173 mm。证据见 `short_ef3r_independent_depth.json` 和 `camera_localization/ef3r_short_native`。

本轮未产生可验收的新 pair，也无真实的 file-015 R1 物理轨迹。A/B 源片回投和纹理网格是相机系诊断。逐帧的承重、开爪、再闭爪和放稳需要另行跑连续物理验证。
