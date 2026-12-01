# file-015 的 SAPIEN 整机回投

## 视频与输入

| 输出 | 关节与物体来源 | 帧数与范围 |
| --- | --- | --- |
| `stage0/source_camera_replay.mp4` | 冻结 Stage 0 关节日志、底盘、相机和瓶姿 | F1980–4428，每 6 源帧取一帧，409 帧，81.8 s |
| `regrasp/source_camera_replay.mp4` | 同一物体系抓姿 D 的原轨迹热启动关节解，纹理瓶独立载入 | F4326 和 F4338，各停留 3 s |
| `regrasp/source_and_sapien_four_views.mp4`、`regrasp/sapien_right_wrist.mp4` | 同一组 D 关节解和瓶姿，加 RAS 彩色点云 | 同上 |
| `../stage0-replay/render_v2/stage0_replay.mp4`、`../stage0-replay/render_v2/stage0_wrist.mp4` | 冻结 Stage 0 的连续四视图及右腕 | 409 帧，81.8 s |
| `sapien_full_r1_lift.mp4` | 从 SAPIEN 实际推进物理时记录的整机关节和自由瓶位姿重渲染 | 独立 F4326 台架，0.4 倍速 |

SAPIEN 从项目原有 Galaxea R1 URDF 加载底盘、躯干、双臂和夹爪，共 34 条带外观的连杆。原相机回投保留真人手，叠加模拟器中的 R1 外观网格和 SAM3D 纹理瓶，两个右指爪按真实渲染的可见像素分别着色。相机取同源 RAS 内参与位姿。Stage 0 有 409 帧渲染到 R1，340 帧同时看到两个右指爪，44 帧能看到未被全身网格挡住的瓶子。RGB 合成保留原片背景，真实场景的像素级遮挡仍待校准。四视图右上角隔离显示整机和瓶子，其他视图保留点云环境。

两帧的瓶轮廓 IoU 分别为 0.643 和 0.509，中心偏差为 6.26 和 16.41 px，画幅 960×484，按暂时关掉机器人遮挡时的瓶轮廓计算。全段 62 个有掩膜的样本中，轮廓 IoU 中位数 0.356，中心偏差中位数 37.4 px。两个分段输出均保存 `source_reprojection.csv` 和 `source_reprojection.json`。独立右腕是虚拟相机，固定在 R1 右夹爪坐标系。

## 运动学和物理验收

Stage 0 原片回投和四视图读取关节角进行运动学重放，瓶位姿跟随观测轨迹或两帧 D 参考。连续四视图的工作台来源是 RAS 彩色点云，当前还缺少以视频证据验证的青色试管架槽底、内壁和承重位置。架角 F4341 留出回投与原片相差 81.2 px，证据在 `../file015-support-resume.VCJjTS/rack_F4341_holdout.json`。

直接用 AGILE 的 MANO 输出生成 R1 指垫目标时，F4326、F4338 分别比原参考偏 175、201 mm。这个变化发生在 IK 之前。同一物体系的相向指垫姿态用于两帧 D，双指台架 SAPIEN 动力学已验证独立瓶体在重力下能随指垫抬升 6.5 cm、移动 12 cm，260/260 子步保持双指接触，最大相对平移 0.263 mm，见 `../file015-support-resume.VCJjTS/mujoco-r1-pipeline/sapien_orientation_reference/result.json`。

Luna max 使用完整 R1 的 SAPIEN 碰撞模型，在同一来源帧的底盘、瓶姿和经凸包校准的开口下，对比了冷启动与沿原轨迹热启动的两组 IK。F4338 冷启动的一步物理预检出现瓶与 `torso_link4` 的 13.31 N·s 正冲量，双指只有一侧有正冲量；热启动的两侧冲量分别为 0.138 和 0.050 N·s，未记录到瓶与躯干接触。F4326 两组都出现双指正冲量。热启动两帧预检后的指垫位置残差为 14.41 和 13.89 mm。预检固定瓶位姿，仅验证接触配置，报告在 `../file015-sapien-full-r1-physics-20261116-luna-max/sapien_preflight_v2/preflight.json`。

F4326 整机台架测试使用 80 g 自由动态瓶，250 Hz 物理和 R1 关节驱动。指垫计划上抬 50 mm，实测首尾上抬 26.3 mm，瓶中心只升了 7.4 mm，瓶与指垫最大相对平移 19.0 mm。闭爪期间 11/150 子步有双指正冲量，抬升期间 177/180 子步有双指正冲量。抬升期间共 86 子步检测到台架正冲量，末步台架冲量为零，碰撞凸包最低点高出台架 6.4 mm。抬升测试未达标。轨迹和参数在 `../file015-sapien-full-r1-physics-20261116-luna-max/sapien_lift_v2_full_state/`，视频使用实际关节和瓶位姿，台架与原片试管架分别建模。

后续按源帧接触窗应用物体系抓姿与开口，窗外继续原重定向。优先在同一完整 R1 台架对照闭爪末期实际双指冲量、指垫目标与实际轨迹、瓶相对滑移，同时保持原躯干限位。接近、闭爪和带物撤离净空通过后，用按原片测定的支撑件在重力下验证承重、开爪和静置。连续 R1 原场景还需单独完成放置验收。

## 复现

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
E=examples/egoexplore/ep16
S=$E/stage0-replay
B=$E/paired-followup
D=$E/file015-r1-abc-diagnostic-20261116-luna-max
W=$E/file015-support-resume.VCJjTS
O=$E/file015-sapien-visual.po57pK
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
V=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4
export PYTHONPATH="$PWD/$S"
common=(--ras-map "$B/dense_map/ras_dense_merged.npz" --object-mesh "$S/bottle_metric.glb"
        --video "$V" --sam3 "$B/identity_sam3_full_windows" --track-id 0 --all-frames)
"$P" -m py_compile "$O/render_r1_visual_replay.py"
"$P" "$O/render_r1_visual_replay.py" "${common[@]}" \
  --trace "$S/stage0_trace.npz" --ik-csv "$S/render_v2/stage0_frame_errors.csv" --out "$O/stage0"
"$P" "$O/render_r1_visual_replay.py" "${common[@]}" \
  --trace "$D/D_geometry_contact_target.npz" --ik-csv "$W/mujoco-r1-pipeline/warm_geometry_joints.csv" \
  --scene-points "$S/scene_points_clean.npz" --hold 15 --out "$O/regrasp"
T=$E/file015-sapien-full-r1-physics-20261116-luna-max/sapien_lift_v2_full_state
"$P" "$O/render_sapien_lift_trace.py" "$T" "$S/bottle_metric.glb" "$O/sapien_full_r1_lift.mp4"
```
