# file-015 原片回投与连续接触验证

## Stage 0 原相机回投

`full/source_camera_replay.mp4` 覆盖冻结重放的 F1980–4428，共 409 帧，5 fps。左边是原片，右边用同源 RAS 相机回投实际 SAM3D 纹理瓶、R1 右夹爪及末端连杆。R1 关节角来自原四视图的同一份日志。四视图和独立右腕在 `../stage0-replay/render_v2/`。原相机姿态在 RAS 采样间插值，焦距与主点采用当前 RAS 平均内参。

67 个接触审阅帧中有 62 帧可和原片里的瓶掩膜比较。F4296 的瓶轮廓 IoU 为 0.82；有掩膜帧的中位 IoU 为 0.356，瓶中心残差中位数 37.4 像素，P95 为 52.2 像素，按 960×484 单视图计算。整段输出中有 67 帧可见投影瓶。连续视频保留物体出视野时的原重放姿态，接触验收使用同源帧上的独立观测。逐帧指标见 `full/source_reprojection.csv`。

## 逐窗规划和冻结轨迹

`both_hands_evidence.json` 保存同源 SAM3 瓶掩膜与左右手观测的图像关系。F2148、F2178、F2190 左手指尖仍与瓶掩膜重合。右手离开不能单独确认释放。深度诊断 `surface_probe.json` 中，F2202、F4296 的重放瓶底与附近最常见水平面相差约 12–16 cm，另有稀疏高层候选。现有深度还不能决定原片的承重面与碰撞高度。

Stage 1 对同一只瓶保留两组观测，F2016–2190 是延续搬运与换手候选，F4302–4416 是后续重抓候选。组内保留双手各自的连续观测和缺观测标记。释放仍待确认。没有已确认窗时，Stage 2 只输出审阅报告，实跑记录在 `../stage2-contact-review-verified/stage2_report.json`。对应输入为 `../stage1-planning/contact_windows_verified.json`。当前 file-015 未产出可运行的新 pair，尚未完成 AGILE 求解或连续物理验收。

Stage 2 通过 `compile_stage2_contact_windows.py` 按精确源帧、物体 ID 和冻结基线哈希编译已审核的物体系指垫轨迹。窗边过渡只作用在窗口内；窗外指垫和开口、全部底盘和瓶轨迹按数组逐项验证。未确认窗保留原重定向，有其他已确认窗时只生成用于检查的 `review_targets.npz`，同时列出待确认窗。

Stage 3 的旧轨迹回归见 `historical_trace_audit.json`。456 和 7 号通过；无支撑和静置漂移反例保持失败。这组历史轨迹的原始输入及报告保持冻结。

新的 SAPIEN 接触级测试先测承重冲量，再从关节开口和指垫脱离分别记录开爪和撤离。有支撑夹具记录两次撤离和再接触，最大平面漂移 1.01 mm；抬高夹具仍有 10 帧双指接触，支撑冲量为零，开爪授权为零。旧全身 R1 诊断夹具回放为负例，只有两帧双指接触，未完成释放。报告和实现保存在 `../stage3-verification/luna_multicontact/` 的独立验证目录。

## 复现

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
E=examples/egoexplore/ep16
S=$E/stage0-replay
D=$E/paired-followup
V=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4
"$P" "$S/render_stage0_in_source.py" --trace "$S/stage0_trace.npz" \
  --ik-csv "$S/render_v2/stage0_frame_errors.csv" --ras-map "$D/dense_map/ras_dense_merged.npz" \
  --object-mesh "$S/bottle_metric.glb" --video "$V" --sam3 "$D/identity_sam3_full_windows" \
  --track-id 0 --all-frames --out "$E/source-reprojection/full"
"$P" "$S/audit_both_hands_source.py" "$E/full_video/ef3r/inference_output.pt" \
  "$D/identity_sam3_full_windows" "$E/source-reprojection/both_hands_evidence.json" --track-id 0
"$P" "$S/probe_source_support.py" "$E" 2202 4269 4284 4296 4311
REVIEW=$(mktemp -d)
"$P" "$E/stage1-planning/plan_contact_windows.py" --trace "$S/stage0_trace.npz" \
  --mesh "$S/bottle_metric.glb" --frame-errors "$S/render_v2/stage0_frame_errors.csv" \
  --sam3-track "$D/identity_sam3_full_windows" --scene-points "$S/scene_points_clean.npz" \
  --ef3r "$E/full_video/ef3r/inference_output.pt" --provenance "$S/stage0_provenance.json" \
  --hand-projection "$E/source-reprojection/both_hands_evidence.json" \
  --support-probe "$E/source-reprojection/surface_probe.json" --out "$REVIEW/contact_windows.json"
"$P" examples/egoexplore/video_to_r1/stage2_contact_smoke.py
"$P" examples/egoexplore/video_to_r1/compile_stage2_contact_windows.py \
  "$S/stage0_trace.npz" "$REVIEW/contact_windows.json" "$REVIEW/stage2"
```
