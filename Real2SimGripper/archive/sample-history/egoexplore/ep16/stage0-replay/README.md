# 视频到移动抓放的四个阶段

这里的 Stage 0–3 是 R1 移动操作流程。RAS mainv3 的建图阶段沿用各自原来的命名。

| 阶段 | 输入 | 输出与验收 |
| --- | --- | --- |
| **Stage 0 · 重放** | 原片源帧、RAS 对齐的彩色点云、EgoFound3R 原始重定向、SAM3 实例掩膜和 SAM3D 纹理网格 | 保留相机、底盘、手与物体各自的观测轨迹。按源帧重放 R1、真实物体资产和环境，给出左原片右四视图和独立右腕。先看底盘是否跟随跨工位移动、机械臂是否跟上原片。 |
| **Stage 1 · 手物交互规划** | Stage 0 的场景、对象轨迹与手部观测 | 对齐视频的物体 ID 和接触窗。用物体系抓姿、真实指垫、开口、接近方向、支撑面及避碰约束，规划闭爪、携带、承重开爪和重抓。输出带源帧的规划窗。 |
| **Stage 2 · 接触窗优化与拼接** | 原重定向轨迹、Stage 1 接触窗和已配准的物体轨迹 | 只在抓放的关键帧做 AGILE 或现有夹爪接触优化，按源帧和物体 ID 写进同一份 pair。窗边用短过渡连接，窗外跟随 Stage 0 的原重定向。 |
| **Stage 3 · 连续物理回放** | 冻结的 pair、场景碰撞、物体网格和 R1 | 全身 IK 及闭环控制，可降低播放速度。用真实物理接触逐帧核对双指闭合、相对滑移、重新闭爪、支撑冲量和实际开爪，检查撤手后的落座与静置。 |

## file-015 的 Stage 0 重放包

- 覆盖原片 F1980–4428，步长 6 源帧，共 409 个重放帧。保留中间的原片过程，时间逐帧映射。
- `stage0_trace.npz` 存放 RAS 相机、绝对底盘 SE(2)、原始手重定向的指垫位姿和开口、同一白盖瓶的独立轨迹。右手有效的原始采样为 367/409，缺失样本做插值并保留标记。
- `scene_points.npz` 由正式 RAS 彩色点云降采样获得，共 166239 点，地板跟随 RAS 重力变换。`bottle_metric.glb` 来自该片的白盖瓶 SAM3D 纹理资产。
- 瓶中心来自 28 个精确的同源 RAS 深度和 SAM3 掩膜。脱离原片视野期间沿用最近的观测位置，姿态沿用静置参考帧，瓶子不与指垫绑定。
- F2004–2196 的横向平面净位移为源相机 3.45 m、底盘参考 3.46 m、瓶中心 3.37 m。此处距离来自 RAS 公制候选尺度，供重放检查。
- 基线的手物偏差仍可见。搬运段原指垫目标到瓶中心的距离中位数约 72 mm，重抓段约 62 mm。它不衡量物理接触或指垫间隙。

## 生成重放包

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
E=examples/egoexplore/ep16
D=$E/paired-followup
OUT=$E/stage0-replay
V=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4
SCALE=$("$P" -c 'import json,sys; a,b=[json.load(open(p)) for p in sys.argv[1:]]; print(a["meters_per_ras_unit"]/b["similarity_new_to_original_map"]["scale"])' "$D/moge_dense_metric_validation.json" "$D/dense_map/dense_map_diagnostics.json")
"$P" "$OUT/build_stage0_trace.py" "$V" --ef3r "$E/full_video/ef3r/inference_output.pt" \
  --ras "$D/dense_map/ras_dense_merged.npz" --alignment "$E/full_video/ras/coordinate_alignment.json" \
  --cloud "$E/full_video/ras/point_cloud.ply" --sam3 "$D/identity_sam3_full_windows" \
  --sam3d "$D/bottle_sam3d" --out "$OUT" --first 1980 --last 4430 --stride 6 --meters-per-unit "$SCALE"
```

该区间只指定要检查的源片范围。轨迹与对象姿态都读取模型输出。Stage 0 的物体模型及场景运动按观测重放，抓稳、承重和释放结果由 Stage 3 提供。

上面得到的原始点云保留为 `scene_points.npz`。渲染用下面的检查筛出任务活动范围内由至少两张源图支持的静态点，得到 `scene_points_clean.npz`。世界视角与俯视显示它，侧面近景临时隐藏点云，让实际瓶网格和机器人不会被点遮住。右腕相机安装在 R1 的右夹爪连杆上。

```bash
"$P" "$OUT/crop_stage0_scene.py" "$E/full_video/ras/ras_map/ras_raw.npz" \
  "$E/full_video/ras/coordinate_alignment.json" "$OUT/stage0_trace.npz" \
  "$OUT/scene_points_clean.npz" --meters-per-unit "$SCALE"
"$P" "$OUT/stage0_render.py" --trace "$OUT/stage0_trace.npz" \
  --scene-points "$OUT/scene_points_clean.npz" --object-mesh "$OUT/bottle_metric.glb" \
  --video "$V" --out "$OUT/render_v2"
```

`stage0_frame_errors.csv` 提供源帧索引、重定向指垫目标的 FK 残差、关节角和观测标记。回放采用右手一路；以六个手臂加四个躯干自由度求解，保留原有底盘路径。当续解质量下降时会比较同一目标下的中立种子解。这些残差可用于看 R1 是否跟随原重定向，接触面和实际抓取结果在后续阶段逐窗检查。

## 本轮渲染验收

- `render_v2/stage0_replay.mp4` 和 `render_v2/stage0_wrist.mp4` 均解码得到 409 帧、5 fps，逐行源帧和轨迹一致。前者是左原片右四视图，后者是独立右腕。`stage0_highlights.mp4` 从同一成品剪出搬运与再抓，72 帧。
- Stage 0 指垫对原重定向目标的 FK 误差，整段 P95 为 4.66 mm 和 19.34°。在有原始右手观测的搬运和重抓行，位置 P95 分别为 2.96 mm 和 0.45 mm。F3510 附近仍有一次明显的关节跳解，尚未做连续控制和力学验收。
- 环境由 9558 个多视角支持的 RAS 静态彩色体素显示，瓶是本片的 SAM3D 纹理 GLB。阶段阈值以接触与物理回放为准，避免从画面直接判定抓牢或放稳。

## 原相机回投和后续接触检查

整段回投、逐帧误差和连续接触的复现记录见 [file-015 验证结果](../source-reprojection/RESULTS.md)。

## SAPIEN 整机外观回投

[整机回投复现与验收记录](../file015-sapien-visual.po57pK/RESULTS.md) 包含冻结 Stage 0 的原相机回投，以及 F4326、F4338 的全身 R1 画面、单独的整机与瓶画面和右腕。源相机输出标出两根右指爪，三维场景保留 RAS 点云；运动学重放范围和物理复核分别见记录。
