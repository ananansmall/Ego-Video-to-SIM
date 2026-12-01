# file-015 地板与重力诊断

## 旧预览的输入

- `full_video/ras/coordinate_alignment.json` 来自原 RAS 的 floor+wall 对齐。该输出把自身选定的地板法向转到 +Z，选定地板的中心在 z=0。按 Stage 0 所用尺度换算，原拟合平均残差约 16.1 mm。这里检验的是该变换确实被执行，局部地面残差要另测。
- `stage0-replay/scene_points.npz` 是原片彩色 RAS PLY 的缩放和降采样，166,239 点，其中 11,916 点位于 z=0±25 mm。`crop_stage0_scene.py` 的旧预览条件只保留 z>25 mm，清理后环境只剩 9,558 点，地板带剩 0 点。
- `stage0-replay` 的渲染器还调用了有 `wall` 默认墙的 R1 场景构造器。运行时 SAPIEN 的地面碰撞已经在 z=0，默认墙及未覆盖区域的背景颜色与源片视频无关。
- 原 RAS file-015 日志记录 Stage 3 SAM3D worker 的 `CONDA_PREFIX` 错误。该次没有完整 `final_scene.glb`。白盖瓶网格来自同源掩膜的单独 SAM3D 重建。

## 实验与复跑

F4284 的 5,203 个可回投点与原相机一起旋转 15° 和抬高 0.35 m 后，最大回投变化为 7.11e-13 px。相同源帧的像素一致性约束相机与几何的相对关系，独立的重力方向和地面锚点决定它们在 R1 物理世界里的朝向及高度。

F4326 的渲染对照使用同一份冻结 R1、瓶子和相机。右图恢复局部 3,666 个源片近地面样本的颜色，在 z=0 的物理平面上方约 1 mm 绘出 1,771 个观测色块，并移除默认远墙。SAPIEN 落球检查确认原 z=0 平面承重。图中的空白来自未恢复的背景范围，台架、桌椅碰撞及青色架承重不在这项测试的范围内。

```bash
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
out="$repo/examples/egoexplore/ep16/gravity-source-floor-audit"
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" "$out/render_floor_ab.py" "$repo" "$out"
```

结果见 `gravity_audit.json`、`floor_ab.json` 和 `file015_floor_ab.jpg`。
