# RAS mainv3 使用与验收

[测试仿真角色和固定调用](../../agent合集/测试仿真agent/README.md) · [实景对齐](plan/scene-validation.md) · [查看器](../view/README.md)

本版保存已运行的代码和已知失败。入口为仓库根目录的 `mainv3.py`。历史样例的成功项不能替代当前提交的独立复跑。

## 环境和输入

从干净目录部署时，先检查以下相对路径。隔离副本也需要保持相同布局。仅复制 Git 跟踪文件会缺少外部依赖。

```bash
test -f ../VGGT4D/vggt4d/models/vggt4d.py
test -d ../vggt-omega
test -f sam-3d-objects/notebook/inference.py
test -d models/SAM3D/checkpoints
```

src/vggt4d_predict.py 在启动时就导入 vggt4d。即使选 vggt_omega，也要先能导入 VGGT4D。运行环境以实际推理目录的 --help 检查为准。该检查不会验证模型权重、联网认证、渲染或 GPU 容量。

在已配置权重的 Linux 服务器，从 RAS 根目录执行。先阅读 [环境说明](ENVIRONMENT.md)。使用 ReplicateAnyScene 环境的 Python 3.11，确认 GPU、VGGT-Omega、SAM3 和 SAM3D 权重可读。在线语义阶段使用 SenseNova 6.8 Flash，从环境或现有凭证配置读取认证。仅处理获准发送到该服务的视频帧。不要把密钥写进命令记录或版本库。

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1
python mainv3.py --help
python view/render_case.py --help
: "${SOURCE_VIDEO:?请指定原片绝对路径}"
: "${CASE_RUN:?请指定本次独立输出目录}"
test -f "$SOURCE_VIDEO"
mkdir -p "$(dirname "$CASE_RUN")"
mkdir "$CASE_RUN"
python mainv3.py --input_video "$SOURCE_VIDEO" --output_path "$CASE_RUN" \
  --vggt_model vggt_omega --max_frames_stage1 10 --max_frames 160 \
  --stage5_method mobrt --enable_mobrt
```

只跑到初始摆放时，把最后一行替换成 `--skip_stage5`。使用已有场景描述可传 `--scene_json FILE`，记录来源和跳过的步骤，不能计作本轮 VLM 新识别。独立复跑可加 `--no_asset_reuse`，同时使用空目录。不要复用同名 image.mp4 的缓存。

## 模块调用与判断

| 模块 | 怎么用 | 可以验收什么 |
|---|---|---|
| 1 语义 | run_stage1 按视频抽帧，核对类别与关系。用 --max_frames_stage1 控制帧数 | 文件名常与画面不符。确认目标、同类数量、支撑体。手保留为遮挡信息。类别命中不等于实例召回 |
| 2 重建 | run_stage2 配合 --vggt_model vggt_omega，检查 point_cloud.ply、相机和分割。可加 --stage2_geocalib_crosscheck | 平面法向需定号。桌面可参考方向，地板高度需另验。GeoCalib 只做独立对照，失败不覆盖主变换。深度分位数与 SAM 分割概率分开记录 |
| 3 建模 | run_stage3 生成资产，留存当前入口的 final_scene_basic.glb（旧批次可见 final_scene_stage3.glb）、实例变换、首帧掩膜和源帧映射 | 建模可用清晰帧，动态物体放回首次可判定位置。比较原机位投影、点云距离、尺度与颜色。避免把手持帧当起点 |
| 4 旧优化 | 两个 Stage 4 开关仅为兼容保留 | 当前禁用，不能列为已运行 |
| 5 关系 | 默认 --stage5_method mobrt，查两次有效回复、relations_scene_graph.json 和 final_scene_stage5.glb | A03 布局与后续 SAPIEN 单独验收。旧 RAS 对照显式指定 scene_graph 或 per_object |
| 6 材质及验证 | --enable_stage6 用于可选材质标注，--enable_physics_validation 受入口条件限制 | 与 MobRT 回放分开记录。检查日志是否实际调用 |
| MobRT 与 SAPIEN | --enable_mobrt 需要视频、Stage 5 和带 scene_graph_objects 的有效关系图 | run_view_posthook 调用渲染入口。当前没有默认用 MobRT 替换 RAS 求解器。核对导入数量、刚体类型、碰撞体、接触对象、漂移和源视角 |

## 复用 view

```bash
python view/render_case.py --case-id "$CASE_ID" --run-dir "$CASE_RUN" \
  --source-video "$SOURCE_VIDEO" --mode cloud --pointcloud "$CASE_RUN/point_cloud.ply"
python view/render_case.py --case-id "$CASE_ID" --run-dir "$CASE_RUN" \
  --source-video "$SOURCE_VIDEO" --mode mesh --glb "$CASE_RUN/final_scene_stage5.glb"
```

CASE_ID 应包含数据集、视频编号和源文件摘要。仿真优先使用主管线后处理，单独使用 --mode simulation 时按 [渲染入口](../view/README.md) 核实同批关系图和 GLB。固定页面为 view/index.html。只有在服务器已有模板、案例注册和媒体时才运行 python view/refresh_view.py。刷新不会重新推理。测试时隔离注册文件，避免并行覆盖主页面。

[渲染配置](../view/renderer_registry.json) 引用了仓库外的服务器点云脚本、GLB 备用渲染器和 simulation_generation/run_mobrt_scene.sh。GitHub 快照未打包外部脚本、模型、原片、案例注册表和成品页面。缺少依赖时记录阻塞模块，不用旧动图补位。历史说明里的服务器路径仅用于定位当地证据。

## 一致性与失败基线

统一使用 p_world = R p_raw + t 和 E_world = E_raw inv(T)。相机内参随缩放裁剪同步调整。GLB 的 Y 向上转换只执行一次，所有物体、背景、相机和仿真使用同一尺度。未标定的距离只能报告重建单位。每个阶段记录输入摘要、实际后端、输出和耗时。

- HOI4D 002 旧批次的玩具首帧投影 IoU 从 0.790 降至 0.053。几何间隙为零，仿真接触仍为 0/120。该次关系求解为旧 RAS 与本地 9B，不能归为本版 API 或 MobRT 求解结果。
- 082 平面候选未通过。112 历史瓶子投影偏差大。151 人工参考只验证方向与局部原点。双椅旧物理基线和展示资产摘要不同。
- 点云、GLB 和仿真分项验收。背景覆盖和光照测试单列。缺少任何关键证据都不能标为全流程成功。

## 新批次

输出统一位于 agent合集/测试仿真agent/test/output/日期/批次/数据集_编号_摘要/。记录代码提交、源 SHA256、采样映射、命令、日志、失败阶段和媒体路径。失败保留原目录，重试使用新目录。报告追加到该 agent 的 report/REPORT.md。只将验证过的组件登记到 success。

[历史调用约定](PIPELINE_CONTRACT.md) 与 [历史复跑记录](PIPELINE_VERIFICATION.md) 用于追溯。旧版 mainv2 文档、设计草案与早期物理流程不能直接当作 V3 操作步骤。
