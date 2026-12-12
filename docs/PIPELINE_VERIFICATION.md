# RAS 主管线复跑与验收

服务器工作目录为 `/mnt/data_8THDD/lza/workspace/robot_world_ws/src/ReplicateAnyScene`。固定页面是 `view/index.html`。案例登记在 `view/cases.json`，实际媒体与验收记录在 `view/manifest.json`。已有文件可通过 `python3 view/refresh_view.py` 更新到同一页面，无需重新建模或渲染。

## 管线入口

在已配置 RAS 与 MobRT 依赖的服务器环境中，设置 `SOURCE_VIDEO` 和本轮 `CASE_RUN`，确认已有 SenseNova 认证。正常的视频入口为：

```bash
/mnt/data/lza/conda_envs/ReplicateAnyScene/bin/python3.11 mainv3.py \
  --input_video "$SOURCE_VIDEO" --output_path "$CASE_RUN" \
  --vggt_model vggt_omega --enable_stage5 --enable_mobrt
```

调用链依次为 6.8 语义识别、VGGT-Ω 与 SAM3、SAM3D 资产和初始摆放、Stage5 支撑与碰撞调整、固定 `view` 后处理，以及 MobRT/SAPIEN 回放。需要从同次运行取得可用的 Stage5 实例关系图，才能进入仿真。最终验收同时检查真实地板、实例覆盖、接触和源视角。

## 本轮实测

- 八例各有点云、实体 GLB 渲染、SAPIEN 回放三个视图。31 个发布 GIF／MP4 全量解码通过。场景质量仍有失败项。
- `view/render_case.py --reuse-existing` 已实际验证 EgoDex 11 点云、三椅网格和仿真回放复用。测试使用已有 MobRT Python 环境，保留共享页面登记及原仿真判定。三椅源 GLB 哈希保持一致，显示坐标只转换一次。
- 6.8 共享客户端使用已授权三椅帧返回 HTTP 200，本次约 2.6 秒。19 个管线模块通过生成式 VLM 加载隔离检查。旧八例沿用各自的真实语义来源。
- 同名视频的案例标识加入源内容哈希后缀。回归验证不同内容的 `image.mp4` 分开登记，同一视频跨视图保持相同 ID。
- 新 HOI4D C4/058 已准备候选记录。当前回归覆盖组件和已有媒体复用，新片从原视频开始的一次完整主线运行尚未验收。
