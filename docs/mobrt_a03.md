# mainv3 默认使用 MobRT A03

直接运行 mainv3.py 时，Stage 3 导出 final_scene_basic.glb，Stage 5 用 SenseNova 6.8 Flash 对带实例标注的帧一次请求全部实例的直接支撑关系，再运行 MobRT A03。设置 MOBRT_ROOT 指向 MobRT 仓库，必要时用 SCENE_PYTHON 指定几何求解环境。默认结果为 final_scene_stage5.glb 和 relations_scene_graph.json。每次在输出目录的 a03-* 子目录保留证据。默认视频模式 Stage 1 延后支撑判断。缺失、未知、自环、环路或父子水平包围盒相隔超过 1 cm 时，仅在有新增可见帧时对相关 ID 补问一次。未决分支保留原位并标记 partial。无落地根或全部直接落地时原有求解限制仍生效。

- --skip_stage5 只运行到基础实体。
- --stage5_method scene_graph 或 per_object 选择旧 RAS。
- --enable_mobrt 在视频模式下额外运行原有 SAPIEN 验证。旧的 --enable_physics_validation 仅用于 RAS。
- A03 不再执行 RAS 的资产替换和出口剪影二次调整。

## 用缓存关系单独复现求解

在包含 torch、trimesh、omegaconf 和 MobRT 几何依赖的环境中执行以下命令。
```sh
python tools/mobrt_a03.py final_scene_basic.glb output/a03 support_map.json --mobrt /path/to/MobRT
```
使用同源 a03-*/support_map.json，包含全部实例 ID。允许多层支撑，求解顺序从地板向上。独立求解不请求 API。
输入按米制、Y 向上处理，转 Z 向上后贴合地板、求解物体支撑，再导出 Y 向上的 final_scene_mobrt_a03.glb。查看 metrics.json、relations.json 和 transforms_before_after.json 复核。求解完成仅代表布局已导出，仍需核对碰撞穿入、漂移、颜色和原片。SAPIEN 回放独立执行。
