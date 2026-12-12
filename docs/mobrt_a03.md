# Stage 3 到 MobRT A03
这是独立的 Stage 5 布局入口。mainv3 的 --enable_mobrt 仍依赖旧的 --enable_stage5。走本路径时省略这两个参数，使用同一场景的 final_scene_basic.glb。

在包含 torch、trimesh、omegaconf 和 MobRT 几何依赖的环境中执行以下命令。
```sh
python tools/mobrt_a03.py final_scene_basic.glb output/a03 vote0.json vote1.json --mobrt /path/to/MobRT
```
两份 JSON 取自同场景的独立关系判断，例如 {"table_0":"floor","toy_0":"table_0"}。必须覆盖 GLB 的全部实体且一致。目前只支持地板和一层物体支撑。此脚本不请求 API，使用独立进程加载 MobRT 几何模块，跳过语言、姿态归一化和 URDF 依赖。
输入按米制、Y 向上处理，转 Z 向上后贴合地板、求解物体支撑，再导出 Y 向上的 final_scene_mobrt_a03.glb。查看 metrics.json、relations.json 和 transforms_before_after.json 复核。求解完成仅代表布局已导出，仍需核对碰撞穿入、漂移、颜色和原片。SAPIEN 回放独立执行。
