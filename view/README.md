## 当前唯一验收页面
使用 scenes.html，index.html 仅兼容跳转。维护 viewer_pages.py 的 publish、unify 和 PICKER，沿用 refresh_view.py。视频来源直接选自采或数据集，然后选中文视频名与编号。不增加类别、动作、批次或机位菜单。RoboMoCap 仅展示第一人称。固定五项下划线标签为原片与初始位置、接触与抓放、重力点云、实体 GLB、SAPIEN 仿真。切换视频保留标签。候选与已渲染分开标注。同步页面时按引用复制 media 实体文件，逐项检查。以下旧入口说明仅供追溯。

# RAS 固定查看器

[测试仿真工作台](../../agent合集/测试仿真agent/README.md) 给出完整命令。服务器唯一发布位置是 ReplicateAnyScene/view/index.html。查看器依赖服务器已有模板、登记表和外部运行证据，仅克隆 Git 不包含这些媒体。更新前保存旧版 cases.json、current/panel.html、index.html 和 manifest.json。

| 修改目的 | 编辑位置或命令 |
|---|---|
| 页面顶部最近案例 | current/panel.html 和 current/ 视频。按钮、show 分支、tips 下标和默认页保持对应。更新后执行 refresh_view.py |
| 案例库补渲染 | render_case.py，必须传 --case-id、--run-dir、--source-video。同一案例的不同阶段使用同一运行目录 |
| 重力点云 | --mode cloud --pointcloud FILE。只接受已核世界变换的产物 |
| 基础布局 | --mode mesh --mesh-stage stage3 --glb FILE。final_scene_basic.glb、final_scene_initial.glb 自动归到 Stage 3；两种只能选一个作为该栏代表 |
| 最终实体 | --mode mesh --mesh-stage stage5 --glb FILE。final_scene_stage5.glb 默认进入 Stage 5。默认 A03 已完成位置调整时不再重复生成一组假对照 |
| 独立 MobRT 布局 | --mode mesh --mesh-stage mobrt_layout --glb FILE。final_scene_mobrt_a03.glb 自动进入独立对照栏 |
| 物理回放 | --mode simulation --glb FILE --simulation-dir DIR。主管线用 RUN/view/.cache/simulation_input/relations_scene_graph.json，按原片和 GLB 哈希核验。独立的接触诊断只有局部结论 |
| 登记表与模板 | cases.json 记录案例与数据路径，已有案例的 stage5_compare 等手工比较字段会优先显示，须核对来源。templates/index.html 是基础模板，动态布局在 refresh_view.py |
| 刷新 | 在 RAS 根目录执行 python3 view/refresh_view.py。仅重新发布已有数据，不启动推理，不生成 ZIP |
| 打包 | python3 view/refresh_view.py --bundle "$RUN/artifacts/view.zip"。仅允许本 agent test/output 下的新 ZIP，重复文件名会拒绝 |

render_case.py 会触发刷新。RUN/view/render_case.json 是最近调用的状态，阶段详情还要查 RUN/view/mesh_*.json、cases.json 的 mesh_inputs 和 manifest.json 的 resolved_media_sources。--reuse-existing 未命中时报告写入 reuse_miss，跳过发布，返回码 0 也须核查状态。不能将来源未知的 GLB 用文件名猜阶段，必须显式声明。

共享登记写入要串行。先核验媒体与来源，再核对中文标题、案例选择、各栏对应、原片同步、播放速度、轴标与颜色。离线包先检查 CRC 并在独立目录预览；本地已有的目录需保留旧版本，再同步所有相关文件，最后替换 index.html。