# 固定三维验收入口

index.html为唯一主页面，三个选项为重力对齐点云、实体GLB、SAPIEN仿真。
运行 `python3 view/refresh_view.py` 只更新已有媒体链接，不运行模型或另写渲染算法。cases.json登记源run与实际媒体，manifest.json保留原验收。新样例追加cases.json而非新建HTML。
完整主管线调用、实际命令与验收边界见 ../docs/PIPELINE_CONTRACT.md。mainv3 已在收尾阶段接入 run_view_posthook：自动调用本目录 render_case.py 生成或复用 cloud 与 mesh；仅启用 --enable_mobrt 且同跑次 Stage5 graph 可用时请求 simulation。case ID 使用源视频 SHA256 前缀区分同 basename 视频。当前有 renderer CLI、复用与 case ID 定向回归；尚未执行新版完整 mainv3 全流程。已有绘制模块位于 tools/render_glb_preview.py 及仿真 agent 的成功调用，本入口只负责复用与登记，不另造渲染算法。
