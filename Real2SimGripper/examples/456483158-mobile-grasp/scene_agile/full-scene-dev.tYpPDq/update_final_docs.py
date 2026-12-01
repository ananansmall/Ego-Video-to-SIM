from pathlib import Path
import json, sys
repo, work, run = map(Path,sys.argv[1:])
verdict = json.loads((run/'refined_replay/verdict.json').read_text())
assert verdict['training_data_pass'] and verdict['ras_final_glb_sha256']
note = """
RAS 实跑使用原片标定地图和 SAM3/SAM3D。Stage 1 类别从原片标注，确认 table_0、chair_0 和 small black case_0，Stage 3 使用 RAS 的几何投票。原始 final_scene.glb 保留。原片的标定深度支撑面用于校正 GLB 家具位姿，桌面竖直修正 +17.20 mm、椅面 -206.16 mm。注册后的纹理和三角碰撞面共用一次刚体变换，腿部与房间细节受原片视野限制。

完整场景 `full-scene-final.Qx54gh` 先用同一场景的接触日志测量 F73–79 夹持变换，再用实际桌沿和持物外形规划净空。只改全身 IK 解，冻结手部与物体目标、底盘参考、开爪承重门槛保持原样。F242–F244 椅面承重，F245 开爪，F245–F299 持续独立支撑 1.800 s，末 15 帧漂移 0，落点平面误差 0.724 mm。机器人与桌椅碰撞为 0，躯干实测峰值 11.26° / 15.61° / 15.65°。原 R1 HDF5 导出记录四路相机与场景 GLB 哈希。独立的 SimFoundry Application 入口在 dgx56 因缺 `simfoundry` Conda 环境未启动。
"""
log = """
- 真正的 456 原片 RAS Stage 3 产出 `final_scene.glb`。用同源标定深度对齐桌椅支撑面，渲染和桌椅三角碰撞共用节点变换。第一轮真实场景暴露 F90 后失夹及 F120–127 擦桌；同场景标定持物变换后约束真实桌沿净空、手臂平滑回接原 IK，冻结目标逐字节一致。
- 新启动的 Luna 跑通 `full-scene-final.Qx54gh` 300 帧。零家具碰撞，三段躯干均在限位内，F245 承重后开爪，椅面独立支撑 1.800 s。原 R1 导出携带 RAS GLB 哈希；SimFoundry Application 缺少运行环境，未通过。
"""
for path, text in ((work/'README.md', note),(repo/'CHANGE_LOG.md',log)):
    if 'full-scene-final.Qx54gh' not in path.read_text():
        with path.open('a') as stream:
            stream.write(text)
