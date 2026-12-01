from pathlib import Path
import sys

repo, work = map(Path, sys.argv[1:3])
readme = work/'README.md'
change = repo/'CHANGE_LOG.md'
header = '## 456 完整 RAS 场景接入和冻结目标的 IK 修复'
note = """
## 456 完整 RAS 场景接入和冻结目标的 IK 修复

在 ReplicateAnyScene 输出目录保留原始 `final_scene.glb`、`extrinsics/<i>.txt` 和 `source_manifest.json`。清单包含 `source_sha256`、`final_scene_sha256`、与外参编号一一对应的 `extrinsic_source_frames`、`support_nodes`（`table`、`chair` 对应 GLB 节点名列表）和 `dynamic_nodes`。动态抓取盒仍使用冻结 AGILE 对应的物体资产。完整场景的桌椅物理三角面与渲染使用同一套注册后的世界坐标。实际需要从物体表面验证落座，仿真接触验收失败时命令仍保留两段视频和逐帧证据。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
out=$(mktemp -d "$PWD/full-scene-run.XXXXXX")
bash run_full_scene.sh "$out" /absolute/path/to/ras-output
```

`run_full_scene.sh "$out" ik-diagnostic` 在上一轮的支撑体上独立验证同一 IK 修复，使用单独输出目录。脚本逐字节比较冻结的 `paired_targets.npz`，沿用底盘计划，只改局部全身 IK。旧场景诊断在 F249 开爪前，F246–F248 同时测到椅面承重和双指夹持，开爪后独立椅面支撑至 F299。10 帧机器人与家具碰撞降为 0，实测躯干峰值为 11.26° / 15.60° / 16.35°，落点平面误差 1.91 mm。两路视频 300 帧、30 fps，原 R1 数据导出写入 `episode_diagnostic.hdf5`，训练标记为假。验收表 `acceptance_frames.csv` 包括逐帧双指接触、椅面竖直冲量、指缝、躯干角度及底盘速度。
"""
log_header = '## [2026-11-11] 456 完整 RAS 接入与冻结重定向的 IK 修复'
log = """
## [2026-11-11] 456 完整 RAS 接入与冻结重定向的 IK 修复

- `prepare_full_scene.py` 按视频哈希和同帧相机外参把 RAS GLB 注册到冻结目标的世界系，桌椅碰撞从同一 GLB 节点生成。 `replay_paired_scene.py` 在物理和渲染阶段校验场景哈希。
- `repair_scene_ik.py` 用腕部相机壳和双指几何避碰，按实测跟踪超调留躯干倾角余量，沿用底盘和原目标文件。 `run_full_scene.sh` 串联两种入口，`review_full_scene.py` 检查实际解码帧和原 R1 HDF5 并写逐帧验收表。
- 合成夹具已验证相机坐标变换、冻结文件、SAPIEN GLB 和真实桌椅三角碰撞接口。旧支撑体独立跑通 F0–F299，零机器人家具碰撞，F246–F248 承重、F249 实测开爪并独立支撑 1.700 秒。保留两路视频和诊断 HDF5，不标记为完整场景训练数据。
"""
for path, heading, content in ((readme,header,note),(change,log_header,log)):
    if heading not in path.read_text():
        with path.open('a') as stream:
            stream.write(content)
