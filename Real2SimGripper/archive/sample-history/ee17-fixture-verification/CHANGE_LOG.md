# EE17 抓放验证

## 2026-11-11

- 在 dgx56 的独立目录 `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/ee17-fixture-verification` 新增 `scripts/ee17_fixture_replay.py`。复用 R1、SAPIEN 建场和 250 Hz 物理步进。用 EgoExplorer 地面基准和 RAS 点云统一放置桌面与环架，从三帧原片回算铁圈。漏斗从铁圈上以动态刚体起步，测试水平开合轴下的双指抓取、移载和回放。
- IK 对照沿用共享 WBC，使用 mocap 右腕位置和固定可达朝向。隔离抓放采用定底盘、定躯干的右臂任务空间求解。SAPIEN FK 的差分步长显式设为 `1e-4 rad`。
- 最终验证使用 `full600_visible`，追踪双指、铁圈、地面、桌面和其他物体接触。调整机载相机高度和显示用点云裁剪，碰撞体沿用同一套实测配置。
- `before-v14.gif` 是同一窗口此前的失败回放。新回放沿用源帧时钟和动作阶段，使用环架上的代理漏斗、固定底盘和简化搬运路径。真实双臂倒液、贴图漏斗和整间实验室碰撞尚未覆盖。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/ee17-fixture-verification
CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -u \
  scripts/ee17_fixture_replay.py "$PWD/replay_600" --full --render
```
