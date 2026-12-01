# file-015 双指夹爪手物接触诊断

## 实测输入与几何

- 原 SVD 重定向用腕、拇指和食指构造指垫目标。开口基距 26.906 mm 等于两个指关节原点间距。R1 仿真 URDF 两个指关节沿 −Y、+Y 移动，两个指垫碰撞盒的内侧净间距比原点间距小 30.000 mm。旧 SVD 指端近似给两个指根都加 +Y 行程，等开口时会给目标指垫中心额外的侧向偏移。
- Luna 的 A/B/C/D 比较读取 F4326、F4338 的原 Stage 0 和保留原种子的 native AGILE。AGILE 手关节已烘焙自身变换，使用精确 Stage 0 源相机变换一次。直接用 AGILE MANO 做原 SVD 映射时，两帧指垫目标相对原重定向移动 174.8、201.0 mm，其中相机深度差为 +155.8、+184.6 mm。这一偏差存在于 IK 之前。
- B 版沿用原夹爪，在 F4326 的两侧估计为 −52.3 mm 侵入和 +35.5 mm 间隙。C 版两帧的两块指垫覆盖范围都没有采样瓶面。各指垫内面到瓶网格的最近距离为 67.4/94.9 mm 和 120.7/137.2 mm。`grasp_geometry_final.json` 记录同一 AGILE 瓶网格和实际 URDF 指垫尺寸的比较。
- D 版在瓶局部坐标里从现有目标附近搜索相向的接触位置。使用实际指垫矩形范围、关节行程和摩擦系数 0.5 的摩擦锥近似。保存同一份 `T_object_pad` 和开口，两个源帧世界目标由各自瓶位姿刚体传播。候选实际碰撞盒内侧开口 40.56 mm。`geometry_with_friction_cones.npz` 与后续几何复核用同一抓姿。

Luna 的位姿求解、场景和右腕输出在 `../../file015-r1-abc-diagnostic-20261116-luna-max/`。以相同的两帧预览初始化方式，C 的 FK 最大误差 5.959 mm、35.397°，D 为 0.449 mm、2.993°。独立使用原连续回放的同帧 R1 关节角作热启动时，C 和 D 两帧的位置误差均小于 0.001 mm，旋转在输出精度内为 0°。C 的几何脱离在其目标被 FK 精确复现时仍成立。D 在 F4326 的热启动解贴近一项关节限位。热启动记录见 `warm_start_ik.json`。

`r1_highlighted_ab/texture_ab.jpg` 的三列分别为原片、直接 AGILE MANO 重定向、固定物体系抓姿。两个分支使用同一瓶姿、同一相机和各自求解后的实际关节角。两指用不同颜色显示。两帧独立环境四视图和右腕也已解码检查，场景采用 RAS 彩色点云。

## 独立模拟

用 native AGILE 瓶网格的凸包、R1 URDF 的两个指垫碰撞盒、质量 0.08 kg 和诊断台架进行 SAPIEN 测试。指垫由运动学目标驱动。闭爪后抬升 6.5 cm、水平移动 12 cm，搬运检查窗 260/260 个物理子步持续双指传递冲量，最大相对平移 0.263 mm。渲染版和无渲染版的物理结果一致。此夹具只验双指几何和力学传递，试管架支撑、整身控制、放置、撤爪仍需真实场景。

文件 `bottle_fixture_render/fixture_transport.mp4` 已解码 60 帧。命令可用 `file015_pinch_physics_fixture.py --help` 查询。纯几何探针为 `file015_object_pinch_probe.py`。

复现几何和夹具命令

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
E=examples/egoexplore/ep16
W=$E/file015-support-resume.VCJjTS
G=$W/gripper-geometry-review
N=$W/native-agile-preserve-seed/optimization
A=$E/file015-r1-abc-diagnostic-20261116-luna-max
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
U=/cto_studio/linzhengan/3d_ws/Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf
O=$(mktemp -d "$G/reproduction.XXXXXX")
"$P" "$G/file015_object_pinch_probe.py" "$E/stage0-replay/stage0_trace.npz" "$N" "$U" \
  "$O/grasp.json" --pad-forward .0369 --friction .5 --reference "$A/abc_targets.json"
"$P" "$G/file015_pinch_physics_fixture.py" "$O/grasp.npz" "$N" "$U" "$O/fixture" --pad-forward .0369 --render
"$P" "$G/file015_compare_warm_ik.py" "$E/stage0-replay" "$A" "$O/warm_ik.json"
```
