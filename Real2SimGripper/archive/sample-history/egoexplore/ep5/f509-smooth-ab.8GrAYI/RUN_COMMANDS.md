# F509 局部平滑 A/B — 交付报告

目录:`/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/f509-smooth-ab.8GrAYI`
日期:2026-11-14。共用:冻结 pair(`refined`,96b796e4…)、瓶系抓姿、碰撞场景(门/腔已载)、
夹爪开合指令、控制器参数、物理时钟。差异仅在 B 的 F499-520 计划。

## 冻结基线(baseline.sha256)

- 原片 `36a8f86c…`;pair `96b796e4…`;BASE IK `ee940581…`;历史 trace `b4bbcb59…`;
  门/腔 OBJ(`0b408e11…`/`c6743337…`)
- 历史轨迹核对:**F509 = 110.87 mm / 28.03°**(与本轮实测一致),搬运滑移 1.51 mm,
  最终落点 XY 1.53 mm — 全部复现 ✓

## A(关)— 直接执行冻结 IK 计划

- 物理+渲染+合成完成;**审计与逐项门槛全部通过**:
  - 双指承载 F421 起;搬运中双指 134 帧;滑移 1.51 mm
  - 台面承重 F594-599(6 帧 ≥ 阈值);实测开爪 F600
  - 开爪后峰值位移 18.3 mm;独立支撑 ≥0.5 s;末 15 帧漂移 0.0 mm;落点 XY 1.6 mm
  - 门/腔碰撞体已载入物理场景(scene_load_check door/cavity=True)
  - **F499-520 窗:p95 109.1 mm、峰值 110.9 mm @F509、rot p95 27.3°** = 已知驱动滞后

## B(开)— smooth_wbc_track 仅 F499-520

生成:复刻 replayer 的 --plan-only 设置(同场景/同目标/同底盘参考),以冻结计划为
x_init,`lrt.smooth_wbc_track` 于 F499-520(底盘盒 ±0.001 m 硬钉,平滑只作用于臂空间),
3 帧余弦渐变混回原计划;接缝 F498/F521 与窗外计划逐帧等于原计划(outside delta 0.0)。

计划本身:pad 对目标误差 p95 3.0 mm(平滑代价),接缝 7.5 mm(与原抖动同水平)。

**物理执行:灾难性退化。**

| 指标 | A 关 | B 开 |
|---|---|---|
| F499-520 位置 p95 / 峰值 | 109.1 / 110.9 mm @F509 | **1006.5 / 1008.3 mm @F512** |
| F499-520 rot p95 | 27.3° | **60.2°** |
| F509 对冻结参考 | 110.9 mm / 28.0° | **983.6 mm / 57.9°** |
| 搬运滑移 | 1.51 mm | **889.6 mm** |
| 台面承重 | F594-599 | F560-565(提前且异常) |
| 实测开爪 | F600 | **从未发生** |
| 最终落点 XY | 1.6 mm | **92.0 mm** |
| **首失败帧** | — | **F498(接缝帧,pad 误差 >100 mm)** |

**根因**:smooth_wbc_track 的臂空间优化在窗口内迁移到另一支 IK 解族;F498→F500 的
臂关节目标跨接缝跳变,PhysX 位置伺服臂瞬移,瓶被甩脱(滑移 889 mm),后续全部失效。
这不是跟踪滞后能通过计划平滑修复的问题——A 路的 F509 110.9 mm 是驱动动力学滞后。

## 结论

- **A(关)= 通过**,作为有效交付(F303-720 全门槛 ✓)。
- **B(开)= 有退化,判失败**:首失败帧 F498;F509 未改善(983.6 mm),夹持/放置
  全部退化。**CEM 不启动**——失败模式是接缝处 IK 解族跳变,不是窗内接触或净空问题;
  窗口级 6D 抓姿修正在此无益。
- F509 110.87 mm/28.03° 的准确定性:驱动动力学滞后(实际指垫 vs 目标),非计划抖动;
  如需改善应从指爪驱动刚度/力控或触觉闭环入手,而非计划平滑。

## 交付物(本目录)

- `baseline.sha256`;`post_off/{physics/, physics.log, render.log, compose.log, artifacts.sha256}`;
  `post_on/{ik/ik_plan.npz, physics/, physics.log, …, artifacts.sha256}`
- `post_off/physics/{source_and_sim.mp4, robot_fpv.mp4, four_views.mp4}`(418 帧@30fps,
  左原片右四视图 + 独立右腕,来自 A 路实际 trace)
- `post_on/physics/{…}`(同结构,来自 B 路实际 trace,含失效过程)
- `ab_summary.json`(逐项指标)、`physics_frames.csv` ×2、`retarget_frames.csv` ×2
- 实际命令:本文件与 `f509_run_ab.sh`(off 用 BASE 计划,on 用 post_on/ik 新计划;
  其余命令与任务书模板一致,runner = oven replayer 含撤手钳制与门/腔碰撞)

## 视频核对

| 路 | 文件 | 帧数 | FPS | 来源 |
|---|---|---|---|---|
| A | `post_off/physics/source_and_sim.mp4` | 418 | 30.0 | post_off trace |
| A | `post_off/physics/robot_fpv.mp4` | 418 | 30.0 | 同上 |
| B | `post_on/physics/source_and_sim.mp4` | 418 | 30.0 | post_on trace |
| B | `post_on/physics/robot_fpv.mp4` | 418 | 30.0 | 同上 |

哈希见各 `artifacts.sha256`。
