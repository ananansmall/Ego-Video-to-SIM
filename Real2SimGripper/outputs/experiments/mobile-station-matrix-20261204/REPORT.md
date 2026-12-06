# 移动操作站位回归

本批次从已验收的 Agent 3–6 双桌杯回合出发。2.60 m 等高参照保留。四个变体各改一项，短距 1.80 m、长距 3.20 m、后桌升高 80 mm、后桌降低 80 mm。杯体和前桌初态固定。前后站位按支撑的平移保留夹持时的局部关系，底盘走廊和手腕路径共用时钟，远距增加行驶时间。原 2.60 m 的手、杯、底盘和阶段数组逐元素复现。[双桌基准和 Agent 3–6 入口](../agent3-station-20261203/REPORT.md#agent-3-6-双桌水杯测试例)

本批次使用公开 R1 入口。所有短距、长距和高度变体用同一组 50/40 mm 离台与持物门控，依据 PhysX 回读判定。汇总器检查实际到站误差不超过 20 mm、实际转向与输入偏差不超过 5°，以及真实离台、无提前搬运、无自碰/碰桌和承重后的独立放稳。姿态、机械关节余量和落点误差逐项列入证据。桌距是桌心间距，底盘净位移按实测起终点计算。

## 四组场景实测

| 变体 | 桌距 / 高差 | 底盘净移 / 转角 | 到站 XY / 落点 XY 误差 | 后桌独立支撑 / 位移范围 | 判定 |
|---|---:|---:|---:|---:|---|
| 短距 | 1.80 m / +0 mm | 0.300 m / 179.996° | 0.18 / 13.72 mm | 1.0 s / 0.014 mm | 通过 [逐帧判定](cup-tables/short-18/physics/verdict.json) |
| 长距 | 3.20 m / +0 mm | 1.700 m / 179.994° | 0.41 / 10.19 mm | 1.0 s / 0.009 mm | 通过 [逐帧判定](cup-tables/long-32/physics/verdict.json) |
| 后桌升高 | 2.60 m / +80 mm | 1.100 m / 179.994° | 0.49 / 1.79 mm | 1.0 s / 0.002 mm | 通过 [逐帧判定](cup-tables/raised-80/physics-continuation-fix/verdict.json) |
| 后桌降低 | 2.60 m / -80 mm | 1.100 m / 180.000° | 0.38 / 33.10 mm | 1.0 s / 0.001 mm | 通过 [逐帧判定](cup-tables/lower-80/physics/verdict.json) |

四组记录均满足实际离台、无提前搬运、承重后打开、无自碰/碰桌、撤腕后 1 秒放稳。四组仍有躯干姿态质量门未过。降低 80 mm 用例的场景放下目标误差为 33.10 mm，续测时应先比较下放前的实际可达站位和末态变化。

升高组初次运行在 F491 尝试物理续跑时发现已下发的手腕位姿缓冲区未扩展。公共代码同步延长该缓冲区。同一份 pair、原物理门控和场景复跑后通过。

[短距动图](cup-tables/short-18/physics/overview_and_overhead.gif) · [长距动图](cup-tables/long-32/physics/overview_and_overhead.gif) · [抬高后桌动图](cup-tables/raised-80/physics-continuation-fix/overview_and_overhead.gif) · [降低后桌动图](cup-tables/lower-80/physics/overview_and_overhead.gif)

短距组补跑 Agent 5、6。HDF5 读回 74/74，独立恢复初态后执行 12,717 个子步，23 个关节、杯位移和支撑冲量差均为 0，双指接触计数一致。[HDF5](cup-tables/short-18/a5a6-verification/episode.hdf5) · [读回](cup-tables/short-18/a5a6-verification/agent5_readback.json) · [独立重放](cup-tables/short-18/a5a6-verification/agent6_comparison.json)

## 456 耳机盒

冻结的正式回放使用 pair d2a39cfa…，300 帧。F73–237 共 165 帧检测到双指接触。F80–231 底盘净移动 0.949 m，路径长 1.203 m，物体 XY 净移动 0.892 m。F233 承重授权，F238 实测开爪并撤出接触，随后椅面独立支撑 1.004 s，记录窗口盒心位移范围 0.00234 mm。该回放另有 3 帧机器人碰支撑、9 行提前搬运，第三段躯干实测 19.21°。HDF5 读回 90/90。旧成功版媒体验收的 1.053 m、1.836 s 来自独立记录。[冻结物理判定](../../regression/five-intake-20261202/456/episode/evidence/verdict.json) · [历史成功版原片与仿真](../../../docs/success/456/source_and_sim.mp4) · [冻结公共回放头部](../../regression/five-intake-20261202/456/episode/robot_head.mp4) · [冻结公共回放右腕](../../regression/five-intake-20261202/456/episode/robot_wrist.mp4)

**当前代码复跑。** 使用相同的冻结 pair 和场景，修复了公共卸力入口在没有执行种子时仍访问声明开口的问题。重放在 F88 杯心高度变化达 50 mm，F89 搬运放行，229 行记录到双指夹持。F230–F232 椅面有载荷，分别为 0.674、0.780、0.780 N·s，底盘已停稳。F233 降到 0.037 N·s，F234 为 0，之后长时间停在等承重状态。300 帧结束时没有承重授权、实测开爪或独立放稳，当前回放判失败。躯干与碰桌门控仍有问题，关节余量在硬限内。[当前原片与仿真](456/current-fixed/source_and_sim.mp4) · [头部](456/current-fixed/robot_head.mp4) · [右腕](456/current-fixed/robot_wrist.mp4) · [逐帧 trace](456/current-fixed/multicontact_trace.npz) · [判定](456/current-fixed/verdict.json) · [复现](456/reproduce.sh)

## 不同操作的已有对照

- **多次取放。** Chairbottle 的真实物理记录从桌面取瓶，在木椅 F166 承重授权、F173 开爪，F224 重抓。在白椅 F599 授权、F604 开爪。两次独立支持窗均为 1.0 s，位移范围分别为 0.036 和 4.364 mm。该证据记录了右手连续重抓，原片跟随和关节、躯干质量门控仍有失败。[回合报告、视频与复现](../chairbottle-episode-20261202/chairbottle/REPORT.md)
- **同工位桌面。** 7 号用于在近零底盘移动的条件下检查接近、夹持、落座与释放。现有成功证据与复现入口单独保存。[7 号历史成功证据](../../../docs/success/pickplace7/README.md)

## 选位失败的排查顺序

多组合理站位都无法完成同一交互时，先用物体尺寸、支撑高度、夹爪开口和同帧手物关系核验场景到 R1 的尺度与映射。双桌杯提供已知米制尺寸的参照。456 这次已经到站并短时接触椅面，失败点是 F233–234 承重消失，按物理落座问题复核。[选位验收规则](../../../docs/plan/agent_acceptance.md#选位失败先验尺度与映射)

## 复现四个场景变体

从仓库根目录执行，设置 R1_PY 和 PINK_PYTHON。若 Pinocchio 在另一个 Python 库路径下，通过 R1_FIXTURE_PYTHONPATH 指向与 R1 解释器 ABI 匹配的目录。每组使用新输出目录。

```bash
run=pipeline/agent3/test/cup_tables/run_public_matrix_case.sh
out=outputs/experiments/station-matrix-rerun-01
bash "$run" "$out/short-18" 1.8 0
bash "$run" "$out/long-32" 3.2 0
bash "$run" "$out/raised-80" 2.6 0.08
bash "$run" "$out/lower-80" 2.6 -0.08
```

每组 package_receipt.json 保存 pair 与场景身份，physics 目录保存 verdict.json、multicontact_trace.npz 和 motion_summary.json。渲染和 Agent 5、6 命令沿用[加宽双桌指南](../agent3-station-20261203/cup-tables/REPORT.md#加宽公共回放与复现命令)。
