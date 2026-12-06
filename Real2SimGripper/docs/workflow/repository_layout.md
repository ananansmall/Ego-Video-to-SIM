# 目录归属与运行产物

## Agent 3–6 的代码、计划和测试

```text
pipeline/
  agent3/stage0/  stage1/  stage2/   重定向、交互轨迹、R1 执行与渲染
  agent3/test/checks/                站位、视线、逐帧复核与专项复现
  agent4/a4_1/                       单片目标变体生成与物理预筛
    test/                            变体回归与同一 pair 的 A/B 核对
  agent5/                            派生回合证据装配
    test/robotwin/                   HDF5 字段、事件与时间轴读回
  agent6/test/checks/                URDF 相机安装、逐帧投影和可见性
docs/
  agent3/  agent4/a4_1/  agent5/  agent6/   对应使用说明与交接
  plan/  plan/deepplan/                     方法、实验顺序和晋级条件
test/pipeline/                       多个 Agent 共用的整套发布自检
outputs/experiments/<批次>/<样本>/     同次回放的 trace、视频、HDF5 和验收记录
```

已有批次在原 REPORT.md 后追加结果；复跑写入该批次中新的样本或方案目录。只在改变前后目标所用的字段一致、哈希与执行记录相符时并列报告。根目录保留已有的总 README 和变更记录。旧提交里的路径对应当时的代码，当前复现应从本分支相应 Agent 的 README 进入。


从仓库根目录开始。移动操作默认使用“运行类别 / 批次编号 / 视频 ID”，一次改动可以在同一批次对照多个视频。

| 找什么、改什么 | 唯一存放位置与用途 |
| --- | --- |
| 正式输入 | inputs/。inputs/frozen/<视频 ID>/ 保存原片、冻结 Stage 0 和执行包。inputs/agentN/ 保存该阶段独有的复现输入。每个数据集逐步挑 4–5 条，当前移动回归清单合计 5 条。 |
| 选哪些视频、用什么参数 | configs/mobile/、configs/tabletop/、configs/vlm/。移动批次以 mobile_suite.json 登记输入位置和哈希。历史导出只存 archive/legacy-root/dataset/。 |
| 正式实现 | pipeline/agent1/ 场景；agent2/hand/ 与 hoi/ 双手和交互；agent3/stage0、stage1、stage2 重定向、接触窗、物理执行。桌面与指导实验分别归 pipeline/tabletop/ 和 vlm/，有多个调用方的 R1 模块归 shared/。 |
| 上游源码和机器人资产 | third_party/。旧 external 软链接已移除。依赖安装与权重说明见 pipeline/dependencies/。 |
| 运维和排查 | scripts/maintenance/ 与 scripts/analysis/。公共入口实际调用的可复用实现放回对应 pipeline/ 模块；历史调用仍使用的旧路径可作转发。逐个查 import、shell、配置和旧复现命令后再搬。 |
| Agent 自测与交接 | pipeline/agentN/test/checks/ 放可执行检查，delivery/ 说明交付文件和判据，REPORT.md 登记最新命令、输入、结果和证据路径。跨 Agent 的公共入口检查、桌面回归和历史兼容测试归根 test/。 |
| 正式移动回归 | outputs/regression/<批次>/<视频 ID>/。批次根放 suite.json 与 results.json，视频下 preflight/ 是运动学，execution/physics/ 与 execution/report/ 保存动力学、成片和误差。回归可以判失败。 |
| 专项实验 | outputs/experiments/<运行编号>/<视频 ID>/。单阶段、A/B、设备迁移验证放这里。单片公共入口用 --out 指向该位置。 |
| 展示与历史 | examples/tabletop、examples/agent、examples/mobile 提供可直接打开的精选证据，说明其原运行与成功范围。examples 中其他旧目录仍有历史命令和资产引用。archive/ 保存可追溯旧运行。 |

## 从哪里开始看

现有正式五样本回归在 [five.oCmEMws5](../../outputs/five.oCmEMws5/results.json)。同批附带的 agent1-456 等目录是专项检查，正式样本按 suite.json 识别。现有 hot3d-layout-cpu.*、stage1-hot3d.*、portable-verification.* 都属于专项实验。物理效果以对应视频的 verdict 和 trace 判定。运行日志和中间文件保留在本次输出目录，Agent 的 test/REPORT.md 链回原件。

## 运行

从项目根目录执行 `bash pipeline/run_mobile_suite.sh both 1`。指定 R1_RUN_ROOT 时，批次直接创建在指定目录；对同一批跑入口做 A/B 时用 `R1_RUN_ROOT="$PWD/outputs/experiments" bash pipeline/run_mobile_suite.sh both 1`。已有历史批次保留原路径。

[场景测试](../../pipeline/agent1/test/REPORT.md) · [双手与接触测试](../../pipeline/agent2/test/REPORT.md) · [R1 测试](../../pipeline/agent3/test/REPORT.md) · [输出示例](../../outputs/README.md)

五样本精选展示中与正式运行逐字节相同且来源唯一的文件通过相对链接读取。发布或迁移展示目录时一起携带链接指向的 outputs/ 批次。旧 episode 导出工具默认写 outputs/episode_exports/。

## 脚本和旧测试的实际位置

| 路径 | 保留理由 |
| --- | --- |
| scripts/compat/ | 旧入口转到 pipeline/ 中的实现。旧命令使用本目录中的转发文件。scripts/ 根层的脚本别名已移除。 |
| scripts/analysis/、scripts/maintenance/ | 当前仍可按需使用的诊断和维护工具。 |
| scripts/legacy_examples/ | 旧 EF3R、AGILE、VLM、mocap 和导出实现，供原实验复现。 |
| test/history/ee17/ | EgoExplore 的第 17 组，排查漏斗抓放的接触、重力时钟、姿态和腕部相机。旧 test/ee17 路径经相对链接兼容。 |
| test/legacy_mocap/、test/stage2_ab/ | 旧 mocap 批处理和执行策略对照。 |
| test/pipeline/、test/tabletop/ | 公共入口和桌面验证。场景与接触窗检查直接从对应 Agent 的 test/checks/ 运行，根 test/scene 和 test/stage1 已移除。 |
| archive/ | 历史数据、成片、失败和旧命令。旧复现仍可能读取这里的资产，例如 ee17 的冻结轨迹。 |

[实际目录图](../../README.md#目录图)。Stage 0 的根 scripts 别名和桌面网格压缩的根 scripts 别名已移除；分析脚本直接加载正式 Stage 0 实现。旧 ee17 路径及其他有历史调用的转发仍可使用。

## 发布与后续整理

GitHub 发布源码入口为 [Ego-Video-to-SIM 的 vendor/Real2SimGripper](https://github.com/ananansmall/Ego-Video-to-SIM/tree/main/vendor/Real2SimGripper)，发布审计以 [60ca248](https://github.com/ananansmall/Ego-Video-to-SIM/commit/60ca2487f4aa362141261bb4f5e4dba87f0f885e) 为本轮代码基准。该公开快照为 [739311f](https://github.com/ananansmall/Ego-Video-to-SIM/commit/739311fd446e87ac5969bc81d4ec94fd98628950)，补入原许可证，测试代码与 60ca248 一致。服务器冻结输入、模型权重、回放和历史媒体仍由运行环境提供。

- scripts/ 根层软链接为 0。analysis 下仍有 3 个到 Agent 检查和桌面检查的入口，分别为地板探针、IK 指导检查与桌面 trace 审计。test/ee17 与桌面历史基线也有兼容链接。后续清理以实际引用和历史复现检查为依据。
- 根 test/ 的 stage2_ab、legacy_mocap 依赖旧实验。移动公共回归从 pipeline/run_mobile_suite.sh 启动。旧代码迁移时核对显式文件路径、Python 导入与子进程参数。
- 部署到新机器先按 dependencies 安装并准备冻结输入。已有原片入口目前仍需传入样本配置、原始重定向包以及经过审核的接触窗；五样本冻结回归可单独验执行。

独立仓库 main 保存当前已验证的实际源码。最新独立仓版本从有权限的 GitHub 账号获取。总仓公开 ZIP 对应上文记录的代码快照。 [独立仓库 main](https://github.com/ananansmall/Real2SimGripper/tree/main)

### 独立仓发布前的物理验收

每次修改先从上一版独立仓提交在服务器临时目录展开。专项验收放 outputs/experiments/<实验>/<尝试>/qualification/<批次>/<样本>，只缩小样本列表。通过后用原清单与同一份代码写到同一尝试的 regression/<批次>/<样本>，保留独立的 suite.json、results.json 与执行日志。实验根 REPORT.md 链接四视图、头部、右腕和逐帧结果。验证通过的执行源码和目录说明进入独立仓 main，源片、物理 trace 和中间产物按服务器目录归位。

重抓专项仍使用正式冻结样本。已审阅的重抓窗口随输入执行包登记源帧、物体 ID 和支撑 ID。实测承重／开爪／撤腕／再次接触／真实离台在 outputs 的同一份逐帧证据中查。专项批次写入同一实验下的新尝试目录，原发布批次保留作对照。

续跑专项由 Stage 2 执行器生成，目前单独保留为候选。原片、标定、冻结 Stage 0 与 pair 仍从 inputs/ 读取。生成的续跑仿真、三路视频和逐帧标注只写本次批次的 outputs/。同一次尝试如需补跑受影响样本，放 recovery/<批次>/<样本>，并保留首次的退出状态与日志。
