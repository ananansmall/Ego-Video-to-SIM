# RAS → R1 移动抓放仿真模板

用同一条原片为场景、物体、手部、机器人和接触提供共同的帧号。先用 456 验证整条链，再用自己的物体、支撑和站位替换样本输入。456 是桌面到椅面的单循环基准，Chairbottle 用于检查带障碍绕行和中间落座后的重抓。

场景碰撞和固定支撑抓放的独立复现命令见 [模块快测](19_mobile_module_smokes.md)。

```text
原片 → RAS 同源相机、Z-up 场景与尺度 → 静态环境碰撞 + 动态物体
     → EgoFound3R 手和物体观测 → 原重定向 → AGILE 逐接触窗微调
场景 + 同一份 pair → 抓放两端站位 → 底盘避障路线 → 持物全身 IK
                → SAPIEN 连续物理与接触门限 → 逐帧验收 + 双视频
```

## 1. 准备一段可验收的数据

| 输入 | 每个样本要提供的内容 |
|---|---|
| 原片 | 原始路径、SHA-256、FPS、源帧区间，抓起、搬运、放下、手离开后的画面。长视频为同一物体记录每次接触和释放。 |
| 场景 | RAS `final_scene.glb`、源帧与相机外参的映射、米制和重力变换。背景可以保留同坐标系的 RGB 点云。 |
| 碰撞 | 每个实际用到的支撑面和路线障碍的 ID、碰撞网格、重建依据。外观 GLB 与碰撞网格共用同一家具变换。 |
| 被操作物体 | 经过同帧掩膜和深度配准的 SAM3D 纹理资产、物体 ID、质量与碰撞体。同一个瓶子全程保持同一自由刚体。 |
| 轨迹 | `paired_targets.npz` 的源帧、FPS、手与物体位姿、夹爪目标。源接触证据另外保存手部观测状态、物体 ID、释放候选帧和支撑 ID。旧 pair 的字段保持可读。 |

每个重要物体先指定角色。点云和装饰网格用于显示。地板、桌脚、椅腿、柜体、架体等会碰到机器人或持物的几何需要静态碰撞。桌面、椅面、槽底或托边同时承担支撑作用，另外记录其实际承重区域。目标物体用带纹理网格显示，再用同尺度的凸碰撞体或分解后的多个凸体参与物理。动态物体从静态场景里移除，以免同一个瓶子出现两份。

## 2. 先验收支撑，再接机器人

1. 从有明确接触的原片帧提取物体底部和支撑局部几何，用其他视角复核同一个落点。保留原始深度或点云、相机和误差。桌面和座面可提取局部平坦网格，架槽或托环要保留会决定落座的底、边和间隙。
2. 同一变换应用于可视网格和碰撞网格。将实际物体碰撞体放在源落点附近，用重力落体，记录接触在哪个 actor、法向、承重冲量、翻倒与漂移。用小范围 XY 扰动复验落点附近也能承重，移到边缘外则应失去该支撑。
3. 承重面不可辨认时保留未知。仍可交付原片回投或点云外观预览。原场景的物理释放等待支撑几何通过验收。诊断台架的结果单独标注。

456 运行时通过 `geometry.json` 指向 `scene_assets/`。`table.obj` 和 `chair.obj` 是物理碰撞，`final_scene_world.glb` 用于显示。`replay_paired_scene.py` 为静态家具加载碰撞网格，目标盒子由自由刚体接触驱动。file-015 的青色架是反例。原片看得到放手和重抓，当前架内承重区域仍缺少能交叉验证的观测。

## 3. 底盘怎么绕道，手怎么继续跟原片

1. 从抓取和放置的物体系夹持姿态分别选底盘站位。筛掉夹爪开口不够、进爪净空不足、实际躯干超限、底盘与家具相交的站位。到放置站先减速并停稳，再做低位下探。
2. 从场景碰撞网格得到底盘高度范围内的障碍。用 R1 相应朝向的底盘、轮组轮廓搜索通道。把桌腿、椅脚、狭窄处纳入。检验平滑后的连续轨迹和转向扫掠，保留净空和限速证据。
3. 持物期间保留同一夹爪相对物体的变换，沿能实际执行的路线运物体。用全身 IK 检查躯干、机械臂、腕部和持物碰撞，沿源时间轴局部重定时。接触窗内使用原片确认的关键姿态和 AGILE 微调，窗外保持原重定向参考。绕行或降速造成的实际偏差单独记录。
4. 验证层级逐步往上加。Chairbottle 按实际碰撞轮廓找到通道，连接准确站位后是 2.02 m。固定朝向的连续平移和木椅站的原地转向都通过了底盘扫掠检查。再用 SAPIEN 的平面底盘驱动、双臂收起、无负载跑 2982 个子步，家具接触为 0，终点 XY 误差 0.97 mm。下一层还要验证持瓶和全身 IK。先前两条手写路线在整机物理里碰到木椅、桌子或躯干，因此应先查通道，再解抓放两端之间的全身轨迹。

## 4. 物理回放和逐帧验收

EgoFound3R 提供同帧手物接近、追踪有效性和接触候选。AGILE 在有源证据的短窗优化手物几何。回放通过 SAPIEN 以 250 Hz 采每个物理子步的双指、目标支撑和非预期碰撞。原片漏检时保持已确认抓持。实测夹持丢失时停下或记为失败，禁止把失夹记作开爪。

| 测试 | 验收证据 |
|---|---|
| 初始落体和落点扰动 | 目标由指定的支撑面独立承重。高度、侧滑或接触角色不符时回查网格。 |
| 抓起与运输 | 双指先建立稳定接触，物体离开起始支撑，搬运时记录实际抬升、与夹爪的相对滑移、实际轨迹误差、底盘和躯干状态。 |
| 有障碍和无障碍 | 记录同一对站位的路线、最小净空、转向和实际碰撞。分别核对底盘、手臂、躯干和持物。 |
| 正常释放和移除目标支撑 | 有源释放请求且实际目标支撑连续承重才开爪。移除支撑的对照要求保持闭爪。按对象和支撑事件重置检查。 |
| 开爪后的放稳与重抓 | 测实际开口、夹爪完全离开、支撑独立承重和尾段漂移，再实际重新闭爪。现有回归可沿用 0.5 s 独立支撑、3 mm 末 15 帧漂移的验收值。 |

产物沿用 `source_and_sim.mp4`、`robot_fpv.mp4`、`physics_frames.csv`、`exec_trace.npz` 和 `verdict.json`。多段接触另存每一段的物体 ID、支撑 ID、实际闭爪/抬升/授权/开爪帧，以及每物理子步的接触记录。CSV 同时保留源帧和执行命令帧，防止把保持站位或降速后的时刻误当成原片帧。

## 5. 在 dgx56 复现 456 正例

```bash
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
flow="$repo/examples/456483158-mobile-grasp/scene_agile"
ras="$flow/full-scene-dev.tYpPDq/ras-output-v6"
out=$(mktemp -d "$flow/template-456.XXXXXX")
bash "$flow/run_full_scene.sh" "$out" "$ras"

py=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
"$py" "$repo/scripts/analysis/audit_pickplace_trace.py" \
  "$out/refined_replay" --out "$out/trace_audit.json" --require-pass
```

已通过的固定对照位于 `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/regression-456.3DnRGB`。F0–299 在 2500 个物理子步内执行，底盘走约 1.23 m，椅面 F242–244 承重、F245 开爪，之后独立支撑 1.80 s。已有 `no-support.mqk5ho` 做无支撑负例。迁移新样本时复用资产与轨迹接口，站位、障碍、物体和释放窗都从新片证据给出。

本次实际复现目录为 `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt`。验收确认 F245 开爪、独立支撑 1.836 s、末 15 帧漂移 0 mm，两版相机视频均为 300 帧、30 Hz。

在同一仓库复验 Chairbottle 候选通道的底盘执行。

```bash
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
case_dir="$repo/examples/chairbottle/contact-audit.6heRds"
out=$(mktemp -d "$case_dir/base-detour.XXXXXX")
py=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$py" "$case_dir/probe_chairbottle_base.py" "$repo" "$out/run"
```

这个探针记录每个物理子步的目标及实际 XY、朝向和家具接触。下一次加入物体时沿用相同碰撞场景，在该通道上检查收臂持瓶姿态和进出站的净空。用实际释放事件验收中间放下和重抓。

## Stage 0 与逐片验收

当前运行入口、轨迹误差、MP4 和后续测试见 [Stage 0 与逐片验收](../../agent3/stage0/20_stage0_tracking_and_acceptance.md)。
