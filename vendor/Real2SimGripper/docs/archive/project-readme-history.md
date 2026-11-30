# 项目历史说明与阶段快照

从 [五类文档总览](../00_管线总览.md) 进入。生产入口集中在 [pipeline/](../../pipeline)，验证脚本在 [test/](../../test)，下文保留历史成果与使用记录。EgoExplorer ep5 的代码与验收见 [ep5 阅读指南](mobile/EgoExplorer_ep5.md)，历史运行见 [ep5 运行目录](../../examples/egoexplore/ep5/README.md)。

**2026-10-22 IK/Agent 阶段快照：** [当前阶段总结与下一步](09_阶段总结与下一步.md) · [完整实测报告](08_IK与Agent受控实验.md)。三档预算与缓存修复已完成，速度与精度兼得、GT prompt 最终精度优势尚未成立。

**2026-10-25 WBC 修复轮：** [控制算法与跟随误差（统一说明）](10_控制算法与跟随误差.md) · 逐帧底盘朝向参考 + SE(2) 跟随修复后，chairbottle IK mean 11.8→6.66mm、跳变帧清零；456483158 双链（HaWoR/EgoFound3R）验证通过，按视频归档见 `archive/legacy-root/output/`。

真实第一人称（ego）视频 → Galaxea R1 夹爪 RoboTwin(SAPIEN) 物理执行的 **real-to-sim 数据生成管线**。

输入一段真实 egocentric 抓取视频的重建产物（场景 GLB + MANO 手部轨迹），本仓库自动复现为
R1 单臂/双臂夹爪在 RoboTwin 物理仿真中的抓取-搬运-放置动作，并输出：

- 多视角渲染视频（正面 / 侧面 / **原始 FPV（复现真实相机轨迹）** / 腕部 / 胸部）
- RoboTwin 格式 hdf5 训练数据
- 物理成功率量化（抬升 / 滑移 / 抓前位移）与**仿真闭环 verifier 自动重搜**

本目录是 dgx56 上独立维护和实跑的 Real2SimGripper 工程。[Ego-Video-to-SIM 发布分支](https://github.com/ananansmall/Ego-Video-to-SIM/tree/real2simgripper-agent-layout/Real2SimGripper)同步项目实际源码，总仓的历史主线可通过子模块固定旧版本。

---

# 2026-10-23 阶段成果

## 1. 粉鸭 pick→place：仿真末点与人类真值重合

![粉鸭 pick-place 最优配置](../../archive/legacy-root/demo_output/duck/robotwin_r1_duck_plate_best.gif)

| 指标 | 值 |
|---|---|
| 物理判定 | **PASS []**（原始 verdict，无需兜底）|
| 末端跟踪误差 | **64.3 mm** |
| **偏离人类示范真值** | **0.0818**（x 0.2cm / y 2.0cm）|
| 鸭子末态 | z=0.786，**在盘上**（`on_target=True`）|
| 俯视图 | 仿真末点（品红 ×）与人类真值（蓝星 ★）几乎重合 |

配置：`base_xy=[0.30,−0.38] · place_t=0.0 · time_scale=3.0 · place_hover=0.07 · grip_open_q=0.05 · ik_seeds=16 · ik_max_iters=300` + COACD

## 2. 大范围跟随：第二条轨迹端到端跑通（零调参）

![seq456483158 大范围跟随](../../archive/legacy-root/demo_output/large_range/seq456483158_large_range.gif)

| 指标 | 值 |
|---|---|
| 轨迹来源 | 视频 `456483158.mp4`（720×1280，300 帧）→ HaWoR → 夹爪轨迹 |
| **底盘行程** | **0.9694 m**（真实大范围，底盘跟随手部）|
| **IK 位置误差** | **mean 0.93 mm** / p95 3.49 / max 4.53 |
| IK 姿态误差 | mean 0.01° / max 0.06° |
| 物理 vs IK 理想 | 位置 mean 3.1mm / max 14.3mm；姿态 mean 0.78° / max 8.39° |
| 限位违反 / 贴限位 / 跳变帧 | **0 / 0 / 0** |
| WBC 参数 | **auto 稳健基准**（`w_base=3.0 w_bcont=5.0 base_range=1.0`），未针对本条调参 |

**泛化意义**：这是第二条大范围轨迹（不同于 chairbottle 的 592 帧/另一场景），用完全默认参数一次跑通。

> 📁 产物索引：[`demo_output/README.md`](../../archive/legacy-root/demo_output/README.md) · [`results/README.md`](../../results/README.md)
> 🔧 复现入口：`python scripts/compat/pipeline.py configs/seq456483158_large_range.json`

---

## 管线总览

```
真实 ego 视频
   │
   ├─► {final_scene.glb 场景重建, mano_ras_reconstruction.npz 手部轨迹}
   │
   ▼
① GLB 资产压缩 (compress_duck / compress_scene)
   减面 ~54x + 顶点色烘贴图 (SAPIEN 不读 GLB 顶点色)
   ▼
② RoboTwin/SAPIEN 场景搭建 (robotwin_r1_duck_grasp.py)
   桌面 + R1 + 目标物 + 其余道具(纯视觉) + FPV 相机轨迹复现
   ▼
③ 手 → 夹爪 retargeting
   控制点标定(物体在手系固定偏移) → 零相位平滑 → 同系平移映射(三轴跟随)
   → 可行几何姿态(垂直下探 + 窄边开合) → 高位对中悬停 + 垂直插入
   ▼
④ 物理执行 + 量化 (逐帧 IK 连续性正则 + IK 发散保护 + 运动学限幅平滑)
   PD 驱动(stiffness 1000 + 逐物理步重力/科氏补偿) + 夹爪时序 + 限幅平滑器
   ▼
⑤ 仿真闭环 critic (robotwin_r1_duck_autotune.py)
   verify_grasp 判定 → FAIL 时有界参数空间随机重搜 → 最优配置回灌
```

## 目录结构

```
Real2SimGripper/
├── README.md                          # 本文件
├── docs/
│   └── robotwin_r1_duck_grasp.md      # 详细实现总结（链路/参数/指标/坐标系约定）
├── scripts/
│   ├── robotwin_r1_duck_grasp.py      # 核心：场景+IK+物理执行+FPV 渲染
│   ├── robotwin_r1_duck_dataset.py    # RoboTwin 格式 hdf5 数据生成
│   ├── robotwin_r1_duck_autotune.py   # 仿真闭环 critic（失败自动重搜参数）
│   ├── scan_base.py                   # 简单左右平移基座扫描（默认基线）
│   ├── agentic_place.py               # agentic real2sim：VLM 看图+数值自主定位机器人基座
│   ├── agentic_traj.py                # agentic 轨迹平滑优化：慢放/重定时 + 平滑参数寻优 + VLM 复核
│   ├── compress_duck.py               # 目标物 GLB 资产压缩
│   └── compress_scene.py              # 场景其余物体压缩
└── third_party/RoboTwin/envs/          # RoboTwin 场景构建依赖 (create_table/create_box 等)
```

## 环境依赖

```bash
conda create -n robotwin_curobo python=3.10 -y
conda activate robotwin_curobo
pip install sapien==3.0.0b1 transforms3d trimesh imageio
```

运行时资产（脚本内常量，按需修改）：

| 常量 | 默认值 | 说明 |
|---|---|---|
| `R1_URDF` | `/tmp/GalaxeaManipSim/galaxea_sim/assets/r1` | Galaxea R1 URDF（来自 [GalaxeaManipSim](https://github.com/OpenGalaxea/GalaxeaManipSim)） |
| `GLB` / `NPZ` | `traj_data_min/...` | Ego-Video-to-SIM 上游重建产物（场景 GLB / 手部轨迹） |
| `DUCK_DIR` / `SCENE_DIR` | `/tmp/...` | 压缩资产缓存（首次运行自动生成） |

## 用法

```bash
# 1) 渲染视频 + 量化指标
CUDA_VISIBLE_DEVICES=0 python scripts/compat/robotwin_r1_duck_grasp.py

# 2) RoboTwin 格式 hdf5 数据
CUDA_VISIBLE_DEVICES=0 python scripts/legacy_examples/vlm/robotwin_r1_duck_dataset.py

# 3) 简单平移基座扫描（默认基线：找消除 IK 顶限位的左右位置）
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/scan_base.py

# 4) 仿真闭环 critic（默认参数 FAIL 时自动随机重搜，最优配置写 JSON）
CUDA_VISIBLE_DEVICES=0 python scripts/legacy_examples/vlm/robotwin_r1_duck_autotune.py --trials 8

# 5) agentic real2sim（VLM 视觉闭环，自主定位机器人基座；可选微调层）
#    先起本地 VLM 服务（OpenAI 兼容端点 :18000），再跑闭环
CUDA_VISIBLE_DEVICES=0 python scripts/compat/agentic_place.py --rounds 6
```

输出（`demo_output/`）：多视角 GIF/MP4、mano vs R1 轨迹对比图、`robotwin_r1_duck_episode0.hdf5`。

## 关键设计

### 手 → 夹爪 retargeting
- mano 轨迹是掌心中心，接触在指尖：先标定**物体在手坐标系内的固定偏移**，逐帧按腕姿带过去得到贴合物体的控制点。
- 位置：两系同为 Z-up 米制，仅平移映射，**三轴全部跟随**真实人手轨迹。
- 姿态：平行夹爪不照搬五指腕部翻滚，采用**可行几何**（垂直下探 + 物体窄边开合 + 对中悬停插入）。

### 物理稳定性
- **重力补偿**：`compute_passive_force(gravity=True, coriolis_and_centrifugal=True)` + `set_qf` 逐物理步执行，PD 降到 1000/200 仍无下垂、动作柔顺。
- **IK 发散保护**：solve_ik cost>1.0（解到限位角）时保持上一帧解，避免个别不可达帧污染整条轨迹。
- **运动学限幅平滑器**：速度/加速度/jerk 三级链式限幅（级联稳定设计——多阶约束交织迭代会互相泵送能量发散，禁止）。
- **夹爪高摩擦**：手指与物体接触面 `friction=1.0`（PhysX 取两接触面平均，两侧都设）。

### FPV（原始第一视角）相机
从 ras `extrinsics/`（逐帧 w2c）复现真实 ego 相机轨迹：
extrinsics 世界系与手部轨迹世界系逐帧回投残差 0.0mm（同系直接取用），相机中心/视线/向上向量
逐帧解析 → 以目标物为锚纯平移映射到 RoboTwin → 沿视线前移 0.25m（避免机器人头部遮挡）→
OpenCV→SAPIEN 轴转换逐帧 `set_pose`。内参 fovy 由 `intrinsic.txt` 现算（2·atan(cy/fy)）。

### 仿真闭环 critic（agent 位置）
管线中 agent 的实际使用位置就是**仿真闭环 verifier**（`robotwin_r1_duck_autotune.py`）：
`verify_grasp()` 纯物理判据（未打飞 / 真抬起 / 未滑脱 / 落桌面 / 跟随完整）→ FAIL 时在有界参数空间
（物体位置、悬停高度、夹持开度、抓取/释放帧、**机器人基座位置**）随机搜索并按分保留最优配置。
渲染与数据生成均消费该配置，无需人工调参。

### agentic real2sim（VLM 视觉闭环，`agentic_place.py`）
随机搜索解决"抓不住"，而"把机器人摆对位置"（跟随后段 IK 不可达冻结）用**视觉推理**更合适。
复现 Agentic Real2Sim 的 *渲染 → 视觉推理 → 调场景 → 再渲染* 闭环：
用失败帧的「左前 3/4 + 俯视」两张图 + 数值（目标点/当前点/误差/可达范围）喂给本地 VLM
（Qwen3.8-27B, OpenAI 兼容端点），VLM 输出基座位移 `{dx, dy, reason}` 并迭代。
结果：默认基座 follow_max 230mm → VLM 自主移到 `[0.12,-0.42]` → **64.5mm**，后段完整跟随。

## 已知边界与扩展计划

- **关节限位（已解决）**：搬运至高点时肩关节 j2 顶死 URDF 上限（3.2289），后段末端目标超出左臂可达空间。
  **最简解 = 简单左右平移基座**：`scan_base.py` 扫描得左右甜区 `x≈0.1~0.2`，默认取 `[0.20,-0.42]`，
  follow_max 230mm → **62.4mm**，后段完整跟随。agent（VLM）作为**可选微调层**（`[0.12,-0.42]` → 64.5mm）。
- **两阶段思路**：① 先给"简单平移即可完整跟随"的基线（默认解）；② 再把 agent 接进来，
  用于**轨迹 + 机器人**的进一步优化，产出更好的抓取示范数据。
  - ② 的轨迹优化 = **慢放/重定时（`time_scale`）+ 平滑参数寻优**，`agentic_traj.py` 自动跑
    *基线→慢放扫描→精修→VLM 复核* 闭环（详见 docs §7.7）。
- **JSON 任务输入扩展**（计划中）：后续将支持 JSON 描述任务——被抓物体、左/右/双手臂、抓取/释放帧，
  由管线自动配置执行；夹爪其他任务变体（推/拉/翻转等）可由 agent 在 `build_episode(params=...)`
  接口上扩展。

详细实现见 [docs/robotwin_r1_duck_grasp.md](robotwin_r1_duck_grasp.md)。

## JSON 任务与 IK 预算（2026-10-22）

固定基座任务通过 `pipeline` 统一加载 JSON、机器人与碰撞设置。`tuning.ik_seeds`
是真正生效的种子配置：fast=4、balanced=8、accurate=16。默认验收保留 16；
`agentic_agent` 搜索默认使用 4，可用 `--ik-seeds 8/16` 覆盖。档位表示搜索预算，
最终示范保真度必须用完整物理重放测量。

```bash
python scripts/compat/pipeline.py configs/duck_to_plate.json --set ik_seeds=8
python scripts/compat/agentic_agent.py --task configs/duck_to_plate.json --budget 5 --ik-seeds 4
python test/tabletop/test_ik_agent.py
```

种子数进入缓存 key，历史查询和最优选择只使用当前代码及当前 IK 档位。
新循环的 prompt 同时给出 `gt_dist / gt_x_cm / gt_y_cm`；`--without-gt` 用于隐藏显式
GT 的消融，两组仍共享含 GT 的评分。预算包含起点首次评测。

本轮 IK 测量与 Agent 受控实验见 [实验记录](08_IK与Agent受控实验.md)，
原始 JSON 和日志位于 `results/ik_agent_20261022/`。本轮测量和验收已完成，
结论以原始评测数据和冻结源码为准。

## 发布与 Stage 0／1／2

- [原仓主管线目录、公共入口和验证命令](../workflow/mobile/LAYOUT_AND_VALIDATION.md#2-原仓运行目录)

- [发布、引用库和安装版本](../../pipeline/dependencies/README.md)
- [空间尺度、接触交接、全身执行与第一人称视角](../workflow/mobile/contract.md#基础链的空间标定视角与交互)
