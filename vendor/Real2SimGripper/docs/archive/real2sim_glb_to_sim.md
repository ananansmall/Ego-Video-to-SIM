# Real2Sim 管线：能力清单 与 GLB→仿真参数生成

> 本文只写**有证据支撑**的东西。区分三档：
> **✅ 已实现并验证**（有实跑产物）/ **⚠️ 代码存在但没验证过** / **❌ 未实现**。
>
> 更新：2026-10-15

---

## 1. 能力清单

### 1.1 ✅ 已实现并验证

| 能力 | 证据 |
|---|---|
| GLB → 场景装配（几何/位置/颜色，1:1 无缩放） | 多次跑通，物体相对位置与视频一致 |
| 资产压缩：减面 + 顶点色烘贴图 | 日志 `645564 → 12000` 三角 = **53.8x** |
| 人手轨迹 retargeting（掌心→控制点标定 + 三轴跟随 + 可行几何姿态） | `follow_max` / 抬升 / 滑移指标 |
| 逐帧 IK（双向传播）+ 发散保护 + 三级限幅 | 日志有贴限位诊断与平滑前后统计 |
| PD 驱动 + 逐物理步重力/科氏补偿 | 代码 `step_sim()`，抓取稳定 |
| 多视角渲染（正面/侧面/腕部/胸部） | `demo_output/*.gif` |
| FPV 复现真实 ego 相机轨迹 | 视角与视频构图对齐（**但被 R1 头部遮挡**，见 §5）|
| 把**仿真 FPV 与真实视频逐帧并排**比对 | `scripts/agentic_replay_frames/r0_*.png` |
| 放置目标修正：把物体准确放到指定盘子上 | 鸭子落盘，**盘内余量 35mm**（`place_t=0.6 / ts=3 / hover=0.07`）|
| **数值搜索**优化未知参数（缓存 + 模式搜索 + 自适应步长） | `agentic_optimize_cache.json` 里 9 条评测，自动搜出 `place_hover=0.07` |
| **VLM 视觉问答**（看图给判断，OpenAI 兼容端点） | 独立测试：读 `smooth_compare.png` 并准确报出图中数字，26s |
| **VLM 驱动基座定位**（`agentic_place.py`） | 10-14 实跑：`[0,-0.5]→[0.12,-0.5]→[0.12,-0.4]`，follow `229.9→122.6→62.2mm`，VLM 每轮给出理由 |
| VLM 复核轨迹平滑（`agentic_traj.py`） | `agentic_traj_best.json` 内含 VLM 原文 |

### 1.2 ⚠️ 代码存在，但**从未验证过**

| 项 | 说明 |
|---|---|
| `agentic_replay.py --vlm` | 该脚本的 VLM 判定路径**没跑过**——历次都是用 `--no-vlm` 跑的 |
| `agentic_optimize.py --vlm` | 同上，VLM 复核路径未跑过 |

### 1.3 ❌ **未实现**（别当成已有能力）

| 项 | 实际状况 |
|---|---|
| **agent 在搜索循环内指导调参** | **没有**。`agentic_optimize.py` 是**纯数值模式搜索**；VLM 只在**最后复核一次**（且没跑过）。所谓"agent 驱动调参"**目前不成立** |
| `released_on_table` 判据在核心 verifier 里的修复 | 只在优化器里用 `pass_eff` 绕过，**核心 `verify_grasp` 未改** |
| `place_t=0.7` 死区的原因 | 未排查（0.6 好 / 0.7 崩 / 0.5 好，**非单调**）|
| FPV 被机器人头部遮挡 | 未解决 |
| JSON 任务输入（SELECT object/arm/frame） | README 里写"计划中"，**未实现** |

---

## 2. GLB → 仿真场景与物体的参数生成

### 2.1 全链路

```
final_scene.glb (VGGT/Omega 重建, 米制, 顶点带色)
        │
        ├─ trimesh.load(force="scene") → geometry_0..geometry_8
        │     每个 geometry = {vertices, faces, vertex_colors}
        ▼
① 几何提取与压缩      (compress_duck.py / compress_scene.py)
        ▼
② 场景装配与坐标映射  (build_episode)
        ▼
③ 物理 / 渲染参数赋值 (全部硬编码)
```

### 2.2 每个物体的参数来源

| 参数 | 来源 | 备注 |
|---|---|---|
| `center` | `(V.min+V.max)/2` | bbox 中心，在 GLB 顶点系 |
| `extent` | `V.max−V.min` | 用于 `duck_half`、开合轴选择、盘子范围判定 |
| 三角面 | quadric 减面 | 粉鸭 → **12000**；道具 → **8000** |
| 颜色 | 顶点色 → UV atlas(1024) → 烘成 PNG | `bake_vertex_attr_textures` |

产出：`/tmp/duck_assets/`（`pink_duck.obj` + `duck_meta.npz`）、`/tmp/scene_assets/`（`geometry_N.obj` + `scene_meta.npz`：name/center/extent，8 个物体）。

### 2.3 场景装配（核心公式）

**尺度：1:1，无缩放**（粉鸭 8.98×11.17×7.85cm，蓝盘 25.0×25.1×2.5cm）。

**锚点**：粉鸭放到桌面指定位置
```python
duck_rb_center = [DUCK_RB_XY[0], DUCK_RB_XY[1], TABLE_Z + duck_half]   # [0, -0.18, 0.7793]
```

**其余道具——以粉鸭为锚的同系平移：**
```python
p_rb = duck_rb_center + (c_glb - duck_center_glb)
```
只保**相对位置**，无旋转、不还原绝对朝向。

**非 GLB 来源（脚本新建）：**

| 物体 | 生成方式 |
|---|---|
| 桌面 | `create_table(Pose([0,0,0.74]), 1.2×0.7, 白)` — static |
| 背景墙 | `create_box(Pose([0,1,1.5]), [3,0.6,1.5])` — static |
| 地面 | `scene.add_ground(0)` |

⚠️ 真实视频里是**红桌布**，仿真是**白桌面** —— 视觉差异最大的一处。

### 2.4 物理与渲染参数（**全部硬编码，不从 GLB 推断**）

| 对象 | 刚体 | 质量 | 碰撞 | 摩擦 | 阻尼 |
|---|---|---|---|---|---|
| **粉鸭**（可抓物）| dynamic | **0.04 kg** | `add_multiple_convex_collisions_from_file`（SAPIEN 自动凸分解）| **1.0/1.0, restitution 0** | linear 0.5 / angular 5.0 |
| 其余 7 个道具 | static | — | **无**（纯视觉）| — | — |
| **盘子**（`plate_geom` 指定时）| static | — | **有**（让物体能落上去）| 默认 | — |
| 桌面 / 墙 | static | — | 有 | 场景默认 | — |

- 场景默认材质 `static=0.5, dynamic=0.5, restitution=0`；`dt = 1/250`
- 夹爪手指 link 也设 `friction=1.0`（PhysX 取两接触面平均，**两侧都要设**）
- 渲染材质**必须显式建**（SAPIEN 既不读 GLB 顶点色，也不读 OBJ 的 MTL）：`metallic=0, roughness=0.85` 哑光
- 光照：`ambient 0.90` + **单个**平行光 `0.40`（去掉点光源，消除阴影闪烁）

---

## 3. 放置目标修正

视频里人手把粉鸭放到**蓝色圆盘**上；单目重建末端有 ~13cm 漂移，释放点压在盘**边缘**。

**盘子是谁**：`id_scene_mapping.json` 写 `plate:[5]`（`geometry_5`），但它是**黄褐色、8.3cm 高**。按**顶点色 + 尺寸 + 视频**确认为 **`geometry_8`**（青蓝 (65,135,152)，25×25×2.5cm）。

**修正逻辑**（`plate_geom` 打开时）：
```
... 抓取/搬运段：完全跟随人手 ...
① 高位 xy 对中到落点（3 帧）
② 纯垂直下放 → 盘面静置高度 rest_z = plate_top + duck_half
③ 到达释放帧 → 张开放置
④ 释放后：沿人手回撤方向抬起（不原地高抬，否则太远顶限位）
```

**`place_t`**：盘心离基座 0.63m，**超出左臂可达范围**（IK 顶肩限位 → `follow_max` 181mm）。
`place_t=0` 盘心，`=1` 挪到盘边（仍在盘上）——用一点"居中度"换"可达性"。

---

## 4. 参数优化实况（诚实版）

### 4.1 现状：**数值模式搜索，不是 agent 驱动**

`scripts/compat/agentic_optimize.py` 实际做的事：
- 坐标下降 / 模式搜索：逐参数 ±step 扰动，有改进移动并放大步长，无改进收缩
- 结果缓存（一次评测 ~20 分钟，中断不重算）
- **不修改任何已有脚本**，只 `build_episode(params=...)`；自动跳过核心脚本不支持的参数

**没做的事**：VLM 参与搜索决策。代码里 VLM 只在**最后复核一次**，且**没跑过**。

**我手工介入的地方**（必须说明）：
- 搜索空间、步长、评分函数是我定的
- 缓存里**预置了 3 条我手挑的实测结果**
- 搜索起点 `place_t=0.6` 是我选的
- ✅ **唯一由搜索自动发现的是 `place_hover=0.07`**（来自对 `place_hover` 的 ±步扰动）

### 4.2 真实结果（基座 `[0.12,-0.40]`，盘子 `geometry_8`）

| score | place_t | ts | place_hover | follow | 距盘心 | 盘内余量 | 真在盘上 |
|---|---|---|---|---|---|---|---|
| **1414** | **0.6** | **3.0** | **0.07** | 81.1mm | 91.7mm | **34.6mm** | ✅ |
| **1409** | **0.5** | **3.0** | **0.07** | 83.8mm | 92.6mm | **37.5mm** | ✅ |
| 434 | 0.6 | 3.0 | 0.10 | 101.4mm | 76.5mm | 17.5mm | ✅ |
| 432 | 0.5 | 3.0 | 0.10 | 100.8mm | 79.1mm | 47.8mm | ✅ |
| 376 | 0.6 | 2.0 | 0.10 | 105.4mm | 88.5mm | 5.5mm | ✅ |
| 282 | 0.9 | 2.0 | 0.10 | 76.8mm | 151.2mm | **−21.4mm** | ❌ 偏出盘沿 21mm |
| −958 | 0.7 | 3.0 | 0.07 | 158.3mm | 173.1mm | −29.8mm | ❌ |
| −1478 | 0.7 | 3.0 | 0.10 | 88.7mm | 240.9mm | −111.6mm | ❌ |

**能做到**：`place_t 0.5~0.6 + time_scale 3.0 + place_hover 0.07` → `follow_max` 81~84mm（阈值 100），落点距盘心 ~92mm、**盘内余量 35~38mm**。

**`place_hover` 是搜索自动找到的关键参数**：0.10 → 0.07 让 `follow_max` 从 101.4 掉到 81.1mm。

### 4.3 关键发现：`released_on_table` 是假阴性

之前所有配置都"差 1.4mm 不过"，**卡点不是 IK，是判据**：
`released_on_table` 要求末态 `z ≤ 桌面+6cm`，而**盘子比桌面高 2.5cm**，物体静置盘上 `z≈0.805 > 0.80` —— **"放到盘子上"这个目标下该判据必然失败**。

处理：优化器里算 `pass_eff`（除该项外全过 + 确实在盘上 = 通过）。**核心 `verify_grasp` 未改。**

### 4.4 VLM 真正被用过的地方

| 脚本 | 是否真跑过 VLM | 结果 |
|---|---|---|
| `agentic_place.py`（基座定位）| ✅ 是 | `[0,-0.5]→[0.12,-0.5]→[0.12,-0.4]`，follow `230→123→62mm` |
| `agentic_traj.py`（轨迹复核）| ✅ 是 | JSON 内含 VLM 原文判定 |
| `agentic_replay.py` | ❌ 否（全程 `--no-vlm`）| — |
| `agentic_optimize.py` | ❌ 否 | — |

---

## 5. 现有文档（README / docs/robotwin_r1_duck_grasp.md）核对

| 说法 | 结论 |
|---|---|
| 资产压缩（减面 ~54x + 顶点色烘贴图）| ✅ |
| 场景 = 桌 + R1 + 粉鸭(动态) + 其余道具(纯视觉静态) | ✅ 跳过地面后 **7 个视觉道具** |
| retargeting / PD+重力补偿 / IK 保护 / 三级限幅 / FPV | ✅ |
| `demo_output/` 产物清单 | ⚠️ 部分过时（实际有 `baseline` / `traj_optimized` / `agentic_new`）|
| 放置目标修正（`plate_geom`/`place_t`）| ❌ 文档未写 |
| `agentic_replay.py`、原始视频 `7.mp4` | ❌ 文档未写 |
| JSON 任务输入 | ❌ 文档标"计划中"，仍未实现 |

---

## 6. 已知问题

| # | 问题 | 状态 |
|---|---|---|
| 1 | FPV 多数帧被 R1 头部遮挡 | 未解决 |
| 2 | 桌面白色 vs 真实红桌布 | 未解决 |
| 3 | `on_plate` 曾用对角距离（过宽）| ✅ 改为逐轴包围盒 |
| 4 | `released_on_table` 假阴性 | ⚠️ 仅优化器绕过，核心未改 |
| 5 | `place_t=0.7` 死区（非单调）| 未排查 |
| 6 | 并行编辑冲突（同仓库两处提交，代码被反复回退）| ⚠️ 需约定：改前先 pull + 刷缓冲区 |
| 7 | R1 资产曾丢失（`/tmp` 被清；`Ego-Video-to-SIM/libs/galaxea_sim` 是残缺副本，**缺全部 `left_arm_*` 与 `*_collision.STL`**）| ✅ 已修 |

**R1 资产修复：**
```bash
/cto_studio/linzhengan/3d_ws/assets_galaxea/GalaxeaManipSim/galaxea_sim   # 完整资产(172 文件, 324MB, 来自官方仓库)
/tmp/GalaxeaManipSim/galaxea_sim  ->  上面这个路径
```
官方版与 Ego 版 `robot.urdf` **文本完全一致**，Ego 那份只是缺 mesh 二进制。

---

## 7. 输入 / 输出速查

**输入**

| 文件 | 说明 |
|---|---|
| `traj_data_min/ras/7_vggt_omega/final_scene.glb` | 场景重建（9 个 geometry）|
| `traj_data_min/hawor/7a/reconstruction/mano_ras_reconstruction_0_113.npz` | 左手 mano 轨迹（113 帧）|
| `.../extrinsics/{0..112}.txt` | 逐帧 w2c（供 FPV）|
| `.../intrinsic.txt` | 内参（算 fovy）|
| **`3d_ws/7.mp4`** | **原始 ego 视频**，1280×720 / 30fps / 3.77s / **113 帧** |

**输出**

```
demo_output/  robotwin_r1_duck_baseline.gif/.mp4        默认基座 [0.20,-0.42]
              robotwin_r1_duck_traj_optimized.gif/.mp4  慢放优化版
              robotwin_r1_duck_agentic_new.gif/.mp4     agentic 基座 [0.12,-0.40]
              mano_vs_r1_trajectory.png                 绿=mano参考 蓝=R1实际
scripts/      agentic_place_best.json                    VLM 基座定位报告
              agentic_traj_best.json                     VLM 轨迹复核报告
              agentic_replay_best.json                   重放对比报告
              agentic_replay_frames/r0_*.png             sim FPV | 原视频 并排 + 俯视图
              agentic_optimize_best.json / _cache.json   数值搜索报告 / 评测缓存
```

**脚本**

| 脚本 | 作用 | VLM |
|---|---|---|
| `robotwin_r1_duck_grasp.py` | 核心：场景+IK+物理+渲染 | — |
| `robotwin_r1_duck_dataset.py` | RoboTwin 格式 hdf5 | — |
| `robotwin_r1_duck_autotune.py` | 物理判据随机重搜 | — |
| `scan_base.py` | 基座左右平移扫描 | — |
| `agentic_place.py` | 基座定位闭环 | ✅ 已验证 |
| `agentic_traj.py` | 轨迹平滑复核 | ✅ 已验证 |
| `agentic_replay.py` | 仿真 FPV ↔ 真实视频并排复核 | ⚠️ 未验证 |
| `agentic_optimize.py` | 未知参数数值搜索 | ⚠️ 未验证 |
