# R1 抓取粉鸭：real-to-sim 完整实现

> 目标：把一段**真实第一人称（ego）人手抓取视频**（`final_scene.glb` 场景 + `mano_ras_reconstruction` 手部轨迹）
> 复现为 **Galaxea R1 在 RoboTwin(SAPIEN) 里的物理抓取**，并生成可训练的数据。
>
> 核心脚本（均在 `scripts/`）：
> - [`robotwin_r1_duck_grasp.py`](../scripts/robotwin_r1_duck_grasp.py) — 场景搭建 + IK + 物理执行 + 多视角渲染（主脚本）
> - [`robotwin_r1_duck_dataset.py`](../scripts/robotwin_r1_duck_dataset.py) — 逐步记录 → RoboTwin 格式 hdf5
> - [`robotwin_r1_duck_autotune.py`](../scripts/robotwin_r1_duck_autotune.py) — 仿真闭环 critic（失败自动重搜参数）
> - [`scan_base.py`](../scripts/analysis/scan_base.py) — 简单左右平移基座扫描（默认基线）
> - [`agentic_place.py`](../scripts/agentic_place.py) — agentic real2sim：VLM 看图+数值自主定位基座
> - [`compress_duck.py`](../scripts/compress_duck.py)、[`compress_scene.py`](../scripts/compress_scene.py) — GLB 资产压缩

---

## 0. 实现总览

一条链路，四步：

```
真实 ego 视频 ──▶ {final_scene.glb 场景,  mano 手部轨迹 NPZ}
                        │
   ① 资产压缩    GLB(顶点色, SAPIEN 不读) → OBJ+MTL+贴图(减面 53.8x + 烘顶点色)
                        ▼
   ② 场景搭建    桌 + R1(左臂为工作臂) + 粉鸭(动态可抓) + 其余道具(纯视觉静态)
                        ▼
   ③ 轨迹迁移    掌心→指尖控制点标定 → 零相位平滑 → 三轴位置跟随 + 可行几何姿态
                  → 末端高位对中垂直插入 → 逐帧双向 IK → 平滑/限幅 → 抓取帧闭环精修
                        ▼
   ④ 物理执行    PD 驱动(1000/200) + 逐物理步重力/科氏补偿 + 夹爪摩擦1.0 + 时序开合
                  → 多视角渲染(含原始 FPV) + 逐步记录 → hdf5 数据 + 量化 verdict
```

**默认配置（当前）**：基座 `[0.20,-0.42]`（简单左右平移基线），左臂执行，
follow_max **62.4mm**、抬升 **11.62cm**、verifier **PASS**（详见 §6）。

**质量保障两层**：
- **仿真闭环 critic**（§7）：纯物理成功判据 + 失败自动重搜参数（物体位置/高度/夹持/时序/基座）。
- **agentic real2sim**（§7.5）：VLM 看渲染图 + 读数值，自主决定机器人基座位移（可解释）。

---

## 1. 任务定义

真实视频中：**左手**从高处下探、抓起桌面的粉色小鸭、抬起并搬运，最后放下。
本实现让 R1 用**左臂**夹爪复现同一段抓取动作，物理落点在 RoboTwin 桌面。

| 项 | 值 |
|---|---|
| 场景 | `traj_data_min/ras/7_vggt_omega/final_scene.glb` |
| 手部轨迹 | `traj_data_min/hawor/7a/reconstruction/mano_ras_reconstruction_0_113.npz`（`joints_ras_world_left`） |
| 被抓物 | GLB 中的 `geometry_4` = 粉色小鸭（toy_0） |
| 机器人 | Galaxea R1，工作臂 = **左臂** |
| 抓取帧 / 放置帧 | F48 闭合（≈F50 抓取）、F92 张开（≈F90 放置） |

---

## 2. 仿真链路（四步）

```
真实视频 ──▶ {final_scene.glb 场景, mano 手部轨迹 NPZ}
                    │
        ① GLB 资产压缩 (减面 + 顶点色烘贴图)
                    ▼
        ② RoboTwin/SAPIEN 搭场景 (桌 + R1 + 粉鸭 + 其余道具)
                    ▼
        ③ 手→夹爪 retargeting: 逐帧 IK (位置三轴跟随 + 可行几何姿态)
                    ▼
        ④ PD 物理执行 + 夹爪时序 + 量化/记录
```

### ① GLB 资产压缩
SAPIEN **不读 GLB 顶点色**，直接导入会渲染成白色。故：
- `compress_duck.py`：粉鸭网格 quadric 减面 + UV atlas + `bake_vertex_attr_textures` 把顶点色烘成 PNG（OBJ+MTL+贴图）。
- `compress_scene.py`：除地面 `geometry_0` 外的 8 个物体同样处理 → `/tmp/scene_assets/*.obj` + `scene_meta.npz`(name/center/extent)。

### ② 场景搭建
- 引擎 SAPIEN 3.0.0b1，`dt=1/250`，默认物理材质 static/dynamic=0.5、restitution=0。
- 桌子 `create_table` 桌面 z=0.74（1.2×0.7），背景墙。
- R1 用 URDF loader 载入，`fix_root_link=True`，根位姿 `p=[0,-0.50,0]`、朝向**面朝 +y**。
- 粉鸭：`add_multiple_convex_collisions_from_file` + `add_visual_from_file`，质量 0.04kg，linear_damping=0.5、angular_damping=5。
- **贴图显式加载（颜色正确性的关键）**：SAPIEN 的 `add_visual_from_file` **不会自动读取 OBJ 的 MTL/`map_Kd`**，
  直接导入会渲染成**白色**。故须显式 `RenderTexture2D(tex_png)` → `RenderMaterial().set_base_color_texture(...)` →
  `add_visual_from_file(..., material=mat)`（对齐 RoboTwin `envs/utils/create_actor.py` 用法；见 `_textured_render_material()`）。
  粉鸭/场景道具均按此加载烘好的 `*_tex.png`。
- **渲染色彩链路（颜色"发灰/变色"的两个根因，已修）**：
  1. **材质镜面高光**：`RenderMaterial` 默认偏镜面，点光源高光随视角漂移（物体"变色"）且整体冲淡。
     显式设**哑光** `metallic=0, roughness=0.85, specular=0.15` 后颜色稳定饱和。
  2. **光照不足 → 去饱和**：SAPIEN 中 `base_color`/贴图按**线性**解释、输出经 **sRGB 编码**
     （实测：纯色 `base_color=线性值, ambient=1.0` → 输出恰为 sRGB 目标色；贴图 `ambient=1.0` → 亦逼近目标）。
     漫反射面的受光 ≈ albedo×(ambient + Σ方向光·max(0,n·l))，故 **ambient 太低会把颜色压暗去饱和**。
     原 `ambient0.5+dir0.5` 实测物体受光仅 ≈0.8×albedo（粉鸭像素 (137,24,129)，比顶点色 (170,19,157) 暗 20%）。
- **光照稳定性（"同视角内忽明忽暗"的根因，已修）**：早期用 `ambient + 1 平行光 + 2 点光源`，
  **点光源的立方体阴影贴图随场景移动逐帧重算**，且点光在近墙上打出亮斑、被移动的手臂反复遮挡，
  造成"忽明忽暗"的闪烁观感。改为 **单主光（1 平行光，阴影）+ 高均匀环境光**后光照稳定、各视角一致：
  `ambient=0.90 + 平行光 0.40`（实测粉鸭像素 (170,28,159) ≈ 顶点色，dist 9.6，与三光源持平）。
- 其余 7 个道具：**纯视觉静态体**（`set_physx_body_type("static")` + 仅视觉几何），按“相对粉鸭的同系平移”`p_rb = duck_rb + (p_glb - duck_glb)` 摆放，复现外观但**不干扰抓取物理**。

### ③ 手 → 夹爪 retargeting（轨迹重规划核心）

**输入**：只有两样东西——① 一段原始人手轨迹（`joints_ras_world_left`，113 帧 × 21 关节点，
Z-up 米制，含逐帧有效位 `valid_left`）；② 一个抓取帧号（`CLOSE_F≈48`，由视频观察给定）。
**输出**：R1 左臂 6 关节的逐帧目标 `xs(N,6)`。

中间要做 **7 步重规划**（每一步都在解决一个具体问题）：

| 步 | 做什么 | 解决的问题 | 公式/实现 |
|---|---|---|---|
| S1 | 取**掌心中心** `palm` 与**手坐标系** `R_hand` | mano 给的是 21 个关节点，需要一个可随手腕运动的参考系 | `palm = mean(J[:,[0,5,9,13,17]])`；`R=[fwd, side, nrm]`，`fwd=J9−J0`（指向中指根），`side=J17−J5`（拇指根→小指根，正交化），`nrm=fwd×side` |
| S2 | **标定指尖控制点偏移** `off_hand` | mano 轨迹记录的是**掌心**，但真正接触物体的是**指尖**（掌心在鸭上方 ~20cm） | 在抓取帧用"物体在抓手坐标系内的固定偏移"：`off_hand = R_hand(k_g)ᵀ·(duck − palm(k_g))`，模长 ≈ 指长 |
| S3 | **逐帧重建控制点** `ctrl_glb` | 让偏移随手腕姿态带过去，得到每帧真正"贴住物体"的点 | `ctrl_glb(k) = palm(k) + R_hand(k)·off_hand` |
| S4 | **零相位平滑** | 原始 mano 重建逐帧有噪声（帧间抖动数 mm） | `smooth_traj(win=5, passes=2)`：对称 FIR（reflect 边界），**无相位滞后**、时序不变 |
| S5 | **位置映射到 RoboTwin** | 两套坐标系（RAS 世界系 vs RoboTwin 世界系）需对齐 | 二者同为 Z-up 米制，仅差平移：`target_pad = duck_settled + (ctrl_glb − duck_center_glb)`，**三轴全部跟随**（含 z 高度） |
| S6 | **姿态规划（真实抓取姿态）** | 旧版强制夹爪垂直下探，而**人手实测是斜着捏上去的**（接近轴偏垂直 41°），导致抓取位姿与示范不符 | 从抓取帧取**真实姿态**（`grasp_orient="data"`）：接近轴 = 抓取帧 `wrist → 最近接触指尖` 方向；开合轴 = 拇指尖−食指尖（对立轴，对接近轴正交化）。**整段恒定**，不做阶段特例 |
| S7 | **插入段重规划（对中 + 沿接近轴下探）** | 宽夹爪沿人手斜切入路径会在对中前把 9cm 小鸭推走 ~7cm（人手手指仅 ~2cm 宽才能斜切入） | 在物体外 `d_hover=0.13m`（沿接近轴退避）处先**对中（悬停 3 帧）**，再**沿接近轴下探**到抓取点。这是**平行夹爪的几何适配**（非可达性），接近前/搬运段仍完全跟随人手 |

> **设计原则：跟随是一套统一逻辑，不可达时交给 agent 调「基座」——不为个例写阶段特例。**
> 姿态与位置都直接来自人手数据、**整段恒定**（`grasp_carry_blend=0`）。若统一跟随在某场景不可达，
> 调整的是**唯一自由量 `base_xy`**（单臂工作空间覆盖搬运高点），由 agent 搜索：
>
> **可达性实测（关键）**：数据姿态（41°）**并非物理不可达**，只是默认基座 `[0.20,-0.42]` 当初是为
> 旧的"垂直"姿态调的。对数据姿态统一跟随，扫描基座：
> - `base=[0.20,-0.42]`（旧默认）→ `follow_max=121.7mm` **FAIL**
> - `base=[0.12,-0.42]`（agent 搜出）→ `follow_max=80.1mm` **PASS**
> - `base=[0.28,-0.42]` → `follow_max=142.4mm` FAIL
>
> 故新默认 `base_xy=[0.12,-0.42]`，统一跟随即 PASS——**无需任何"搬运段放松"之类的手工特例**。
> （曾试过"抓取后过渡回垂直"的 `grasp_carry_blend=6`：`follow_max=55.3mm`，但那属于个例特例，已弃用为
> 可选参数、默认关闭。）
>
> 相关参数：`grasp_orient`(data/vertical)、`grasp_tilt_max`、`grasp_fin`(data/narrow)、
> `grasp_carry_blend`(默认 0=整段恒定)。

> 关键理念：**不是**把整条人手轨迹直接喂给机械臂，而是"**跟随能够跟随的部分（接近 + 抬起搬运），
> 只重写无法跟随的部分（姿态 + 插入）**"。这样既保留了真实人手运动的自然性，又满足平行夹爪的物理约束。

### ④ IK 求解与物理执行

**把笛卡尔目标（位置 + 接近轴 + 开合轴）变成关节角**，再做物理落地：

- **逐帧 IK（双向传播）**：以抓取帧为种子（此刻可达），向**前后两侧**逐帧求解，
  每帧以上一帧解为热启动。— 解决"6-DoF 冗余臂独立求解会跳到不可达分支"的问题。
  - 代价函数：`3000·‖p−p_target‖² + 2·(1−a·app_dir) + 1·(1−|f·fin_dir|) + reg·‖x−x_seed‖²`
    （位置权重大；后两项对齐接近轴/开合轴；末项是连续性正则，让解待在上一帧邻域）。
  - 优化器：**显式数值梯度下降（步长 1e-4）**，16 个随机种子取最优。
    —— **不能用 scipy L-BFGS-B**：它默认梯度步长 1e-8 低于 SAPIEN `set_qpos`+FK 的浮点精度，
    梯度恒为 0，优化器立即退出。
- **IK 发散保护**：`solve_ik` 返回 `cost>1.0`（位置误差 >1.6cm，即解被顶到限位角）时**保持上一帧解**。
  —— 防止个别不可达帧（如搬运至最高点肩关节顶死）污染整条轨迹（平滑后仍会扩散传播）。
- **关节平滑 + 运动学限幅**（顺序执行）：`smooth_traj(win=7, passes=1)` 去数值抖动 →
  `rate_limit_traj()` 施加**速度/加速度/jerk 三级上限** → 裁剪限位。
  限幅器采用**级联稳定设计**（速度链式限幅到不动点 + 差分级联重建 + 漂移守护）——
  早期把多阶约束交织 fwd/bwd 迭代会**互相泵送能量发散**（合成测试把 0.5 推到 201），已废弃。
- **抓取帧闭环精修**：在**物理里**用 pad 位置雅可比（阻尼最小二乘）迭代 3 次，
  把真实 pad 压到目标（误差 <3mm）。期间临时把粉鸭移到安全高度（`+0.6m`），避免精修扫过的路径顶飞；
  精修后再把粉鸭放回并重新稳定。
- **PD 驱动 + 重力/科氏补偿**：`stiffness=1000, damping=200`（由 4000/400 降刚度，动作更柔顺）；
  **每个物理步先** `compute_passive_force(gravity=True, coriolis_and_centrifugal=True)` + `set_qf()` **再** `scene.step()`
  （见 `step_sim()`），重力下垂由补偿项抵消（对齐 RoboTwin `BimanualManipulationEnv` 做法）。
  控制频率 10Hz（每控制步 25 个物理步，dt=1/250）。
- **夹爪高摩擦**：手指 link 与物体接触面**两侧**均设 `friction=1.0`
  （PhysX 接触摩擦取两接触面平均，仅设一侧会减半）。
- **夹爪时序**：F48 前张开(`grip_open_q=0.045`，内距 11.69cm) → F48~F92 闭合(`grip_hold_q=0.0302`，
  内距≈8.4cm，对 9cm 鸭挤压 0.6cm 夹紧) → F92 快速张开释放。

### ③④ 的可选增强：时间重定时（`time_scale`）

若希望运动**更慢更平滑**（产出更高质量示范数据），可在③之后对参考轨迹重采样到更密帧
（`time_scale>1`，等价"视频慢放"），逐控制步增量随之减小。详见 §7.7。

---

## 3. 关键参数表

| 类别 | 参数 | 值 | 说明 |
|---|---|---|---|
| 基座 | `R1_BASE_P` | `[0.20,-0.42,0]` | 底座位置（**简单左右平移基线**，见 §7.6；agentic 微调见 §7.5） |
| | `R1_BASE_Q` | `[0.707,0,0,0.707]` | 面朝 +y（绕 z 90°） |
| 工作臂(左) | `R1_LEFT_START` | `[1.5, 1.951, -1.081, 0.444, -0.171, -0.198]` | 右臂镜像 `[−r1,r2,r3,−r4,−r5,−r6]` |
| | `IK_LIMITS` | `[±2.88, 0~3.23, −3.32~0, ±2.88, ±1.66, ±2.88]` | 与 URDF 一致 |
| 夹爪几何 | `PAD_FWD` | `0.0369 m` | gripper_link→pad 中心，沿局部 +x |
| | 接近轴 / 开合轴 | 局部 +x / 局部 ±y | 实测 |
| | `GRIP_OPEN_Q` | `0.045` | 内距 11.69cm |
| | `GRIP_HOLD_Q` | `0.0302` | 夹 9cm 鸭，内距≈8.4cm（挤压 0.6cm） |
| | 夹爪摩擦 | `friction = 1.0` | 手指 link + 物体接触面两侧同设 |
| 驱动 | `ARM_STIFF/DAMP` | `1000 / 200` | PD 增益（配合逐物理步重力+科氏补偿，柔顺无下垂） |
| | 重力补偿 | `compute_passive_force(gravity=True, coriolis_and_centrifugal=True)` + `set_qf` | 每物理步执行（`step_sim()`） |
| | 限幅平滑 | `max_qvel/max_qacc/max_qjerk` = `0.12/0.04/0.015` | rad/控制步，`rate_limit_traj()` 三级链式限幅 |
| | `CTRL_STEPS` / `CTRL_FREQ` | `25 / 10 Hz` | 10Hz 控制 |
| 场景 | `TABLE_Z` | `0.74 m` | 桌面高度 |
| | `DUCK_RB_XY` | `[0,-0.18]` | 粉鸭桌面 xy |
| | 粉鸭质量 | `0.04 kg` | damping 0.5 / 5.0 |
| 时序 | `WIN` | `(18,108)` | 含接近段 + 抬起搬运段 |
| | `CLOSE_F` / `OPEN_F` | `48 / 92` | 抓取 / 放置帧 |
| | `d_hover` | `0.13 m` | 高位对中悬停高度 |
| 平滑 | ctrl / joint | `win5×2` / `win7×1` | 零相位滑动平均 |
| 慢放/重定时 | `time_scale` | `1.0`（默认，>1 慢放） | 参考轨迹重采样到更密帧，逐控制步增量更小、更平滑（见 §7.7） |

---

## 4. 左臂切换说明

真实视频是**左手**操作，故工作臂设为左臂。左臂与右臂**互为关于矢状面 y=0 的镜像**：

- 关节限位完全一致；起始位姿由右臂镜像：`left = [−r1, r2, r3, −r4, −r5, −r6]`。
- 夹爪局部系约定一致（接近轴 +x、开合轴 ±y），故 retargeting 几何逻辑无需改。
- 代码用 `ARM="left"` 与 `ARM_JOINTS/GRIP_LINK/GRIP_FINGERS` 常量统一命名，右臂设为**收起位** `R1_RIGHT_PARK`。
- 数据生成器同步：动作臂 = 左臂（`action/left_*`），右臂为静止臂（指令=状态）。

---

## 5. 相机

视频渲染 4 视角（2×2 拼接）：

| 位置 | 名称 | 说明 |
|---|---|---|
| 上排 1 | `r1_front` | 正面第三人称（近景） |
| 上排 2 | `r1_side` | 侧面（近景） |
| 下排 1 | `r1_fpv` | **原始 FPV：复现真实 ego 相机轨迹**（见下） |
| 下排 2 | `r1_chest` | **胸部 ego 视角**（躯干前上方，面朝 +y 俯视工作区）|

### FPV 链路（复现真实相机朝向视角）
```
ras extrinsics/{f}.txt (逐帧 w2c, 世界系 = joints_ras_world 系)
   → 相机中心 C = −Rᵀt, 视线 = R 第三行, up = −R 第二行 (直接取用, 无需 Kabsch)
   → 以目标物为锚纯平移映射到 RoboTwin: Cp = duck_rb + (C − duck_glb)
   → 沿视线前移 FPV_FWD=0.25m (真实相机在脸前方; 否则 R1 大头部挡住画面)
   → OpenCV→SAPIEN 轴转换: 视线=+z_opencv→+x_sapien, up=−y_opencv→+z_sapien
   → 逐帧 fpv_cam.entity.set_pose() (渲染与物理解耦)
```
- **约定定勘（真值投影验证）**：extrinsics 世界系与 `joints_ras_world` 逐帧回投残差 **0.0mm**，
  二者完全同系，直接取用；早期版本把 Kabsch 平均旋转（相机系→世界系）又乘在世界系朝向上
  属转两次，导致视轴偏 ~50°，已修正。
- 内参：`intrinsic.txt`（fx=284.6, fy=286.6, cx=344, cy=192），fovy = 2·atan(cy/fy) ≈ 67.4°。
- 自检打印：相机位置、距目标物距离（应 ~0.4m 量级，含眼前偏移）、视线·到物点积（应 ~0.8+）。

数据生成器另有 3 路：`cam_head`、`cam_third_view`、`cam_left_wrist`（跟随左夹爪）。

---

## 6. 量化结果（默认 = 简单平移基线版本）

默认基座 `[0.20,-0.42]`（由 `scan_base.py` 左右平移扫描得到，见 §7.6）的完整运行：

| 指标 | 值 | 变化 |
|---|---|---|
| 抓取后跟随段位置误差 max | **62.4 mm** | 原冻结版 max 230mm → 完整跟随 |
| 粉鸭抬升(max) | **11.62 cm** | |
| pad↔鸭 滑移(闭合帧) | **2.09 cm** | 高摩擦材质生效 |
| 抓取前位移(未撞飞) | 1.02 cm | |
| verifier | **PASS**（5 判据全过） | |

> 修复前（限幅器早期实现发散 + 基座默认 [0,-0.50]）曾 FAIL（抬升 0.10cm、滑移 95cm）；
> 仅修限幅器 + IK 保护后 PASS 但后段 IK 顶限位冻结（follow_max 230mm）；
> **简单左右平移基座**到 `[0.20,-0.42]` 即消除冻结，follow_max 降到 62.4mm。

### 6.5 三项物理修复：落地状态 —— **均已解决并验证**

| 问题 | 是否解决 | 做法 | 验证证据 |
|---|---|---|---|
| **重力补偿**（替代高刚度） | ✅ 已解决 | `step_sim()`：**每个物理步**先 `compute_passive_force(gravity=True, coriolis_and_centrifugal=True)` + `set_qf()` 再 `scene.step()`；PD 刚度得以从 4000/400 **降到 1000/200**，动作柔顺 | 抓取位重力下垂由补偿项抵消（不再靠高刚度硬扛）；抬升 11.62cm、滑移 2.09cm、verifier PASS |
| **运动学平滑** | ✅ 已解决 | **三层**：① 控制点零相位平滑 `smooth_traj(win5×2)`；② 关节零相位平滑 `smooth_traj(win7×1)`；③ `rate_limit_traj()` 速度/加速度/jerk 三级限幅（级联稳定设计） | 关节 max\|Δq\|=6.875°、rms\|jerk\|=0.0148（基线）；纯跟随段误差 9.8mm；早期发散版曾被推到限位角 [2.88,3.18,…]，现完全消除 |
| **夹爪摩擦材质** | ✅ 已解决 | 手指 link（`physx_material`）+ 物体侧（`add_multiple_convex_collisions_from_file(material=...)`）**两侧**同设 `friction=1.0` | 夹持滑移从早期 23.6cm（摩擦不足）降到 2.09cm |

> **平滑还能更好**：以上是"实时（`time_scale=1.0`）"下的结果。若允许慢放，
> agentic 轨迹优化（§7.7）可把 rms\|jerk\| 再降 53%、末端逐帧步长降 57%，且跟随误差**反而减半**。

---

## 7. 仿真闭环 critic（鲁棒性自愈）— agent 的实际使用位置

> 本管线中 agent 的实际使用位置就是这里的**仿真闭环 verifier**（`autotune`）：
> 成功判据纯物理、无需人工标注；换物体/换轨迹时的参数整定由 critic 自动完成。
> 渲染（grasp）与数据生成（dataset）都消费 critic 产出的配置。

借鉴 Agentic Real2Sim 的 *simulator-in-the-loop* 优化与 DexAgent 的 *verifier*：
把"每次换物体/换轨迹都要人工调参"变成自动。

**成功判据 `verify_grasp()`**（纯物理轨迹，无需人工）：

| 判据 | 含义 | 阈值 |
|---|---|---|
| `no_knock_before_grasp` | 抓取前未把物体打飞 | 位移 < 4cm |
| `lifted` | 真的抬起 | 抬升 > 5cm |
| `hold_integrity` | 夹持期间未滑脱 | pad↔物 滑移 < 7cm |
| `released_on_table` | 释放后落回桌面 | 末态 z ≤ 桌面+6cm |

**自动重搜 `scripts/legacy_examples/vlm/robotwin_r1_duck_autotune.py`**（已随管线打包进 Real2SimGripper 仓库）：
1. 先用默认参数跑一次；若 PASS 直接结束。
2. 若 FAIL，在有界参数空间随机搜索：`duck_rb_xy ±3cm`、`d_hover`、`grip_hold_q(0.022~0.034)`、`close_f`、`open_f`；
   打分 = 通过(1000) + 抬升×100 − 滑移×100 − 抓前位移×200。
3. 保留最优配置 → `autotune_best_params.json`，可回灌 grasp/dataset。

`build_episode(params=...)` 支持覆盖 `PARAM_DEFAULTS` 中任一项，是重搜的接口。

**端到端验证**：把默认 `grip_hold_q` 改成 0.05（完全张开、夹不住）→ 默认 trial **FAIL**（滑移 23.6cm）
→ 自动重搜 trial 1 找到 `grip_hold_q=0.034` → **PASS**（抬升 12.0cm、滑移 0.70cm）。

```bash
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python \
    /cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts/robotwin_r1_duck_autotune.py --trials 8
```

### 7.5 agentic real2sim：VLM 驱动的机器人基座定位

随机搜索（autotune）解决"抓不住"，但**跟随后段 IK 冻结（不可达）**需要的是"把机器人摆对位置"——
这属于场景布置决策，用**视觉推理**更合适。`agentic_place.py` 复现 Agentic Real2Sim 的
*渲染 → 视觉推理 → 调场景 → 再渲染* 闭环：

```
1) 用当前 base_xy 跑一次 episode (不渲染) → verifier 判定 follow_integrity
2) 若 FAIL: 渲染失败帧的「左前 3/4 视角 + 俯视」两张图
3) 连同数值 (基座位姿/目标点/当前点/误差/可达范围) 交给本地 VLM
   (Qwen3.8-27B, OpenAI 兼容端点 http://127.0.0.1:18000/v1)
4) VLM 看图+读数值 → 输出 {dx, dy, reason} 基座位移建议
5) 施加位移, 回到 1) 迭代, 直到 PASS 或到最大轮数
6) 输出最优 base_xy → JSON, 回灌 grasp/dataset
```

**关键工程点**：
- VLM 必须**同时**看到图像与数值：数值给出坐标/可达范围/目标点，图像给出"哪条臂在动、卡在哪"。
- 渲染视角必须对准**工作臂(左)**：早期用机器人 +x 侧正视相机，画面主体成了非工作臂(右)，
  误导 VLM；改为机器人**左前方(-x,-y)** 3/4 视角后，左臂成为画面主体。
- 零位移探索：VLM 若判定"不动"会陷入停滞，此时施加默认前移跳出局部解。

**端到端结果**（本地 Qwen3.8-27B）：
| 轮次 | base_xy | follow_max | 说明 |
|---|---|---|---|
| 0 | [0.00, -0.50] | 230 mm | 默认位, FAIL |
| 1 | [0.00, -0.42] | 228 mm | VLM: 前移靠桌, 几乎无改善 |
| 2 | **[0.12, -0.42]** | **64.5 mm** | VLM: 目标点 x=0.221 偏臂右侧, 基座 +x 平移 → **PASS** |

VLM 的决策理由（原文）：*"The failing target is at x=0.221, which is near the upper limit of the
reachable x-range... Moving the base +x shifts the workspace to cover the target."*

> 对比：随机搜索（autotune）找到 [0.075, -0.426] → follow_max 89mm；
> **agentic（VLM）**找到 [0.12, -0.42] → follow_max **64.5mm**，且决策可解释（给出理由）。

```bash
# 需先起本地 VLM 服务 (opentouch 环境, 支持 Qwen3.8-27B 架构):
CUDA_VISIBLE_DEVICES=2,5,6,7 ~/miniconda3/envs/opentouch/bin/python \
    /cto_studio/linzhengan/3d_ws/qwen_test/openai_server.py --port 18000 &
# 再跑 agentic 闭环:
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python \
    /cto_studio/linzhengan/3d_ws/_scratch/agentic_place.py --rounds 6
```

### 7.6 简单平移基线（先于 agent 的最简解）

结论先行：**不需要 agent，也不必改轨迹——只把基座沿 +x 左右平移，就能让左臂工作空间
覆盖人手搬运高点、消除后段 IK 顶限位冻结。** 这是默认解；agent（§7.5）仅作可选的微调层。

`scan_base.py` 固定前后 `y=-0.42`，在左右 `x` 上网格扫描（各跑一次 build_episode）：

| base_x | follow_max | 结果 |
|---|---|---|
| −0.20 | 351.5 mm | FAIL（冻结） |
| −0.10 | 233.7 mm | FAIL |
| 0.00 | 227.9 mm | FAIL |
| **0.10** | **74.3 mm** | **PASS** |
| **0.20** | **62.4 mm** | **PASS（采用为默认）** |
| 0.30 | 127.9 mm | FAIL |

- 存在**左右甜区 x≈0.1~0.2**：偏左够不到搬运高点（顶限位冻结），偏右又回到手臂伸展极限。
- 机理：人手搬运高点在桌面系偏 +x，左臂基座右移后其工作空间中心随之覆盖该点；
  与"前移靠桌"无关（y 从 −0.50→−0.42 几乎无改善，见 §7.5 轮次 1）。
- 产物：`demo_output/robotwin_r1_duck_baseline.gif`（4 视角，完整跟随）。

```bash
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python scripts/analysis/scan_base.py
```

---

## 7.7 agentic 轨迹平滑优化（agent 的第二阶段用途）

第二阶段目标：**在保持抓取 PASS + 跟随保真的前提下，让机械臂运动更平滑**（产出更好的示范数据）。
核心手段是 **慢放/重定时（`time_scale`）**：把人手参考轨迹重采样到更密的控制帧，等价于"视频慢放"，
逐控制步的关节/末端增量随之减小，PD 驱动跟得更准、更顺。辅以平滑窗口与运动学限幅的联合寻优。

`agentic_traj.py` 复现同一套 *跑 → 看指标 → 调参 → 再跑* 闭环：

```
1) 跑默认参数基线 → 记录平滑度(rms|jerk|/max|Δq|/末端步长) + verdict
2) 扫描 time_scale (慢放倍率), 再在最优倍率上精修 平滑窗/限幅
   择优: 归一化平滑度代价最小, 约束 = PASS 且 follow_max ≤ 基线×1.15
3) 生成「基线 vs 最优」关节速度 / 末端步长对比图
4) 交本地 VLM (Qwen3.8-27B) 对照图像+数值复核: 是否更平滑、是否需更大慢放 (给出理由)
5) 输出最优参数 → agentic_traj_best.json, 回灌 grasp/dataset
```

**优化结果（真实运行，本地 Qwen3.8-27B 复核）**：

| 配置 | 帧数 | follow_max | max\|Δq\| | rms\|jerk\| | 末端步长 | PASS |
|---|---|---|---|---|---|---|
| baseline (ts=1.0) | 90 | 62.4 mm | 6.875° | 0.0148 | 30.4 mm | ✓ |
| ts=1.5 | 135 | 40.3 mm | 6.461° | 0.0098 | 23.2 mm | ✓ |
| ts=2.0 | 179 | 31.3 mm | 6.067° | 0.0084 | 18.7 mm | ✓ |
| ts=3.0 | 268 | 31.2 mm | 6.053° | 0.0069 | 13.0 mm | ✓ |
| **ts=3.0 + 紧限幅（最优）** | 268 | **32.9 mm** | **4.584°** | **0.0059** | **12.9 mm** | ✓ |

- **慢放单调改善**：`time_scale` 1.0→3.0 使 rms\|jerk\| 降 53%、末端逐帧步长降 57%，
  且跟随误差 **follow_max 62.4→31.2mm（降 50%）**——慢放后 PD 驱动有更多时间跟上，反而更准。
- **叠加更紧限幅**（`max_qvel/qacc/qjerk = 0.08/0.03/0.006`）后 `max|Δq|` 降到 4.584°，
  为综合最优（cost=1.190，归一化平滑度代价，基线=1.0）。
- **VLM 复核**（原文）：*"Optimized profile cuts rms_jerk ~60% and halves peak joint/EE steps
  with no residual spikes, so current retiming is sufficient."* → `smoother=true, need_more_slow=false`。
- 最优配置写入 `scripts/agentic_traj_best.json`；对比图 `scripts/agentic_traj_frames/smooth_compare.png`；
  产物 `demo_output/robotwin_r1_duck_traj_optimized.gif`（慢放 3× 完整跟随）。

```bash
# 先起本地 VLM 服务 (可选, 无则加 --no-vlm):
CUDA_VISIBLE_DEVICES=2,5,6,7 ~/miniconda3/envs/opentouch/bin/python qwen_test/openai_server.py --port 18000 &
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python scripts/legacy_examples/vlm/agentic_traj.py
```

---

## 8. 复现方式

> 本管线已独立打包为仓库 **`3d_ws/Real2SimGripper/`**（含 README/docs/scripts/envs 依赖），
> 并作为子模块挂入 [Ego-Video-to-SIM](https://github.com/ananansmall/Ego-Video-to-SIM)。

```bash
cd /cto_studio/linzhengan/3d_ws/RoboTwin
# 视频 (4 视角 2×2: 正面|侧面 / FPV|胸部)
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python scripts/compat/robotwin_r1_duck_grasp.py
# 数据 (hdf5)
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python scripts/legacy_examples/vlm/robotwin_r1_duck_dataset.py
# 鲁棒性自愈 (失败自动重搜)
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robotwin_curobo/bin/python \
    /cto_studio/linzhengan/3d_ws/Real2SimGripper/scripts/robotwin_r1_duck_autotune.py --trials 8
```

输出：
- `demo_output/robotwin_r1_duck_baseline.gif`、`.mp4`（**默认基座 [0.20,-0.42]，4 视角完整跟随**）
- `demo_output/robotwin_r1_duck_grasp.gif`、`.mp4`（4 视角：正面|侧面 / FPV|胸部）
- `demo_output/robotwin_r1_duck_agentic.gif`、`.mp4`（agentic 最优基座 `[0.12,-0.42]`）
- `demo_output/mano_vs_r1_trajectory.png`（绿=mano 参考，蓝=R1 实际）
- `demo_output/robotwin_r1_duck_episode0.hdf5`（RoboTwin 格式）

> **版本备份**：切左臂 + chest + 平滑的可用版本已备份至
> `3d_ws/_scratch/backup_leftarm_20261013/`（grasp / dataset / 本文档）。

---

## 9. 已知边界与扩展计划

### 9.1 关节限位（"最后一帧没有达到"的根因与解决）
- 现象（初始默认基座 `[0,-0.50]`）：轨迹后段（F74 后搬运至高点）末端跟踪误差骤增（max ~230mm），pad 冻结而 mano 参考继续抬升。
- 根因：**左臂肩关节 j2 顶死 URDF 上限 3.2289 rad**——搬运至高点时末端目标超出左臂可达空间，
  IK 解到限位角；IK 发散保护（cost>1.0）生效后冻结在最后可达位形。
- **解决（最简）**：把基座沿 **+x 左右平移**（`scan_base.py` 扫描出左右甜区 x≈0.1~0.2），
  左臂工作空间即覆盖搬运高点，**后段完整跟随**。
- 具体取值随姿态口径而变：旧"垂直"姿态下 `[0.20,-0.42]` → follow_max **62.4mm**；
  数据姿态统一跟随下 `[0.12,-0.42]` → follow_max **80.1mm PASS**（见 §2 S6 可达性实测）。
- **agentic real2sim（§7.5）** 让 VLM 自主搜索该基座（搜出的 `[0.12,-0.42]` 正与上一致）。

### 9.2 JSON 任务输入扩展（计划中）
后续将支持 JSON 描述任务并由管线自动输出生成：
```json
{ "object": "<GLB 物体名>", "arm": "left|right|dual", "grasp_frame": 48, "release_frame": 92 }
```
- 被抓物体：按 GLB 几何名自动提取网格 → `compress_duck.py` 同款压缩链 → 动态替换目标物。
- 臂选择：`R1_LEFT_START`/镜像右臂起始位 + `ARM` 常量已有双臂对称约定，双手臂为新增扩展点。
- 抓取/释放帧：已参数化（`CLOSE_F`/`OPEN_F`，且 autotune 可搜索）。
- 夹爪其他任务变体（推/拉/翻转等）可由 agent 在 `build_episode(params=...)` 接口上扩展。

### 9.3 桌面物体与场景复用（"固定摆放吗？"）
- **桌面摆设不是硬编码**：`compress_scene.py` 遍历 `final_scene.glb` 的**全部几何**（仅跳过地面 `geometry_0`），
  逐个减面 + 烘贴图导出 OBJ，并把每个物体的 RAS 世界中心/尺寸记入 `scene_meta.npz`；
  管线按"相对粉鸭的同系平移" `p_rb = duck_rb + (p_glb − duck_glb)` 复现所有道具。
  → **换一张场景 GLB，只要改 `GLB` 路径重跑即可，桌面摆设随数据自动变化**。
- **被抓物目前是硬编码**（`DUCK_GEOM="geometry_4"`）：粉鸭单独走 `compress_duck.py` 生成可抓动态体。
  换被抓物需手改 `DUCK_GEOM` + 锚点（§9.2 JSON 输入是计划项）。
- **区域提取**：若只关心桌面区域，可按 `scene_meta` 的 `center/extent` 过滤（如保留 z 介于桌面附近的物体）。

### 9.4 移动数据集 / mobile manipulator（带移动底盘）
关键事实（实测 + 模型约束）：
- **R1 sim 模型无驱动底盘**：URDF 中 `wheel_motor_joint*` / `steer_motor_joint*` 均为 `type="fixed"`，
  底盘根 `base_link` 由 `robot.set_root_pose()` 直接给定 → **底盘运动只能运动学回放**（逐帧设根位姿），
  无轮地接触动力学（对生成示范数据可接受）。
- **ego 相机 extrinsics 已编码相机运动**：`C(t)=−Rᵀt` 即相机世界轨迹。本 clip 实测相机仅移动
  **0.197m**（净位移 0.083m、高度变 0.02m）→ 近似静止，故当前"静态基座 + 最优摆位"即可。

处理方案（按数据移动幅度分档）：
| 场景 | 做法 |
|---|---|
| 相机近静止（本 clip） | 现状：静态基座 + `scan_base`/agentic 选最优摆位 |
| 底盘平缓移动 | 由 `C(t)` 水平投影得**基座 SE2 轨迹** `(x,y,θ)`（去头颈偏移）→ 逐控制步 `set_root_pose`；臂 IK 仍按世界系目标求解（`solve_ik` 用当前 qpos+FK，基座动了照样成立）；基座轨迹需平滑（extrinsics 有噪声） |
| 需要动态一致性 | 全身协调（底盘规划 + 臂局部操作解耦）；或反向把**场景相对固定机器人动画**（仅可视化，物理不真实） |

> 待办：`build_episode` 增加 `base_traj`（`(N,3)` 世界系底盘轨迹）参数，在控制步内 `set_root_pose`
> 回放；`region` 过滤；`DUCK_GEOM`/锚点参数化以支持换物体。
