# 12 · EF3R → AGILE 物理链（456483158 视频三段式）

> **⚠ 2026-11-02 更新——物理抓取两根因修复 + 机制分级收尾** (§7.7)：
> ① 逃逸根因确诊为**指驱动无力上限** (`force_limit` 恒力夹持, 门控参数)；
> ② 搬运中段 F287 的 151° **IK 分支翻转**由 `arm_beam` 多分支搜索消除；
> ③ 剩余失败是圆瓶在平行爪内的**运动学蠕滑** (形态学差距, 参数不可修)。
> 另: 456 抬升基线 219→120mm 系 d4a07c5 高度修正重排接触抽签 (stash 实验
> 定位), 非抓取代码回退。

> **⚠ 2026-10-31 更新——生产线已切换为 EF3R 快路径** (`scripts/legacy_examples/ef3r/ef3r_dataset.sh`,
> **1.7 分钟/条**)：只用 EgoFound3R 自身输出 + pick/place 少帧接触校准
> (`ef3r_fewframe.py`, 2s: 接触概率选抓取帧/人手握宽/物体在手偏移)，AGILE 的
> 1.5-2h 优化降级为**可选精修**。快路径质量见 B 阶段泛化 (EF3R 直连 259mm
> 抬升/精准落桌)。本文件其余部分保留 AGILE 链的完整记录。

> 2026-10-29 会话新增。在 docs/11 的 EF3R 直连链（`ef3r456`）之上，引入 AGILE
> （aim-uofa/AGILE, 视频驱动手-物交互物理优化）作为手部轨迹的**物理化中间层**：
> EF3R 负责世界系/点云/交互物体判断，AGILE 负责把手-物交互优化到物理一致，
> Real2SimGripper 消费物理化后的 MANO 轨迹做重定向与跟随抓取。
> 同日追加 **重力/尺度/坐标系对齐模块** (`scripts/compat/gravity_align.py`) —— 见 §7，
> 这是本链路各类"放置失败/台面倾斜/跨链旋转异常"的总根因修复。

---

## 7. 重力/尺度/坐标系对齐（gravity_align.py, 2026-10-29 深夜追加）

### 7.1 根因（用户判断"重力没有预测、尺度和坐标系不对"——量化证实）

EF3R `meta.json` 声称世界 y-up，但 456483158 导出数据的真实竖直方向是
**g_ef=[-0.015, 0.409, 0.913]（≈+z），与 +y 夹角 65.9°**。三重独立证据:
  ① 物体支撑壳层: 物体中心下方 0.5~9cm 的场景点局部法向与 g_ef 夹角
     **1.85°/2.30°**（PICK/RELEASED 两区; 沿 +y 计算则 65°+）;
  ② 场景云高度分布: 沿 g_ef 在 0.45m 处出现桌面尖峰（沿 +y 完全抹开）;
  ③ 静止物体最小惯性轴 ≈ +z。
旧链路把 +y 当竖直 → **整个仿真世界带着 ~66° 倾斜在跑**: 台面法向偏 69.8°、
放置落斜面、跨链对齐出现非物理的 18° 自由旋转。尺度侧: 两链 MANO 骨长探针
（腕→中指MCP, 姿态无关）EF3R 152.6mm vs AGILE 156.6mm（差 2.5%）。

### 7.2 模块（scripts/compat/gravity_align.py）

- **探针 B（首选, EF3R 内部）**: 场景云沿候选方向的高度直方图峰度最大化
  （水平桌面产生尖峰; 斐波那契球面 400 向粗搜 + 局部细化）。
- **探针 A（跨链交叉验证）**: AGILE/MoGe 深度点云在手部正下方 RANSAC 桌面 →
  相机系重力 → 经 EF3R c2w 映射到世界系。
- **择优**: 支撑壳层验证角最小者胜; 缓存 `<ef3r-dir>/gravity_align.npz`
  (g_ef / R_g / **M_sim = M_EF3R_TO_SIM @ R_g** / 验证角 / 方法)。
- **验证器**: `validate_gravity` —— 支撑壳层局部法向 vs 重力夹角, <5° 可信。
- M_sim 是**全链唯一轴变换**: `ef3r_to_targets`(手) / `agile_to_targets`(手) /
  `cb_large_range_sim`(物体+台面+场景云) 统一使用; 无 gravity 数据时回退旧 M
  （向后兼容, 旧片段行为不变）。

### 7.3 跨链相似对齐改为重力约束（agile_to_targets.py）

自由 Umeyama (s,R,t) 会把坐标系差拟合成非物理旋转（实测 R=18°, 使重力偏
21.8°）。改为: **R = 重力对齐 (n_cam→g_ef 最小旋转) + 1-DOF 偏航搜索**,
s/t 闭式解。实测: 偏航仅 -2.5°（物理自洽）, 残差 56.7mm vs 自由 55.9mm
（+0.8mm 换掉整个重力扭曲）。

### 7.4 仿真侧连锁修复（cb_large_range_sim.py）

- 接物桌重建: 旧 Delaunay 台面拟合自"错误 up 下的壳层"（PICK 台面法向偏
  69.8°）+ FPose 漂移的放置参考（偏离真实释放点 ~0.73m, 物体坠落直接错过台面）。
  重力对齐后改为**水平接物桌**: 高度 = 全程 pad 最低点 -6cm（手度量系; EF3R
  手部自标定与场景 VGGT 之间还有 ~95mm 竖直偏差, 场景测的桌高会让上臂/相机
  永久穿模 —— 实测 1231 帧接触）, 中心 = 释放点, 碰撞仅在 RELEASE 落物时启用
  （APPROACH/PICK/LIFT/PLACE/撤手全程臂不与桌接触; 撞击数据: 全程碰撞 phys
  6.3→443mm）。Delaunay 台面转纯视觉。
- 指标语义修复: HOLD 滑移的标签错位（`labels>=4` 实为 PLACE 段）改为
  HOLD=3; 新增落地指标（释放后 xy 滑移 + 末态 z vs 台面）。
- 放置偏差读法: `placed_off_mm` 以 FPose 参考点为基准, **含其自身漂移**
  （实测末端漂移 ~0.73m）; 真实放置质量看"落地滑移 12mm + 末态 z=台面+半厚"。

### 7.5 重力对齐前后对比（agile456, 300 帧, phys_only）

| 指标 | 对齐前 | 对齐后 |
|---|---|---|
| 物理 pos mean | 6.3mm | **7.1mm** |
| 抓取 | ✓ 185mm | **✓ 203mm** |
| HOLD 滑移（修正语义后） | — | **44mm** |
| 落地 | 落到地面 z=0.013 | **落在桌面 z=1.225 (台面 1.213), 滑移 12mm** |
| EF3R 链（同模块） | — | 物理 8.2mm（原 8.4, 持平） |

### 7.6 参数迭代结论（2026-10-31, 三轮实验）

- HOLD 内位置迁移 ~12mm: 3mm/4mm 名义咬合对比 (11.6 vs 12.7mm) + 指驱动刚度
  30000 —— 漂移由接触混沌主导 (臂抖动调制下物体在指面重定位), 咬合深度不是
  杠杆, 参数迭代收益递减。判据阈值 10mm 保持, 如实报近线。
- chairbottle IK 108mm 根因确诊: 任务手高跨度 1.82m (弯腰取瓶→高举) 超过 R1
  工作空间 1.64m (ws_z 0.58~2.22), WBC 在 277 帧饱和 300mm; base_range 2.5m
  不变 (钳位不是约束)。修复路径 = R1 躯干升降 (torso_joint1-4) 进 WBC (当前
  被驱动到 0, 9→11 DOF), 中等工作量, 已识别未实施。
- **chairbottle 物理抓取逃逸 (未解决, 机制已确诊)**: 交接后 1 帧物体沿指面
  下滑 55mm 从指尖甩出 (逐帧: 交接帧间隙 0.85mm/侧无力 → 自由下滑 → 滑出
  60mm 指面)。已排除: 咬合深度 (3/4/6mm 均逃逸)、base_range、交接判据形式
  (w_eff+1.5 / 跨度投影 / 触底回弹三版均失败——回弹在 1 帧内瞬发 1.4mm)。
  下一步调查线: 指关节 prismatic 驱动的实际闭合力/速度 (66N 驱动力下指爪仍
  以 0.3-0.7mm/帧 慢速闭合, 疑 SAPIEN drive API 对该关节的施加方式问题;
  探针已发现 get_dof() 对两指返回同一索引)。数据集侧 chairbottle 用 follow
  模式 (kinematic 搬运 ✓) 交付。
- **修复实验矩阵 (全部穷尽, 2026-10-31 收尾)**: 交接判据 ×4 (w_eff+1.5 /
  跨度投影 / 触底回弹 / 速度匹配) × 驱动 K/D ×3 (8000/400, 30000/1200,
  30000/150) × 咬合 ×4 (3/4/6mm, 轻触+0.25) × restOffset 0.5mm × 腕侧偏移
  15mm × 线性阻尼 12 × 求解器迭代 —— 逃逸在所有变体下复现 (1 帧内 24-144mm)。
  **结构性结论: 刚性接触 + 位置伺服指爪在该握持姿态下的固有限制**——手指
  压入物体触发弹射 (max_depenetration 1m/s)、零压入则正压力为零无法摩擦,
  二者不可兼得。修复需要力控指爪或软接触模型 (SAPIEN 特性级工作)。
- chairbottle 数据集交付形态: **follow 模式** (kinematic 搬运, 592 帧 GIF
  已提交), 物理抓取待上述特性后重试。
- **逃逸速度剖析 (2026-11-01 终)**: 物体在交接帧继承 200-400mm/s 的开合轴
  速度 (握合方向), 指爪闭合 90mm/s 追不上 → 物体顺开合轴滑出间隙。速度
  匹配 (物体=手速) 无效—— inheriting 的就是手速本身; 咬合 1mm 甜点亦无效。
  **本质: kinematic→dynamic 切换瞬间, 位置伺服指爪与运动物体的接触冲击
  在刚性求解器中必然弹射**, 需力控/软指爪。AGILE 链 1:1 撞对参数得以持住
  (218mm), 属幸存而非鲁棒。
- **rt3 重定时实验 (2026-11-01)**: time_scale=3 慢放 (900 帧) —— 跟随更顺
  (物理 6.6mm) 但抓取在提举中途失败 (物体滑落桌面, 落桌干净)。慢放改变混沌
  抽签结果而非本质: 抓取处于边缘稳定, 力爬坡窗口与物体重力下滑同量级。
  **重定时语义修复**: 上采样公式改为 f_vid = f_out×vid[-1]/(out_num-1) ——
  out_num=900 = 3× 慢放 (原截短逻辑破坏重定时), 尾部无钳位。
- **生产线决定**: AGILE 旗舰保持 1:1 (286 帧, 抓取稳定 ✓219mm); 重定时
  rt3 作为后续力控指爪落地后的第一实验。

世界竖直方向修正 66° 后物理跟随与抓取全部保持, 且物体第一次真正落在水平
桌面上 —— "重力没有预测"的根因修复完成。

### 7.7 物理抓取两根因修复 + 机制分级 (2026-11-02, 收尾)

**① 逃逸根因修复: 指驱动无力上限 → `force_limit` 恒力夹持 (门控参数)。**
SAPIEN `set_drive_property(stiffness, damping, force_limit, mode='force')` 的
`force_limit` 是此前未用的杠杆。机制: 旧版 K=30000 位置伺服目标在物体内,
压入误差×刚度可达 ~100N 持续压力 → 触发求解器 max_depenetration_velocity=
1m/s 的弹射 (chairbottle F208 1 帧内 24-144mm 甩出, 10+ 变体穷尽无效)。
`force_limit=30N` 后压入深度自限 (~cap/K=1mm), 弹射冲量同被封顶 ——
**4 次独立运行 (30N×2 配置 + beam±) 无一再现 1 帧瞬时逃逸**, 全部变为
30-90 帧的渐进蠕滑。门控: `cb.main(..., finger_force_limit=None)` 默认
None=旧版 30000/1200 无上限 (stash 实验逐字节验证行为不变); AGILE 456
旗舰依赖旧版无上限的接触抽签, 加 cap 反而回退 (219→126mm), 故不默认开。

**② 搬运中段甩出的第二根因: IK 分支翻转 → `arm_beam` 多分支搜索。**
chairbottle 搬运 (弯腰取瓶→高举 1.74m) 中 j3/j6 裕度→0 (饱和), IK 在 F287
单帧翻转 Δq 151° (目标 pad 只动 1.3mm/帧) —— 内建摊平 (`spread_max`) 把翻
转摊成 ~8 帧开环过渡, 期间末端偏离目标至 1216mm: **任何摩擦抓取都保不住
(臂物理离开物体 1.2m 再回来)**。`arm_beam=4` (beam search, 全局一致分支)
把 max|Δq| 151°→14.1°、IK 位置误差 max 7.9mm —— 翻转被提前消除, 过渡窗口
不再出现。旧注释"躯干升降进 WBC"只解决了臂可达性, 没解决分支一致性。

**③ 剩余失败: 圆瓶运动学蠕滑 (形态学差距, 判定不可参数修复)。**
两根因修复后 chairbottle 仍于 F222 脱手 (物体-指中点 16.6→131mm/30 帧渐进)。
证据链: μ 1.5→2.0 无效 (128→125mm 逐帧几乎一致, 非摩擦极限); 恒力 30-60N
无关; w_ori 30→3 无效 (姿态跟踪非驱动者); 30/90 帧持住时长随轨迹重排而变
(混沌边缘稳定)。**pad 系三轴探针定案方向**: 滑移全部沿**指长轴**向指根
(F204-220: 指长 -7→-58mm 恒速 3.5mm/帧, 开合轴全程 ~0, 嘴向 ±5mm) ——
圆柱在平行面间的**滚动** (滚阻≈0, 夹紧力经摩擦转成滚动力矩, μ 越大越易滚),
走完指面后从指面末端掉出; 修复需 V 形指面/橡胶指套或抓取姿态优化 (下一阶段)。
chairbottle 数据集维持 **follow 模式交付** (用户已批准回退),
phys 尝试的完整指标在 `results/large_range/chairbottle_agphys_large_range.json`
(抓起 ✓ 抬升 1744mm, 持住至 F222)。

**④ 456 旗舰抬升基线迁移: 219→120mm, 根因是几何提交而非抓取代码。**
d4a07c5 (操作高度 1.409→0.95m, 用户核心修正"往下抓") 改变抓取姿态 → 接触
抽签重排。stash 实验定案: HEAD (不含本会话 33 行改动) 同为 120mm。120mm
运行仍通过 4/6 验收 (抓起 ✓ / 落桌 ✓ / 接触 60% ✓ / 不弹射 ✓), 仅抬升幅度
低于旧场景基线。旧 219mm 属于错误高度 (1.409m) 场景, 不再适用。EF3R 快路径
回归 256mm ≈ 基线 259mm, 不受影响。

**验证命令** (robotwin_curobo env, GPU 0):
```bash
cd scripts
python run_agile_phys.py --phys-only          # 456 旗舰回归 (legacy 驱动)
python run_ef3r_phys.py --phys-only           # EF3R 快路径回归
# chairbottle 终版 (恒力夹持 + beam):
python - <<'EOF'
import cb_large_range_sim as cb
E='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle'
A='/cto_studio/linzhengan/mano_ws/AGILE/output/chairbottle_v2'
cb.main(targets=A+'/agile_right_targets_592.npz', name='chairbottle_agphys',
        object_npz=E+'/object_instance.npz', scene_cloud=E+'/pointcloud/scene_cloud.npz',
        object_physics=True, w_ori=30.0, posture_weight=0.2, torso_wbc=True,
        arm_beam=4, finger_force_limit=30.0)
EOF
```

---

## 8. 新视频泛化 (pickplace_7 = 7.mp4, 2026-11-02)

**结论: 全新视频 (从未参与任何调参) 一键管线端到端 6/6 验收通过** ——
抓起 ✓ 抬升 61mm (数据参照判据) | HOLD 相对蠕滑 ≤10mm ✓ | 落台收敛 ✓ |
落台后滑移 1mm ✓ | 接触持续性 ✓ | 不弹射 ✓。
产物: `demo_output/large_range/pickplace_7_large_range.gif` (113 帧) +
`results/large_range/pickplace_7_large_range.json`。

### 8.1 泛化撞出来的三个适配 (全部固化进管线)

1. **镜像视频手侧自适应** (`ef3r_dataset.sh` 1b 阶段): 前摄/镜像存储视频被
   EF3R 判成另一只手 (右手 0/113, 左手 113/113)。现在推理后自动检查
   valid.npy: 右手无效而左手有效 → 自动水平翻转视频整链重跑 (exec 自递归,
   翻转件 `<名>_flipped.mp4`)。
2. **状态机无凹谷模式** (EgoFound3R `tools/render_action_states.py`): 旧逻辑
   假设 PICK 后接触有凹谷 (456 的抓-放-抓模式), 小物体全程贴掌无凹谷 →
   pick_b 一路滑到释放帧 → lift_a 永不存在 → StopIteration 全判 FREE。
   补丁: 凹谷只在 PICK+60 帧窗口内找, 无谷则 PICK 直接到 LIFT; RELEASED
   尾窗不足时保证 ≥1 帧 (下游契约)。补丁后 duck 片段状态段命中真值:
   PICK(22) LIFT(23-38) HOLD(38-100) PLACE(100-110) RELEASED(110-113)。
3. **短段回退** (`ef3r_object.py` palm_centroid): 1 帧 PICK / 3 帧 RELEASED
   的质心窗口会塌缩为空 (窗口含 -5/+10 偏移), 回退取段内/最近的锚点帧。

另: `ef3r_object.py` (物体契约) 补进一键管线 (此前漏在管线外, 新视频必失败);
scene_cloud 参数改为存在性判断 (pickplace_7 无 pointcloud 目录)。

### 8.2 验收判据数据参照化 (cb_large_range_sim)

- **抬升**: 旧硬编码 183mm 是 456 高抬升专属基线, 对低搬运视频误判 (duck
  真实抬升 61mm)。改为 `0.7×人手 LIFT 后 pad z 峰升, 下限 30mm` —— 实测
  duck 参照 83mm→阈值 56mm, 456 参照 207→145, EF3R 272→190。机器人抬升
  应match人手抬升, 真掉手仍不及格。
- **落台**: 旧判据 |z-(support_z+半跨度)| 依赖台面拟合 —— support_z 是网格
  **体积中心**, 台布状网格接触面可比 center 低 ~0.12m (实测 duck), 且跨系
  竖直标定差 ~95mm (docs §7.4)。改为物理定义: 末 3 帧 z 收敛 ±5mm (静止在
  支撑面) 且未掉地 (≥ HOLD 持物最低点 -0.5m; 掉地要跌全桌高 ~1.2m)。
  support_z 保留为诊断量 (expected_z)。

### 8.3 回归基线迁移说明

新判据下三条链: pickplace_7 **6/6 ✅** | EF3R 456 5/6 (256mm ✓ 190 阈值,
not_slipped ✗ 为 d4a07c5 高度修正后的接触重排, 与判据改动无关) |
AGILE 456 5/6 (120mm < 145 数据参照阈值 —— 高度修正后的边缘抓取, §7.7④)。

---

## 1. 为什么需要 AGILE 层

EF3R 直连链的已知短板（docs/11 §4）：HOLD 段手-物距离 159±98mm（MoGe 深度 vs
自标定尺度分歧），手部轨迹是端到端回归结果、无接触约束。AGILE 链在**同一视频**
上跑独立的手-物联合优化：

```
456483158.mp4 (300帧@30fps)
  ├─ ① EgoFound3R  (mano_ws/EgoFound3R, 已有产物 outputs/pickplace_456483158)
  │     手/物体 mesh 点云、交互物体判断、世界系相机轨迹 c2w、state_labels
  ├─ ② AGILE       (mano_ws/AGILE, tools/run_456483158.sh 一键链)
  │     WiLoR 手部拟合 → MoGe 深度 → SAM3D 物体网格 → FoundationPose 6D
  │     → 逐帧手-物接触/遮挡/特征优化 (test-time optimization)
  └─ ③ Real2SimGripper
        scripts/legacy_examples/agile/agile_to_targets.py  MANO(相机系)→EF3R世界系→sim z-up + SVD重定向
        scripts/legacy_examples/agile/agile_object.py      SAM3D mesh+6D轨迹 → object_instance 契约
        configs/agile456_large_range.json → pipeline.py 跟随抓取
```

## 2. AGILE 链（tools/run_456483158.sh，GPU 默认 4，阶段断点续跑）

| 阶段 | 内容 | 关键参数 |
|---|---|---|
| 0 | ffmpeg 3×抽帧 300→100 帧 @10fps（**先抽帧再喂所有模型**，保证 1:1 对齐） | |
| 1 | MoGe 深度（fov 27.98°, K=1445.03 来自 F2G 对本视频的标定）+ SAM3 物体掩码（提示点 303,757 = F2G 掩码质心） | `--max-size 0` 保持 720×1280 |
| 1b | **WiLoR** `demo_vid.py` → wilor_raw 合同 + 渲染手掩码 | 不用 ACE，见 §4.1 |
| 2 | mask/hand（WiLoR 渲染掩码）+ mask/object（SAM3） | SAM3 掩码 vs F2G IoU 0.98 |
| 3 | wilor_raw 稠密化 (F,1,…) —— 见 §4.2 | |
| 4 | filter → betas/masks 修复 → `process_hand` 深度对齐（共享 s,R + 逐帧 t） | scale≈1.02 |
| 5 | SAM3D 物体网格（第 0 帧掩码） | unified scale 0.0616 |
| 6 | FoundationPose 逐帧 ob_in_cam | `--scale_mesh --periodic_register` |
| 7 | AGILE 优化 `run_opt.py --start-frame 25 --hold-interval 5` | contact=视频帧75(PICK段内), 20 锚点 |
| 8 | pack_result + export_motion | 产物 `runs/opt/aligned/` |

产物：`mano_ws/AGILE/output/456483158/runs/opt/aligned/*.npz`
（OpenCV 相机系、米、右手 MANO；`optimized_mano_joints (F,1,21,3)`、
`object_poses_in_cam (F,4,4)`、`prediction_frame_ids` → 源视频帧号 = id×3）。

## 3. 对接层（Real2SimGripper/scripts）

### 3.1 agile_to_targets.py —— MANO → targets npz
- **相机系相似锚定**：AGILE 的 MoGe 米制与 EF3R 自标定米制尺度/朝向有系统差
  （实测 Umeyama s=0.944, R=18.0°, 残差 mean 55.9mm p95 124.3mm —— 残差即 AGILE
  物理修正与 EF3R 原始轨迹的真实分歧）。在手部 21 关节 × 全帧对应点上拟合
  **单一** Umeyama (s,R,t)，保持 AGILE 轨迹形状、锚定 EF3R 度量；变换落盘
  `cam_similarity_to_ef3r.npz`（agile_object.py 复用同一变换）。
- 之后与 `ef3r_to_targets.py` 完全同构：EF3R c2w 组合 → M=(x,-z,y) → sim z-up →
  `svd_gripper_pose`（j0/j4/j8 三点 SVD，与 EF3R 链同一重定向算子）。
- 时间轴：AGILE 100 帧(10fps) → 上采样 300 帧(30fps)（线性 pos / SLERP rot），
  与 ef3r456 链逐帧可比。状态标签复用 EF3R `state_labels.json`。
- 自带诊断：HOLD 段手掌-物体距离（相机系）——AGILE 接触优化后应显著小于
  EF3R 直连的 159±98mm。

### 3.2 agile_object.py —— 物体 → object_instance 契约
- mesh = FoundationPose `scaled_mesh.obj` × AGILE `object_scale` × 相似尺度 s；
  逐帧 `T_world = EF3R_c2w[vid] @ D @ T_cam_obj`，上采样 300 帧 = `traj_T`。
- 静态快照取 PICK 段中帧的世界系位姿；PCA/`pca_ext` 与 verts 同系（cb 端要求）。
- 支撑台面 `surface_pick/place_V/F`、`support_placed` 是场景几何，直接复用
  EF3R `object_instance.npz` 的拟合。
- 输出 `object_instance_agile.npz`，`cb_large_range_sim` 的 object_npz 消费端无感。

### 3.3 配置与入口
`configs/agile456_large_range.json`：与 ef3r456 同构（w_ori=1.0, grip_mode=data），
仅 traj_npz / object_npz 指向 AGILE 产物，scene_cloud 仍用 EF3R VGGT 云。
`pipeline.py run_large_range` 已补齐 object_npz/scene_cloud/grip_grasp/
object_physics/phys_steps 的配置透传（此前只能用 python -c 传参）。

### 3.4 follow 后端的物体交互修复（cb_large_range_sim.py, 2026-10-29）
物体链路实测暴露三个物理交互缺陷，全部修复（对 EF3R 抓取链同样生效）：
1. **物理时序抓取**：旧版物体 glued 到 IK pad 轨迹 —— 物理手指滞后 ~60mm 时
   kinematic 物体反而推着手指走。现改为：物体静止在出生点，**物理 pad 追上目标
   (<40mm) 才算抓住**，跟随物理 pad（被真实手抓着），RELEASED 切 dynamic 落台。
2. **碰撞组时序**：物体碰撞盒出生即清零（kinematic 胶水盒与指爪任何穿插都会
   每子步推手指）；PLACE 台面碰撞延迟到 RELEASED 恢复 —— 台面网格拟合自 AGILE
   FPose 漂移的放置参考，z 1.32~1.62m 悬在搬运走廊正前方，手部轨迹 172 帧穿台。
   实测: 两者修复把带物体 phys 误差 59.4→6.3mm（与无物体完全一致）。
   碰撞组用 `shape.set_collision_groups([0,0,0,0])`（SAPIEN 3.0.0b1 shape 级 API,
   最小实验验证过穿透生效）。
3. **夹爪执行钳位**（follow+物体）：data 信号可闭到比物体薄轴更窄（实测 2.3mm vs
   27.6mm），钳位到 (薄轴-17mm)/2.22+1.5mm，视觉上指爪停在物体表面外。
4. `labels` UnboundLocalError 修复（grip_mode=data + 物体 + grip_states 组合时崩溃）。

## 4. 踩坑记录（都是实测撞出来的）

1. **ACE-Ego-Hand 的 3D 头在本视频失效**：自身 2D 检测正确（腕 (0.78,0.71) 归一化，
   落在手上），但 3D 输出与自身 2D 投影差 mean 274px（kettle 对照 12px），
   `pred_intrinsics` 各向异性 fx=599/fy=1113 —— 竖屏 9:16 + 窄 FOV(28°) 超出其
   相机先验。改走 HO3D 同款 WiLoR 路径（AGILE 合同本就按 WiLoR 设计，
   `fix_hand_rotation_to_wilor: true`），全局旋转可靠，深度由 process_hand 对齐修正。
2. **WiLoR demo_vid.py 输出 ragged object 数组**（每帧一个 list），filter 的单手
   分支对 `array.shape[1]` 取索引直接崩。ACE 流程每帧固定两手会自动稠密化，单手
   视频踩不到。driver 里先稠密化成 (F,1,…) 再 filter。
3. **不要用 `| tail` 吞退出码**（run_sequence.sh 原版如此）：filter 失败后
   process_hand 会在错误形状上继续、报错又被吞，一路错到底。driver 已加
   `set -o pipefail`。
4. **双链米制尺度分歧 ~1.8×**：MoGe(fov 标定) vs EF3R 自标定。任何"EF3R 世界系
   数据"与"AGILE 相机系数据"混用必须先过 Umeyama 锚定（§3.1）。
5. **优化耗时**：A100 上 ~2.6 it/s，逐帧优化(interval=1) 100 帧 ≈ 6h；hold-interval 5
   （AGILE 默认）20 锚点 ≈ 1.5h，aligned 输出仍覆盖全部帧（锚点间 held）。
6. **start_frame 必须是 hold_mode_interval 的倍数**（trainer 硬校验）。
7. run_sequence.sh 原版对"无 masks.npz 的裸视频"直接退出；ACE pkl 与抽帧帧号的
   对齐也有 bug（num-frames 截断 vs 步长采样）。tools/run_456483158.sh 全部绕开。
8. **FoundationPose 物体轨迹漂移**：渲染核对第 45 帧物体网格投影偏移约半个物体
   宽度（深色小物体 + MoGe 尺度下 FPose 注册漂移）。跟随期无影响（物体跟随
   物理 pad），但 `traj_T`/`center_placed`/放置偏差参考受污染——读指标时注意。

## 5. 验证命令

```bash
# AGILE 链（断点续跑; GPU 4）
cd /cto_studio/linzhengan/mano_ws/AGILE && ./tools/run_456483158.sh 4

# 对接层（robotwin_curobo env）
python scripts/legacy_examples/agile/agile_to_targets.py \
  --agile-dir /cto_studio/linzhengan/mano_ws/AGILE/output/456483158 \
  --ef3r-dir /cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158 \
  --side right --out-num 300
python scripts/legacy_examples/agile/agile_object.py \
  --agile-dir /cto_studio/linzhengan/mano_ws/AGILE/output/456483158 \
  --ef3r-dir /cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158

# 仿真（跟随抓取）
CUDA_VISIBLE_DEVICES=0 python scripts/compat/pipeline.py configs/agile456_large_range.json
```

## 6. 实测结果（2026-10-29）

**链路质量（456483158 右手, 300 帧, w_ori=1.0, grip_mode=data）**

| 指标 | AGILE 物理链（本链） | EF3R 直连链（docs/11） |
|---|---|---|
| IK pos mean | **5.0mm** (p95 6.2, max 7.1) | 5.67mm |
| IK ori mean | **6.65°** (max 8.27°) | 7.72° |
| 物理 pos mean | **6.3mm** (p95 9.8, max 13.5) | 8.4mm |
| 物理 ori mean | **6.76°** (max 8.97°) | 7.97° |
| 关节裕度 <5° 帧数 | **0** | 30 |
| 越限 / 跳变帧 | 0 / 0 | 0 / 0 |
| 物体抓取 | **✓ 抬升 185mm**（kinematic follow） | ✓ 抬升 250mm |
| HOLD 滑移 | 57mm | — |

（EF3R 抓取变体 phys mean 134mm / 物理接触抓取失败 lift 19.7mm —— 见
`results/large_range/ef3r456_grasp*_large_range.json`；本链在修复 §3.4 的
三个交互缺陷后带物体 phys 与无物体完全一致。）

**物理一致性诊断（AGILE 优化效果）**：HOLD 段手掌-物体距离 std 9.9mm
（EF3R 直连 98mm）—— 刚体一致性提升一个量级；绝对均值 181mm 偏大是
FoundationPose 物体轨迹自身漂移（第 45 帧实测物体投影偏移约半个物体宽度，
渲染核对见 §4.8），不影响仿真（物体出生在夹爪 pad 点、跟随物理 pad）。

**产物落点**
- GIF: `demo_output/large_range/agile456_large_range.gif` (300 帧)
- 指标: `results/large_range/agile456_large_range.json`
- 对比图: `results/large_range/agile456_follow_compare.png`
- AGILE 侧: `mano_ws/AGILE/output/456483158/`（aligned/ bundle/ motion/ 日志）
- 物体契约: `mano_ws/EgoFound3R/outputs/pickplace_456483158/object_instance_agile.npz`

**已知边界**
- AGILE 优化锚点 20 个（10fps 序列每 0.5s 一个, hold_interval=5），targets 由
  20 锚点 SLERP 上采样到 300 帧；逐锚点优化(interval=1)质量更高但 ~6h/条。
- FoundationPose 物体轨迹漂移 ~10-20cm（跟随期无影响; `traj_T`/`center_placed`
  仅做诊断与放置参考, `placed_off_mm` 466mm 主要反映参考漂移而非仿真放置误差）。
- 放置段 (RELEASED 后) 物体切 dynamic 落 PLACE 台面, 手指与台面的 §3.6 几何
  限制仍然存在（与 EF3R 链同 WIP）。

---

## 6 · ee17 漏斗全链交付 (2026-11-10, dgx56)

EgoExplorer file-016 漏斗释放窗 (378-398s) 接通 SAM3D → AGILE → R1, 与 456 链
的三处关键差异:

1. **真值帧子集** (stage 4 根因修复): 黑手套使 WiLoR 仅 55/200 帧有拟合,
   填充镜像导致手掩码∩mano掩码空间错位 (交集 0, process_hand 硬失败)。
   修法 = 序列收缩到真值帧 (`output/ee17_release_s/seq`, 55 帧重编号,
   npz 切片), 三重交集 min 979px (原 0)。新脚本 `tools/run_ee17_release_s.sh`。
2. **渲染分辨率 cap** (stage 7 OOM 修复): ee17 1920×970 全分辨率 raster
   (fpp=48) 单 normals 张量 ~1GiB, 40G A100 双卡 OOM。补丁
   `optimization/pipelines/trainer.py` (`AGILE_RENDER_MAX_PIX`, 默认 0=原行为):
   超限缩水渲染 + K 同步缩放, 输出双线性上采样回全分辨率, 语义不变。
3. **mocap 深度锚定桥接** (`scripts/legacy_examples/agile_ee17_bridge.py`): MoGe 绝对尺度
   系统性偏大 ~1.85× (mocap 腕深 0.15-0.41m vs MoGe 0.29-0.76m 实测),
   以 mocap 真值腕深锚定 (s=0.539) 重标定全链米制。**两条独立尺度链收敛**:
   先验腕锚定 / 锚定后 AGILE = 1.097。相机约定 4 候选数据驱动择优
   (raw_zfwd), 手链交叉 381mm (MANO j0 vs 腕 tracker, 解剖偏置+深度散布)。

**R1 A/B (AGILE 精细几何 vs 先验 57 顶点代理, 同 targets 同 flags)**
- 先验代理: 抓起 ✓ 198mm, 物理跟随 21.2mm
- AGILE 几何 (1960 顶点/2999 面抽稀, mocap 锚定尺度): 抓起 ✓ 69mm, 跟随 20.5mm
- 抬升下降根因: 精细漏斗 (颈+旋塞) 比凸包代理难夹 + cb 消费 traj_T 后
  数据参照阈值从 162mm 提到 259mm (人类实际抬升); 透明玻璃致 SAM3 掩码
  9/11 优化帧丢失 (ep11 同款), HOLD 段 AGILE 物体轨 |物-腕| 668mm 不可靠
  —— 场景放置保持先验腕锚定, AGILE 只换几何形状。

**产物**: `results/large_range/ee17_agile_evidence.json` (哈希+命令+A/B+执行层),
FPV MP4 `demo_output/large_range/ee17_agile_fpv_{full,grasp,hold,ring}.mp4`,
改前/改后 FPV 对比动图 `ee17_agile_fpv_compare_{grasp,hold,ring}.gif`,
AGILE bundle/motion `output/ee17_release_s/runs/bundle/`。
