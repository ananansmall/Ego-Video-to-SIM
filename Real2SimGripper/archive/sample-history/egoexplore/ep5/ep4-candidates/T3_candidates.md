# T3 真实长片候选筛选(≥2 次抓放,连续物理)

日期:2026-11-14。数据:`/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/`
(18 集,episode_meta/episode_00000N ↔ videos/chunk-000/file-(N-1).mp4)。
筛选脚本:`scan_candidates.py`(phase 直方图)、`scan_captions.py`(caption 抓/放动词)、
`verify_frames.py`(候选抽帧)。中间产物:`episode_candidates.json`、`caption_events.json`、
`cand_episode_000003/4/18_sheet.jpg`。

## 候选排名(按"单物体两次抓放或清晰双物体双循环 + 底盘位移 + R1 可抓性")

| 排名 | 集 | 视频 | 抓/放动词段 | 头部位移 | 物体与循环 | R1 可抓性 |
|---|---|---|---|---|---|---|
| **1** | **ep4** | **file-003.mp4**(3109 帧@30) | 5 拾 / 6 放 | **3.62 m** | 同一圆底烧瓶:台站提起(F390-420)→ 穿房搬运 → 旋蒸站安装(F900-930);后续小玻璃容器二次循环(F930-1110) | 圆底烧瓶 ✓(颈/体可抓,~90mm 内) |
| 2 | ep3 | file-002.mp4(4038 帧) | 7 拾 / 7 放 | 3.73 m | 反应 Setup:棕瓶放回台面、红液瓶→试管架、阀件玻璃瓶提起 | 玻璃器皿 ✓,但循环内混有倒液/加盖等非抓放交互 |
| 3 | ep18 | file-017.mp4(3971 帧) | (caption 见 json) | 3.38 m | 待帧级验证 | 待验证 |
| — | ep8 | file-007.mp4 | 12 拾 / 10 放(重复搬书入架) | 1.90 m | 书堆过大过重 | ✗ 超爪行程 |
| — | ep9 | file-008.mp4 | 5 拾 / 6 放(叠衣) | 1.07 m | 衣物柔性 | ✗ |
| — | ep10 | file-009.mp4 | 面包片 | 2.12 m | 柔性 | ✗ |

## 首选:ep4(file-003.mp4)

- 视觉验证(F410/F440/F920/F950/F1760/F2450 抽帧,`cand_episode_000004_sheet.jpg`):
  手持圆底烧瓶穿过实验室(F410-440)→ 到达旋蒸站(F920-950)→ 安装操作(F1760/F2450)
- 事件表草案(源帧,待逐帧精化):
  - 事件 1:grasp≈F390-420(从台站提起圆底烧瓶)→ place≈F900-930(旋蒸站安装)
  - 事件 2:grasp≈F930-1110(小玻璃容器)→ place 待精化
- 同源链路需求:file-003 的 RAS 场景(mainv3,**已构建中**,`ep4/ras-ep4.1BaO9z/`,
  类别 table/rotary evaporator/round-bottom flask/heating bath,VGGT 地图 41 帧已存
  `ras_map/ras_raw.npz`)、file-003 的 EgoFound3R(未跑,~30 min GPU)、AGILE 两窗、
  多事件回放器

## 回放器多事件改造(已评审,待实现)

`replay_paired_scene.py` 现假定单次释放:`planned_release=grip_states≥5 的首帧`、
release_ok 单次触发后不复位。事件驱动改造点:

1. `release_frames = flatnonzero(states≥5)` 全表;座位/开爪逻辑按事件循环复位
2. 每事件的 `nominal_seat` 取各自 seat_frame 的计划位姿;`remaining` 预算按事件重置
3. 事件间状态自然继承(同一 case 刚体、底盘、关节连续)——单物体两循环无需多刚体
4. 审计侧已就绪:`audit_pickplace_trace.py --events`(区间有序不重叠,authorized 可 null,
   1254 帧合成 trace 已验证三次放置的通过/失败/通过隔离)

## 下一步(按序)

1. ep4 mainv3 重启(当前被 Lustre 停滞卡死,地图已保存,命令见 launch_ep4.sh;
   预计 10 min)→ final_scene.glb + manifest
2. file-003 EgoFound3R(~30 min GPU)→ ef3r_right_targets + 相机 + 手
3. AGILE 抓取/放置两窗(事件 1:flask 台站→旋蒸站;事件 2:小容器)
4. build package(两事件 grip_states 双峰)→ 多事件回放器 → F0-3109 全段 PhysX
5. audit_pickplace_trace --events --require-pass → 交付
