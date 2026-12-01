# T2 ep5 撤手回归 — 隔离对照 fail → 同规则修复 → pass

目录:`/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/withdraw-fix.WS7zy7`
日期:2026-11-14。全部运行 F303–720,冻结输入(refined/ + ik/ + scene_assets/ 原样复用)。

## 1. 隔离复现(未修复 replayer)

```
python withdraw-fix.WS7zy7/replay_paired_scene.py refined physics_iso --plan ik/ik_plan.npz
audit_pickplace_trace.py physics_iso --events events.json --out event_audit_repro.json
```

- 状态 **fail**;再接触帧 F608-618;自开爪独立支撑 0.268 s(<0.5)
- 与 frozen_trace_audit.json 中 oven 对照完全一致(轨迹确定性复现)

## 2. 根因(实测,trace F598-620)

| 帧 | 爪关节目标 | 指冲量 f1/f2 |
|---|---|---|
| F598 | 0.0193(闭合) | 1.04 / 0.96(持瓶) |
| F600 | 0.0235 | 0 / 0(**授权开爪**) |
| F604 | 0.0440 | 0 / 0 |
| **F606** | **0.0152** | 0 / 0(**blend 期落回计划闭合值**) |
| F608-616 | 0.0114-0.0118 | f2 **0.23-1.61**(闭爪压倾瓶顶,推瓶 18.5 mm) |
| F620 | 0.0114 | 0 / 0 |

机制:`replay_paired_scene.py` 的 blend 分支(F604-610)只插值 arm/pad,不覆盖
gripper_target——落回计划值 closed(0.0153);blend 后同样落回计划。闭合爪在
pad z≈0.94 处压住倾斜瓶顶(flask top≈0.92,瓶向 +y 倾),推瓶 18.5 mm,
独立支撑从 0.268 s 起被指接触打断。

## 3. 修复(同一规则,三个 replayer 同步)

**授权后夹爪目标钳制在开爪值(0.045),不再落回计划闭合值:**

```python
if release_ok is not None:
    gripper_target = np.maximum(gripper_target, np.full(2, .045))
```

应用于:隔离副本、共享 `examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py`、
`replay-oven-agile.high/replay_paired_scene.py`。456/7 号的计划在释放后本来就
开爪(clamp 对它们是恒等),现存轨迹不受影响。

## 4. 修复后重跑(冻结输入)

```
python withdraw-fix.WS7zy7/replay_paired_scene.py refined physics_fixed --plan ik/ik_plan.npz
audit_pickplace_trace.py physics_fixed --events events.json --out event_audit_fixed.json
```

- 状态 **pass**;再接触帧 **[]**;自开爪独立支撑 **4.036 s**(≥0.5)
- 末 15 帧漂移 0.0 mm;开爪后最大位移 26.5 mm(爪体抬升+撤手的正常轨迹)

## 5. 同规则对 V2 冻结包(e5kCas)的回归

- V2 原始轨迹审计:fail(recontact F608-611,0.268 s)—— `event_audit_e5kcas.json`
- 修复后重跑:`physics_e5kcas_fixed/` + `event_audit_e5kcas_fixed.json`(后台运行,完成后见 json)

## 6. AGILE 接入状态

F427 全位姿门槛未过(axis-high 预检,留出 57.73 mm/85.74°),且 T1 判明初始支撑
无同源证据(replay-next.CsZ7f1/T1_blocked_original_grasp.md)——**原片抓取支路
BLOCKED,AGILE 两窗接入暂缓**。按任务约定,本轮按撤手回归交付。
