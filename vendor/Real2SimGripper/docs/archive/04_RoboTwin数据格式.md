# 04 · RoboTwin 数据产物（hdf5）说明

> 本文件描述 `robotwin_r1_duck_dataset.py` 生成的 hdf5 数据格式。
> **2026-10-16 已实跑验证**：`demo_output/robotwin_r1_duck_episode0.hdf5`（3.23 MB，T=90）。
> 生成方式：`CUDA_VISIBLE_DEVICES=0 python scripts/legacy_examples/vlm/robotwin_r1_duck_dataset.py`

---

## 1. 一句话

物理仿真跑一遍 episode，用 `on_step` 回调**逐控制步记录**下：双臂关节指令/状态、末端位姿、
夹爪开合、被抓物体位姿，以及 **3 路相机的 JPEG 帧 + 内外参**，写成 RoboTwin 兼容的 hdf5。

---

## 2. 文件整体结构

```
robotwin_r1_duck_episode0.hdf5
├── action/
│   ├── {left,right}_arm_joint_states    (T, 6)    float32   关节角指令
│   ├── {left,right}_ee_joint_states     (T, 1)    float32   夹爪指令(两指均值)
│   └── {left,right}_ee_poses            (T, 7)    float32   末端位姿 xyz + quat(wxyz)
├── state/
│   └── ... 同上三组（实际仿真读数）
├── object/
│   └── pink_duck_pose                   (T, 7)    float32   物体位姿 xyz + quat(wxyz)
├── vision/
│   ├── cam_head/                        {colors, intrinsic_matrix, extrinsics_matrix, shape}
│   ├── cam_third_view/                  ...
│   └── cam_left_wrist/                  ...
├── additional_info/
│   ├── frequency                        ()        int32     控制频率 = 10
│   └── instructions                     ()        str        自然语言任务描述
├── data_format_version                  ()        str        "robotwin-r1-v1.0"
└── attrs:  robot="Galaxea_R1"
            source="final_scene.glb(toy_0=pink_duck) + mano_ras_reconstruction_0_113.npz"
```

---

## 3. 逐字段说明

### 3.1 `action` vs `state`

| | 含义 | 来源 |
|---|---|---|
| `action/*` | **下发给 PD 驱动的目标**（指令） | `set_drive_target()` 写入的值 |
| `state/*` | **仿真实际读数** | `robot.get_qpos()` / link pose |

二者之差就是 **PD 跟踪残差**。本次实测：
```
action vs state 最大差 = 0.1813 rad
```
这个残差正是 `follow_max`（末端跟踪误差 76~81mm）在关节空间的对应量。

### 3.2 关节与夹爪

| 字段 | shape | 说明 |
|---|---|---|
| `{left,right}_arm_joint_states` | (T,6) | `arm_joint1..6`，单位 rad |
| `{left,right}_ee_joint_states` | (T,1) | 两指关节**均值**；范围实测 `[0.0302, 0.0450]` |
| `{left,right}_ee_poses` | (T,7) | `x,y,z, qw,qx,qy,qz`（**四元数 w 在前**）|

夹爪开度换算（R1）：
```
内距 = 0.017 + 2.22 * q
q=0.045  → 11.69 cm（张开）
q=0.0302 →  8.42 cm（夹持 9cm 粉鸭，挤压 0.6cm）
```

### 3.3 右臂：静态臂（重要）

**右臂全程停在收起位** `R1_RIGHT_PARK = [-1.0, 0.6, -0.4, -0.5, 0, 0]`。
因此 hdf5 里 `action/right_*` 和 `state/right_*` **数值完全相同**（指令=状态）。

即：这份数据是**单臂（左）演示**，右臂只是按 RoboTwin 双臂格式占位，方便直接喂给双臂策略网络。

### 3.4 `object/pink_duck_pose`

(T,7) `x,y,z, qw,qx,qy,qz` —— 被抓物体的真实位姿，作为**监督信号**。
本次首帧实测：`[-0.0011, -0.1997, 0.7765, 0.9646, 0.2633, -0.0107, -0.0095]`
（z=0.7765 ≈ 桌面 0.74 + 鸭半高 0.039，即静置在桌面）

### 3.5 `vision/*` —— 3 路相机

| 相机 | 位置 | 说明 |
|---|---|---|
| `cam_head` | `[1.55,-1.35,1.30]` → 看 `[0,-0.30,0.95]` | 头部/第三人称视角 |
| `cam_third_view` | `[-1.45,-0.35,1.25]` → 同上 | 另一侧第三人称 |
| `cam_left_wrist` | 跟随**左夹爪** link | 腕部特写，逐帧 `set_pose` |

每组 4 个字段：

| 字段 | shape | 说明 |
|---|---|---|
| `colors` | (T,) vlen uint8 | **JPEG 编码的字节流**，需 `Image.open(io.BytesIO(bytes))` 解码 |
| `intrinsic_matrix` | (T,3,3) | 内参 K |
| `extrinsics_matrix` | (T,4,4) | 外参（相机在世界系的位姿矩阵）|
| `shape` | (3,) | `[240, 320, 3]`（H,W,C）|

实测内参（cam_head）：
```
[[257.34, 0, 160.0],
 [   0, 257.34, 120.0],
 [   0,    0,     1.0]]
```
`colors[0]` 12197 字节 → 解码后 (320,240) RGB。

> 注：这 3 个相机是 `Recorder` **自己新建**的（名字前缀 `ds_`），与渲染用的 5 视角相机
> （`r1_front/side/fpv/wrist/chest`）互不干扰。

### 3.6 `additional_info`

| 字段 | 值 |
|---|---|
| `frequency` | 10（Hz，控制频率）|
| `instructions` | `"Grasp the pink duck on the table and lift it up."` |

---

## 4. 本次实跑的校验输出

```
episode 长度 T = 90 帧, 控制频率 = 10 Hz
左末端位姿: 起=[0.052, -0.203, 0.980, qw0.291 qx0.789 qy0.460 qz-0.286]
            末=[0.195, -0.018, 0.981, ...]
左夹爪开合: 起=0.0451  最小(夹持)=0.0441  末=0.0450
            (张开 0.045 -> 夹持 0.0302 -> 释放)
粉鸭抬升(max) = 11.43 cm   末态高度 = 0.7769 (落回桌面 0.74)
相机 cam_head:        90 帧, shape=[240,320,3], K.fx=257.3
相机 cam_third_view:  90 帧, shape=[240,320,3], K.fx=257.3
相机 cam_left_wrist:  90 帧, shape=[240,320,3], K.fx=171.4
已写出: demo_output/robotwin_r1_duck_episode0.hdf5 (3.23 MB)
```

---

## 5. 读取示例

```python
import h5py, io, numpy as np
from PIL import Image

f = h5py.File("demo_output/robotwin_r1_duck_episode0.hdf5", "r")

# 关节指令/状态
act  = np.asarray(f["action/left_arm_joint_states"][()])   # (T,6)
st   = np.asarray(f["state/left_arm_joint_states"][()])    # (T,6)
grip = np.asarray(f["action/left_ee_joint_states"][()])    # (T,1)

# 物体监督
duck = np.asarray(f["object/pink_duck_pose"][()])          # (T,7)

# 图像（JPEG 字节流需解码）
raw  = f["vision/cam_head/colors"][0]
img  = Image.open(io.BytesIO(bytes(raw)))                  # (320,240) RGB
K    = np.asarray(f["vision/cam_head/intrinsic_matrix"][0])
E    = np.asarray(f["vision/cam_head/extrinsics_matrix"][0])

print(len(act), "帧;", f["data_format_version"][()], f.attrs["robot"])
```

---

## 6. 已知限制

| 项 | 说明 |
|---|---|
| **只有单个 episode** | 脚本默认生成 `episode0`，批量生成需自行循环 |
| **右臂是静态臂** | 数据里右臂字段存在但不动，不能直接当作双臂演示训练 |
| **默认参数，未开放置修正** | `dataset.py` 用默认 `params`（无 `plate_geom`），
  因此这份数据**不含"放到盘子"**这一段；要包含需在调用处传入 `plate_geom` 等参数 |
| **相机分辨率 240×320** | 由 `CAM_W/CAM_H` 常量决定，可调 |
| **只验证过写盘与读回** | **尚未**用真实 RoboTwin 训练管线跑过，兼容性待确认 |
