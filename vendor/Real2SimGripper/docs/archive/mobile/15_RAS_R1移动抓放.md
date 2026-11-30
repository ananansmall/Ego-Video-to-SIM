# ReplicateAnyScene + R1 移动抓放

当前入口是 **原片 → ReplicateAnyScene mainv3 → 场景校准 → 冻结手物重定向 → R1 全身 IK → PhysX → 视频与数据**。

## 1. 先生成原片对应的场景

在 dgx56 的 RAS 环境中，给 `mainv3.py` 同一段源视频。输出放在 Real2SimGripper 的 `examples/<样本>/` 下的独立运行目录。

```bash
cd "$RAS_ROOT"
python mainv3.py \
  --input_video "$source_video" \
  --output_path "$ras_out" \
  --vggt_model vggt_omega \
  --vlm_checkpoint "$VLM_CHECKPOINT"
```

保留 `final_scene.glb`、`extrinsics/<i>.txt` 和 `source_manifest.json`。清单记录原片和原始 GLB 的 SHA-256、每个外参对应的原片帧号、抓取及放置支撑的 GLB 节点，以及运行时由物理接管的动态物体节点。保存一份原始 GLB，便于定位场景导出和对齐的误差。

456 已验证的场景输出在 `examples/456483158-mobile-grasp/scene_agile/full-scene-dev.tYpPDq/ras-output-v6`。此次重建复用了同一原片的 32 帧 VGGT-Omega 地图，用源视频核对了类别和桌椅掩膜，再由 mainv3 的 SAM3/SAM3D、几何验证和基础精修产出最终 GLB。场景重建和 R1 执行各保留自己的日志。

## 2. 做一次场景与轨迹对齐

`prepare_full_scene.py` 用同帧相机外参把 GLB 坐标转到重定向使用的米制、Z-up 仿真世界系。用原片标定深度测得的抓取台面和放置支撑面校正家具姿态。纹理和碰撞三角面由同一节点、同一刚体变换导出。将活动物体从静态渲染资产中剔除，由动态物体实例负责它的渲染和物理。

手与物体沿同一源帧时间轴进入 `paired_targets.npz`。保留前段手部重定向，AGILE 的接触微调限于抓取、放置及相邻过渡帧。检查物体初始支撑、左右指垫、进爪方向和抓取间隙，再选择两端底盘站位。

## 3. R1 全身 IK 和真实接触

`repair_scene_ik.py` 在原手部目标上约束相机壳、两指和持物轮廓与家具的净空。底盘在搬运时走连续的平移与转向，提前到放置站位并停稳。每段躯干使用各自的角度上限。用同场景的实测接触记录估计夹住后的物体相对指垫位姿，再规划过桌沿和下放。

`replay_paired_scene.py` 以固定物理步长执行驱动命令，物体由重力与接触推动。456 的开爪门槛要求连续三帧椅面竖直承重、双指仍夹持、机器人与家具无碰撞。实际打开后，检查独立支撑、末尾位置漂移和落点偏差。运行中同时保存原片帧号和执行命令帧号。

## 4. 复跑已通过的 456

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile
ras_out="$PWD/full-scene-dev.tYpPDq/ras-output-v6"
out=$(mktemp -d "$PWD/full-scene-run.XXXXXX")
bash run_full_scene.sh "$out" "$ras_out"
```

`run_full_scene.sh` 先注册场景并逐字节比较冻结目标，再执行初步 IK、夹持变换测量、持物净空 IK、正式物理、视频与验收。这个入口绑定 456 的已验证手物包和任务帧窗。新样本使用自己的源帧、支撑节点、夹持标定和释放时序。

| 输出 | 内容 |
|---|---|
| `refined_replay/source_and_sim.mp4` | 左侧原片，右侧正面、侧面、机器人右腕和俯视 |
| `refined_replay/robot_fpv.mp4` | 独立机器人右腕视角 |
| `refined_replay/acceptance_frames.csv` | 实测双指接触、承重冲量、关节角、底盘速度和命令帧 |
| `refined_replay/verdict.json` | 抓起、移动夹持、支撑后开爪、落座与整体判定 |
| `refined_replay/episode.hdf5` | 原 R1 模块的相机、动作、状态和接触记录，包含场景哈希 |

已验证的 456 运行是 `full-scene-final.Qx54gh`。F242–F244 椅面连续承重，F245 实测开爪，椅面独立支撑到 F299。家具碰撞 0 帧，躯干峰值 11.26° / 15.61° / 15.65°，落点平面偏差 0.724 mm。两段视频和 HDF5 均对应同一物理记录。

## 5. 选新样本

优先使用原片内能看到抓取、移动、接触放置面、手物分离的片段。保留真实源 FPS、手的左右侧和手物重建所用相机坐标。仓库已有 `7.mp4`、`chairbottle` 和 EgoTactile 的 `chest_kettle`、`egotouch_cola`、`pot_carry` 数据。各样本的原有结果和限制见 [测试结果与数据集](../../02_测试结果与数据集.md)。


## 6. 大范围移动样本的交接

先选原片中人确实移动且有完整释放的片段。核对原片的相机轨迹或 mocap 骨盆轨迹、抓取到落点的物体位移和实际释放后的观察窗。以这几项判断样本的移动范围，机器人在仿真里走了多远作为独立结果记录。

- `chairbottle` 可优先审查。现有右手重定向、EgoFound3R 相机与物体、AGILE 目标均已保存。状态标签记录 F198–F516 搬运、F517–F587 放置，原片末端 F588–F591 的释放标注较短，需先看原片确认放手是否完整。旧物理结果未夹稳，历史跟随视频可用来定位阶段。
- EgoTactile 的 `egotouch_cola`、`chest_kettle`、`pot_carry` 也有手轨迹与物理基线。先核对真实原片中是否有支撑后手物分离，再挑一条跑全链。
- `7.mp4` 用于检查浅盘支撑和承重开爪。最终 R1 底盘移动约 0.185 m，范围较短。

```bash
root=/cto_studio/linzhengan
repo="$root/3d_ws/Real2SimGripper"
flow="$repo/examples/456483158-mobile-grasp/scene_agile"
ef3r="$root/mano_ws/EgoFound3R/outputs/chairbottle"
agile="$root/mano_ws/AGILE/output/chairbottle_v2"
find "$root/3d_ws" "$root/mano_ws" -maxdepth 6 -iname '*chair*bottle*.mp4' -print
cat "$ef3r/state_labels.json"
ls "$ef3r"/camera/traj_c2w.npy "$ef3r"/hands/valid.npy "$agile"/agile_right_targets_592.npz

# 现场核对原片后填实际绝对路径，并在 RAS 环境启动 mainv3。
video=/absolute/path/to/verified-source.mp4
name=chairbottle
mkdir -p "$repo/examples/$name"
out=$(mktemp -d "$repo/examples/$name/ras-r1.XXXXXX")
sha256sum "$video"
cd "$RAS_ROOT"
python mainv3.py --input_video "$video" --output_path "$out/ras" \
  --vggt_model vggt_omega --vlm_checkpoint "$VLM_CHECKPOINT"
```

dgx56 若还在用缺通用 VGGT 子模块的 checkout，参考已跑通的 `$flow/full-scene-dev.tYpPDq/launch_cached_ras.sh` 和该目录的运行日志。把辅助脚本复制到本次运行目录。按本片真实帧数采样自己的 VGGT-Omega 地图，输入自己的物体类别和节点。保留实际选帧索引，输出原始 `final_scene.glb` 和清单后进入仿真。456 的 RAS 辅助脚本和 7 的样本脚本都带各自的视频参数。

用实际相机匹配、原片深度和抓放点对齐场景。沿用此片已有的 EgoFound3R 或 AGILE 手物目标。将同一份校准后家具网格用于渲染与碰撞，并给活动物体单独建立动态实例。根据此片的抓取面和释放支撑确定底盘两端站位、移动和转向时序，生成 `refined/paired_targets.npz` 和 `refined_ik/ik_plan.npz`。参考 `prepare_full_scene.py` 与 `examples/pickplace7-mobile-grasp/prepare_pickplace7.py` 的包字段。

```bash
p="$HOME/miniconda3/envs/embodiedgen/bin/python"
replay="$out/refined_replay"
"$p" "$flow/replay_paired_scene.py" "$out/refined" "$replay" \
  --plan "$out/refined_ik/ik_plan.npz"
"$p" "$flow/replay_paired_scene.py" "$out/refined" "$replay" \
  --render-trace "$replay/exec_trace.npz"
# first 和 stop 是包对应的原片起始帧与结束帧后一帧。
"$p" "$repo/scripts/render_source_and_sim.py" \
  --source "$video" --source-start-frame "$first" --source-stop-frame "$stop" \
  --sim "$replay/four_views.mp4" --out "$replay/source_and_sim.mp4" \
  --panels "Front | PhysX" "Side | PhysX" "R1 wrist | PhysX" "Overhead | PhysX"
"$p" "$flow/review_full_scene.py" "$out"
```

交付两段视频、逐帧接触和姿态 CSV、最终判定。检查抓取后双指持物与物体离台、底盘移动时物体相对夹爪的滑移、支撑面连续承担竖直载荷的帧、实测开爪帧、独立支撑的时长与落点漂移。额外静置只在报告里标明仿真续跑。


### 7.mp4 浅盘支撑回归记录

独立运行目录为 `examples/pickplace7-mobile-grasp/final-7.LZ8Nhu`。mainv3 使用同一原片的 28 个实际采样帧重建了粉鸭和蓝盘。红布支撑来自该地图的原片 RGB-D，蓝盘深度校准后的厚度约 8.5 mm，渲染和碰撞都用校准后的网格。仿真用右手转换，合成视频左侧保留原片。

F38 开始双指接触，F42 实测抬升，底盘实际移动 0.185 m，移动中有 26 帧双指夹持。蓝盘 F93–F95 连续受力，F96 实测开爪。原片内持续独立支撑 0.532 s，末 15 帧漂移 2.63 mm，落点平面偏差 4.97 mm，机器人与家具碰撞 0 帧。独立延长仿真 1 秒后，末 15 帧漂移 11.28 mm，长时静置仍需验收。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/pickplace7-mobile-grasp
out=$(mktemp -d "$PWD/7-replay.XXXXXX")
bash run_sample.sh "$out" "$PWD/ras_mainv3_7_complete" \
  --held-trace "$PWD/carry_d9/refined_replay/exec_trace.npz" \
  --grasp-z .009 --open-clearance .018
```


## 7. 鲁棒性测试与通过条件

先跑 456 和 7 的原片回归，再跑 chairbottle、无承重开爪反例和 7 的放下后续跑。每项建独立输出目录。回归比较冻结输入、真实执行和物理结果，保留原始日志及首个失败帧。以下命令在 dgx56 上执行。

```bash
root=/cto_studio/linzhengan
repo="$root/3d_ws/Real2SimGripper"
flow="$repo/examples/456483158-mobile-grasp/scene_agile"
seven="$repo/examples/pickplace7-mobile-grasp"
p="$HOME/miniconda3/envs/embodiedgen/bin/python"
ras456="$flow/full-scene-dev.tYpPDq/ras-output-v6"
ras7="$seven/ras_mainv3_7_complete"
held7="$seven/carry_d9/refined_replay/exec_trace.npz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$repo"
git rev-parse HEAD
sha256sum "$ras456/final_scene.glb" "$ras7/final_scene.glb" "$held7" \
  "$flow/finish-full.qHL9Je/refined/paired_targets.npz" \
  "$seven/final-7.LZ8Nhu/refined/paired_targets.npz"
```

**正向用例的共同验收**

- 原片帧、命令帧、物理步数和渲染帧一一可追溯。物理步长为 1/250 s，实际时间用子步数累计。用 `review_full_scene.py` 核对视频 FPS、解码帧数、HDF5 时间线与场景哈希。
- 从 `acceptance_frames.csv`、`physics_frames.csv` 和 `exec_trace.npz` 取实测关节、双指接触子步数、物体底高、底盘位置／速度／朝向、三段躯干倾角和家具／地面接触。记录首个双指接触、离台、底盘起步与到位、开始下放、首次承重、开爪授权、实际开爪和独立支撑帧。按各段躯干上限检查峰值，记录 IK 位置和姿态误差。
- 以 `chair_vertical_impulse` 和 `chair_load_threshold` 查开爪授权前连续三帧。每帧支撑竖直冲量达阈值、双指仍有接触、机器人与家具零碰撞。随后才允许两指实际张开。7 的支撑是蓝盘，底层字段沿用 `chair`。
- 正向物理门槛使用现有 `training_data_pass=true`。包含抬起并移动持物、地面和机器人家具碰撞均为零、末 15 帧每个子步均为目标面独立支撑、末 15 帧相对末帧最大三维漂移 ≤3 mm、平面落点误差 ≤35 mm。另按各用例核对开爪后的连续独立支撑。搬运滑移从实测 `actual_gripper_object` 相对稳定夹持起点计算，输出平移和旋转逐帧变化。

### 7.1 456 原片回归

```bash
out456=$(mktemp -d "$flow/regression-456.XXXXXX")
FULL_SCENE_FROZEN_RUN="$flow/finish-full.qHL9Je" \
  bash "$flow/run_full_scene.sh" "$out456" "$ras456" >"$out456/run.log" 2>&1
sha256sum "$out456/refined/paired_targets.npz" "$ras456/final_scene.glb"
```

- **冻结输入**为 456 的既有重定向 pair（SHA-256 `b93d9a5a6f7adf41717d041b9d5b889aa9e720853fde1b799ef9eb1c15c109a4`）和同源 RAS GLB（SHA-256 `00c353f75a53a3ce643f90d36be278964a733e8435d58a7e9a63de278f7501d9`）。对照 `full-scene-final.Qx54gh`。
- **逐帧看** F0 盒底相对桌面、初抓到离桌、桌边到椅边的持物滑移与底盘停稳、椅面承重和开爪，以及 F286–F299 的命令帧。输出每段躯干峰值与限位。
- **通过**须跑满 F0–F299，30 FPS、2500 子步，尾部 14 帧完整执行。冻结哈希一致，底盘先到椅边再下放，椅面承重后实际开爪，独立支撑 ≥0.5 s，共同门槛全部通过，三段躯干俯仰绝对值分别 ≤12°／16°／18°。历史对照为 F242–244 承重、F245 实测开爪、独立支撑 1.800 s、落点误差 0.724 mm。事件帧变化需注明和给出物理证据。

### 7.2 7 原片回归

```bash
out7=$(mktemp -d "$seven/regression-7.XXXXXX")
bash "$seven/run_sample.sh" "$out7" "$ras7" \
  --held-trace "$held7" --grasp-z .009 --open-clearance .018 >"$out7/run.log" 2>&1
sha256sum "$out7/refined/paired_targets.npz" "$ras7/final_scene.glb"
```

- **冻结输入**为同一个 7.mp4、RAS 场景、相机／手物数据、实测夹持记录和上面的标定参数。RAS GLB SHA-256 为 `884abc31ff150c22be4c916148d2c11fbb552fddb454445f138ec177f509de59`。对照 `final-7.LZ8Nhu`。若新生成的 NPZ 哈希不同，逐数组比较帧号、FPS、手物目标和夹爪状态，记录差异后再判定回归。
- **逐帧看** 粉鸭实际离开红布支撑、移动中双指夹持和底盘提前到盘边、蓝盘竖直承重、两指实际打开及盘内位置漂移。对照 F38 初接触、F42 实测抬升、26 帧双指空中搬运和约 0.185 m 底盘路程。
- **通过**须跑满 F0–F112、30 FPS，保留同源薄盘渲染和碰撞。桌边抬起后连续搬运至盘边，蓝盘承重后才开爪，开爪后连续独立支撑 ≥0.5 s，共同门槛全部通过。历史对照为 F93–95 承重、F96 实测开爪、独立支撑 0.532 s、末 15 帧漂移 2.63 mm。

### 7.3 chairbottle 大范围移动抓放

```bash
ef3r="$root/mano_ws/EgoFound3R/outputs/chairbottle"
agile="$root/mano_ws/AGILE/output/chairbottle_v2"
find "$root/3d_ws" "$root/mano_ws" -maxdepth 6 -iname '*chair*bottle*.mp4' -print
cat "$ef3r/state_labels.json"
ls "$ef3r"/camera/traj_c2w.npy "$ef3r"/hands/valid.npy "$agile"/agile_right_targets_592.npz

# 先在当前 shell 设置已核对的 video、first 和 stop。stop 是末帧后一帧。
: "${video:?Set the verified source video path}" "${first:?Set first source frame}" "${stop:?Set exclusive stop frame}"
ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate,nb_frames \
  -show_entries format=duration -of json "$video"
sha256sum "$video" "$agile/agile_right_targets_592.npz"
mkdir -p "$repo/examples/chairbottle"
outcb=$(mktemp -d "$repo/examples/chairbottle/ras-r1.XXXXXX")

# 在项目的 RAS 环境内运行。RAS_ROOT 指向含 mainv3.py 的实际 checkout。
VLM_CHECKPOINT="$root/3d_ws/models/Qwen3.8-27B"
(cd "${RAS_ROOT:?Set RAS_ROOT first}" && python mainv3.py --input_video "$video" \
  --output_path "$outcb/ras" --vggt_model vggt_omega --vlm_checkpoint "$VLM_CHECKPOINT") \
  >"$outcb/mainv3.log" 2>&1
```

先逐帧确认原片有支撑后手物分离。现有 F588–F591 标签只是定位线索。找不到对应视频、无法确认分离或尺度时，写 `BLOCKED` 并列出证据。原片可见分离但其后观察窗不足时，照常交付源窗；续跑另记实测静置结论。mainv3 若遇到已知的 VGGT 环境缺件，按第 6 节已跑通的缓存入口，使用本片自己的地图和选帧。

以本片标定后的相机、重力和米制尺度注册同源 `final_scene.glb`、持物和放置面。保存场景与碰撞变换、重定向源哈希、自由段冻结检查和 AGILE 修改帧。保留自由段原重定向，AGILE 微调抓取和放置接触窗，过渡做平滑，底盘站位和全位姿 IK 复用 R1。此样本的 RAS→R1 注册与打包仍需按第 6 节完成。用 `prepare_full_scene.py` 和 `prepare_pickplace7.py` 作字段参考，按本片真实放置面配置 `mobile_release`，产出以下两个输入再执行。

```bash
sha256sum "$outcb/ras/final_scene.glb" "$outcb/refined/paired_targets.npz"
replay="$outcb/refined_replay"
"$p" "$flow/replay_paired_scene.py" "$outcb/refined" "$replay" \
  --plan "$outcb/refined_ik/ik_plan.npz"
"$p" "$flow/replay_paired_scene.py" "$outcb/refined" "$replay" \
  --render-trace "$replay/exec_trace.npz"
"$p" "$repo/scripts/render_source_and_sim.py" \
  --source "$video" --source-start-frame "$first" --source-stop-frame "$stop" \
  --sim "$replay/four_views.mp4" --out "$replay/source_and_sim.mp4" \
  --panels "Front | PhysX" "Side | PhysX" "R1 wrist | PhysX" "Overhead | PhysX"
"$p" "$flow/review_full_scene.py" "$outcb"
```

- **逐帧看** 原片的相机／物体米制位移和抓放帧，仿真的实际底盘累计路程与首末净位移、速度和朝向、双指空中搬运、夹爪内相对位姿漂移、到位与下放次序、实际支撑和开爪帧。另存重定向目标、AGILE 修正目标与实际末端的叠合误差。
- **通过**须保留原片顺序及自由段目标，在两个真实站位间搬运并先到位再下放。大范围压力测试暂以底盘站位净位移 ≥0.50 m、实际净位移达到计划净位移的 90% 为门槛。须看到实际双指持物离台，搬运段无掉落／脱夹，稳定夹持到首次承重的实测相对平移漂移 ≤10 mm。通过三帧承重开爪和共同门槛，实际开爪后独立支撑 ≥0.5 s。原片的静置窗口不足时，源窗标记观察不足，同一轨迹和物理配置下的续跑可给独立的物理静置判定。源窗训练数据资格仍由原 R1 门槛决定。同步视频只使用原片帧。0.50 m、90% 和搬运滑移阈值是本轮压力测试判据。

### 7.4 没承重不开爪

以通过 7.2 的同一输入做受控反例。在独立运行中把放置目标抬高 65 mm，再重算该用例的 IK。65 mm 大于现有 20 mm 自动找承重的下探上限。保持蓝盘碰撞和原片释放请求。下列替换只作用于本次 Python 进程内的准备脚本，锚点变化时会报错，方便检查脚本版本。

```bash
neg=$(mktemp -d "$seven/no-support.XXXXXX")
"$p" - "$seven/prepare_pickplace7.py" "$ras7" "$root/3d_ws/7.mp4" \
  "$root/mano_ws/EgoFound3R/outputs/pickplace_7" "$neg" \
  --held-trace "$held7" --grasp-z .009 --open-clearance .018 <<'PY'
from pathlib import Path
import sys

script = Path(sys.argv[1])
code = script.read_text(encoding="utf-8")
anchor = "    clearance_start = pick_pad+[0.,-.09,.090]"
if code.count(anchor) != 1:
    raise RuntimeError("Placement target anchor changed")
code = code.replace(anchor, "    seat_pad = seat_pad + np.array([0., 0., .065])\n" + anchor)
sys.argv = [str(script), *sys.argv[2:]]
exec(compile(code, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
PY
"$p" "$flow/replay_paired_scene.py" "$neg/refined" "$neg/refined_replay" \
  --plan "$neg/refined_ik/ik_plan.npz" >"$neg/physics.log" 2>&1
```

- **逐帧看** F93–F112 的释放请求、实测鸭底到盘面距离、双指接触、`chair_vertical_impulse` 对 `chair_load_threshold`、两指的 `q_actual` 与驱动目标。用 `finger_joint_indices` 取实测两指，F90–F92 的中位数作为闭爪参考。
- **通过**须确认 F93–F112 已进入原有释放请求窗口，鸭仍被两指持在盘面上方，每帧有双指接触，目标支撑每帧低于门槛，无桌／盘／地面承重。开爪授权和实际开爪字段均为 `null`，两指均未偏离闭爪参考向打开方向超过 1 mm。反例的 `training_data_pass=false` 属预期结果。若未夹住、未进入释放窗口或仍碰到支撑面，反例构造无效，报告原因与首帧。

### 7.5 7 放下后续跑 1 秒

从本轮通过 7.2 的 `out7` 复制包和 IK，保留源窗，追加 30 个仿真帧。延长轨迹重新执行同一物理入口，确认原 113 帧命令和实测前缀一致，再查看新增时段。

```bash
settle=$(mktemp -d "$seven/settle-1s.XXXXXX")
"$p" "$seven/extend_settle.py" "$out7" "$settle" --settle-frames 30
"$p" "$flow/replay_paired_scene.py" "$settle/refined" "$settle/refined_replay" \
  --plan "$settle/refined_ik/ik_plan.npz" >"$settle/physics.log" 2>&1
```

- **逐帧看** 原片 F0–F112 的命令帧、底盘、关节、物体姿态和开爪时序的对比；新增 S113–S142 的物体三维位置、角度变化、线速度、指爪／盘面接触及盘面独立支撑子步。输出相对 S113 与相对末帧的位移，报告峰值及帧号。
- **通过**须有 113 个源窗帧加 30 个仿真静置帧，追加 250 子步。原片前缀的事件顺序和开爪帧一致，报告逐帧实际位姿差。新增段全程盘面独立支撑，无再碰爪、翻倒、脱离盘面、地面接触或机器人家具碰撞。末 15 帧三维漂移 ≤3 mm、最终平面落点误差 ≤35 mm。历史续跑末 15 帧漂移 11.28 mm，按本判据为失败。新增帧只交独立静置报告或带明确标记的仿真视频；原片对比与训练集保留 F0–F112。

### 7.6 交付

每项给 `PASS / FAIL / BLOCKED`、执行命令、产物绝对路径、首个失败帧或阻塞证据。正向用例交 `source_and_sim.mp4`（左原片右四视图）、独立 `robot_fpv.mp4`、`verdict.json`、两份逐帧 CSV、`exec_trace.npz` 和场景／pair 哈希。反例与续跑交物理日志、CSV、NPZ 和独立判定。保留第一次结果，若修复则在新目录用同一用例和同一门槛复验。

### 7.7 长序列逐次抓放验收

从原片事件提出每次抓取、搬运和放置窗口。场景、尺度和重力在整段共用。按事件重用同一套起始支撑、物体几何、手部补帧质量和可达性检查。遮挡时结合取物前后的可见证据，报告候选支撑在同一 XY 足迹上的高度和净空。证据不足的事件保留具体帧号和原因。接触窗口由样本数据输入，AGILE 修改局部目标，窗外位姿和开口逐帧保留。

整段回放保持连续物理状态。检查器从同一份 trace 验收每次放置，支持显式事件表和失败退出。事件表为 JSON 列表，每行含 `lift`、`request`、`authorized`、`end` 四个源帧字段。各事件区间按源帧排序且不重叠，`authorized` 可为 `null`。授权帧来自物理记录，实际开爪用指关节测量重算。单次抓放默认读取原有 verdict 事件索引。

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
py=/tmp/embodiedgen-local/bin/python
"$py" scripts/analysis/audit_pickplace_trace.py "$run" --events "$events_json" \
  --out "$run/event_audit.json" --require-pass
```

检查器覆盖搬运双指接触和相对滑移、实测开爪、三帧承重、独立支撑、撤手再接触及末段漂移。默认滑移 10 mm、独立支撑 0.5 s、末 15 帧漂移 3 mm，沿用已有压力测试判据。角度变化同时报告。完整交付继续检查场景、限位、落点与视频。

同一检查复核了 ep5、456、7 号及两项反例。456、7 号正向通过。ep5 在撤手时再碰烧瓶，按完整放置检查失败，7 号无支撑和续跑漂移反例也按预期拦下。另用 1,254 帧合成 trace 验证三次放置的事件索引及中间失败隔离。长视频物理资格仍需一段真实包含多次交互的源片连续执行，至少覆盖两次抓放和两次独立放稳。

### 7.8 撤手再接触修复(授权后夹爪钳制)

统一轨迹回归发现 ep5 冻结对照在开爪后 blend 窗内 gripper_target 落回计划闭合值,
闭爪压住倾斜瓶顶(推瓶 18.5 mm,自开爪独立支撑 0.268 s)。修复规则:**授权
(release_ok)后夹爪目标钳制在开爪值(0.045),不再落回计划闭合值**;已应用于共享
replayer、ep5 oven 对照副本与隔离对照副本。456 与 7 号的计划在释放后本就开爪,
钳制为恒等,现存轨迹与验收不受影响。修复后 F303–720 冻结输入重跑:再接触帧
[]、自开爪独立支撑 4.036 s、末 15 帧漂移 0.0 mm,审计 pass。证据与复现命令见
`examples/egoexplore/ep5/withdraw-fix.WS7zy7/DELIVERY.md`。

## 8. R1 双指抓姿与 MuJoCo

源片侧仍由 RAS、EgoFound3R 与 AGILE 给出米制场景、原重定向及局部手物观测。双指抓姿在具体夹持物的局部坐标系用实际 R1 指垫求解。确认的接触窗更新抓取、放置及过渡目标；同一次搬运沿参考物体轨迹传播同一抓姿。

两种物理回放沿用同一份源帧索引、物体与支撑 ID、关节命令和碰撞资产。MuJoCo 用关节名绑定 `jnt_qposadr` 和驱动，双指、开爪和承重从各引擎实际接触读回。file-015 的同帧模型与力学诊断、验收范围和复现命令见 [MuJoCo 接口验收](../../../examples/egoexplore/ep16/file015-support-resume.VCJjTS/mujoco-r1-pipeline/PIPELINE.md)。
