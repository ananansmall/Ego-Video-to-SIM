# ep5 F509 子步控制对照

冻结 `contact-replay.qDMqST/ep5` 的执行包和 IK。物理从 F303 连续跑到 F720，步长 4 ms。控制改动覆盖 F499–520，I/O 记录覆盖 F498–521。控制器三组对照沿用同一套增益、底盘、夹爪和放置逻辑，F499–520 的帧末关节目标一致。控制改变后的落座轨迹可以因实测间隙反馈而改变。

```bash
set -euo pipefail
ROOT=/cto_studio/linzhengan
REPO="$ROOT/3d_ws/Real2SimGripper"
EP5="$REPO/examples/egoexplore/ep5"
RUN="$EP5/f509-runtime.Pn0YDH"
BASE="$EP5/contact-replay.qDMqST/ep5"
OVEN="$EP5/replay-oven-agile.high"
PY=/tmp/embodiedgen-local/bin/python
VID="$ROOT/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4"
CODEC=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="$CODEC:$PATH" IMAGEIO_FFMPEG_EXE="$CODEC/ffmpeg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$RUN"
python3 build_ep5_control_runner.py "$OVEN/replay_paired_scene.py" runtime_replay.py
for mode in legacy velocity hermite; do
  mkdir -p "$mode"
  "$PY" runtime_replay.py "$BASE/refined" "$mode" \
    --plan "$BASE/ik/ik_plan.npz" --arm-control "$mode" 2>&1 | tee "$mode/physics.log"
done
"$PY" audit_ep5_control.py "$BASE/refined/paired_targets.npz" legacy velocity hermite \
  > controller_comparison.json
"$PY" "$REPO/scripts/analysis/audit_pickplace_trace.py" legacy velocity hermite \
  --out event_audit.json --require-pass
"$PY" runtime_replay.py "$BASE/refined" hermite --render-trace hermite/exec_trace.npz
"$PY" "$REPO/scripts/render_source_and_sim.py" --source "$VID" \
  --source-start-frame 303 --source-stop-frame 721 \
  --sim hermite/four_views.mp4 --out hermite/source_and_sim.mp4
sha256sum hermite/{exec_trace.npz,controller_io.npz,source_and_sim.mp4,robot_fpv.mp4} \
  > hermite/artifacts.sha256

SOLVED="$EP5/f509-corrected-yaw.local"
mkdir -p combined
"$PY" runtime_replay.py "$BASE/refined" combined \
  --plan "$SOLVED/ik/ik_plan.npz" --arm-control hermite 2>&1 | tee combined/physics.log
"$PY" audit_ep5_control.py "$BASE/refined/paired_targets.npz" \
  legacy velocity hermite "$SOLVED/physics" combined > all_comparison.json
"$PY" "$REPO/scripts/analysis/audit_pickplace_trace.py" \
  legacy velocity hermite "$SOLVED/physics" combined --out all_event_audit.json --require-pass
"$PY" runtime_replay.py "$BASE/refined" combined --render-trace combined/exec_trace.npz
"$PY" "$REPO/scripts/render_source_and_sim.py" --source "$VID" \
  --source-start-frame 303 --source-stop-frame 721 \
  --sim combined/four_views.mp4 --out combined/source_and_sim.mp4 \
  --panels "Front | PhysX" "Side | PhysX" "R1 wrist | PhysX" "Overhead | PhysX"
sha256sum combined/{exec_trace.npz,controller_io.npz,source_and_sim.mp4,robot_fpv.mp4} \
  > combined/artifacts.sha256

STRICT="$EP5/f509-torso-strict-radfix.local"
mkdir -p combined_strict
"$PY" runtime_replay.py "$BASE/refined" combined_strict \
  --plan "$STRICT/ik/ik_plan.npz" --arm-control hermite > combined_strict/physics.log 2>&1
"$PY" audit_ep5_control.py "$BASE/refined/paired_targets.npz" combined_strict \
  > combined_strict/comparison.json
"$PY" "$REPO/scripts/analysis/audit_pickplace_trace.py" combined_strict \
  --out combined_strict/event_audit.json --require-pass
"$PY" runtime_replay.py "$BASE/refined" combined_strict --render-trace combined_strict/exec_trace.npz
"$PY" "$REPO/scripts/render_source_and_sim.py" --source "$VID" \
  --source-start-frame 303 --source-stop-frame 721 \
  --sim combined_strict/four_views.mp4 --out combined_strict/source_and_sim.mp4 \
  --panels "Front | PhysX" "Side | PhysX" "R1 wrist | PhysX" "Overhead | PhysX"
sha256sum combined_strict/{exec_trace.npz,controller_io.npz,source_and_sim.mp4,robot_fpv.mp4} \
  "$STRICT/ik/ik_plan.npz" > combined_strict/artifacts.sha256
```

`controller_io.npz` 每条记录包含物理步前后的关节状态、物体姿态，发送的臂、躯干、底盘和夹爪目标，以及物理步测得的接触冲量。旧控制在视频帧开始时下发关节位置。速度前馈模式保留该位置，新加从规划节点估计的速度。Hermite 模式在子步更新位置和速度，窗口两端的速度目标归零。

| 指标 | 旧控制 | 速度前馈 | Hermite |
|---|---:|---:|---:|
| F509 位置误差 mm | 110.87 | 49.66 | 71.13 |
| F509 姿态误差 ° | 28.03 | 5.75 | 6.85 |
| F499–520 位置 P95 mm | 109.06 | 77.12 | 86.50 |
| 窗内双指接触帧 | 22/22 | 22/22 | 22/22 |
| 搬运相对位移 mm | 1.51 | 3.69 | 0.32 |
| 最终落点 XY 误差 mm | 1.53 | 6.14 | 1.16 |
| 开爪后水平峰值位移 mm | 24.92 | 31.53 | 23.64 |

旧控制 trace SHA 与历史烘箱基线逐字节一致。Hermite 版本 F597–599 承重、F600 开爪，独立支撑 4.036 s，末 15 帧漂移 0 mm，场景级验收通过。此为仿真子步控制测试，保留了实时 I/O 供检查。

修正规划单独回放时，F509 为 108.26 mm / 27.90°，滑移 2.27 mm，落点 2.89 mm。修正规划叠加 Hermite 时，F509 为 67.05 mm / 6.97°，F499–520 位置 P95 为 83.64 mm，双指 22/22，搬运滑移 0.26 mm，落点 1.14 mm，开爪后水平峰值 23.68 mm。F597–599 承重后 F600 开爪，独立支撑 4.036 s，末 15 帧漂移 0 mm。用 `all_comparison.json` 和 `all_event_audit.json` 核对五路完整物理结果。

最终版本 `combined_strict` 保持 F499–520 之外的底盘及关节规划逐元素一致，并保住规划躯干角度上限 19° / 21° / 21°。F509 为 66.16 mm / 6.91°，窗口位置 P95 82.11 mm，峰值在 F507 为 84.71 mm。双指 22/22，滑移 0.26 mm，落点 1.22 mm，开爪后水平峰值 23.77 mm。F600 开爪后独立支撑 4.036 s，末 15 帧漂移为零。实测躯干各段峰值 19.33° / 20.94° / 25.14°，低于执行限位 22° / 26° / 26°。
