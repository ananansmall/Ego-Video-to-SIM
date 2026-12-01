# Isolated ep5 hand-object physics A/B

## Scope and provenance

This attempt copies the unchanged file-004 pair and strict IK plan into a fresh directory. Both runs use the same calibrated wrist/object targets, base route and start, registered oven-rack support and black-countertop goal, SAPIEN body limits, and F303–720 source interval. The flask stays dynamic in PhysX.

The only physics-control change in the isolated runner reads the F426 closed command (0.01135 m per finger) and holds it through F599; the existing release gate opens only after three consecutive measured support-load frames. The A/B compares legacy position targets to the existing Hermite joint interpolation at F499–520. The wrist/object reference package itself is byte-for-byte unchanged. A separate render-only branch adds visual-only OBJ surfaces; it does not alter collision shapes or physics.

The raw MANO-derived retarget was retained for readback. Its pose convention has not been validated against the executed R1 pad in this package; raw-to-calibrated differences are registration diagnostics and are not reported as a MANO-following error score.

- Source pair: `examples/egoexplore/ep5/contact-replay.qDMqST/ep5/refined`
- Source pair SHA-256: `96b796e401d5c0e354f7c00e478236d68990a9061c5b72470f35a8894d9ed158`
- Package digest: `c2aba39548ae25037d2bac0135aa43874a4bfa1781f69640a63f37cba15fe84a`
- Frozen plan: `examples/egoexplore/ep5/f509-torso-strict-radfix.local/ik/ik_plan.npz`
- Frozen plan SHA-256: `6353b521e860f5915af8334970171eac943cf1036c96830841ea17f7b49ad2ba`
- Source time: 29.97002997 fps; physics step: 4 ms (250 Hz); 3486 substeps (13.944 s).

## Exact commands

```bash
set -euo pipefail
ROOT=/cto_studio/linzhengan/3d_ws/Real2SimGripper
RUN="$ROOT/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf"
PY=/tmp/embodiedgen-local/bin/python
CODEC=/home/linzhengan/miniconda3/envs/sam3/bin
export PATH="$CODEC:$PATH" IMAGEIO_FFMPEG_EXE="$CODEC/ffmpeg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=5
cd "$RUN"

"$PY" prepare_module_test.py
"$PY" -m py_compile prepare_module_test.py runtime_replay.py analyze_motion.py analyze_substeps.py prepare_keyframe_render.py compose_keyframe_stills.py
bash -n run_physics.sh
bash run_physics.sh

"$PY" audit_ep5_control.py "$RUN/package/paired_targets.npz" legacy hermite > controller_comparison.json
"$PY" "$ROOT/scripts/analysis/audit_pickplace_trace.py" legacy hermite --out event_audit.json --require-pass
"$PY" analyze_motion.py
"$PY" analyze_substeps.py

"$PY" prepare_keyframe_render.py
"$PY" runtime_replay.py "$RUN/render_keyframes_with_surfaces/package" "$RUN/render_keyframes_with_surfaces" --render-trace "$RUN/render_keyframes_with_surfaces/hermite_keyframes_trace.npz"
"$PY" compose_keyframe_stills.py
sha256sum prepare_module_test.py run_physics.sh runtime_replay.py analyze_motion.py analyze_substeps.py prepare_keyframe_render.py compose_keyframe_stills.py RUN_COMMANDS.md package/paired_targets.npz plan/ik_plan.npz legacy/{exec_trace.npz,controller_io.npz,verdict.json} hermite/{exec_trace.npz,controller_io.npz,verdict.json} controller_comparison.json event_audit.json motion_metrics.json substep_wrist_metrics.json experiment_metadata.json render_keyframes_with_surfaces/hermite_keyframes_trace.npz render_keyframes_with_surfaces/render_keyframes_metadata.json render_keyframes_with_surfaces/render_keyframes.json render_keyframes_with_surfaces/F509_source_fourview.png render_keyframes_with_surfaces/F600_source_fourview.png > artifacts.sha256
```

The first launch produced both complete physical verdicts but returned shell status 1 after the second verdict because PowerShell supplied CRLF to the shell file. The saved runner was normalized to LF and `bash -n` then passed. Both physics outputs were independently checked by the trace audits; no physics rerun was needed.

## Results

Both arms passed the trace-level physical audit. Legacy vs Hermite:

- Carry slip maximum: 2.269 mm vs 0.385 mm.
- F509 wrist target error: 107.69 mm / 27.87° vs 66.16 mm / 6.91°.
- F499–520 position-error P95: 105.83 mm vs 82.11 mm; orientation-error P95: 27.18° vs 7.90°.
- Final XY placement error: 2.919 mm vs 1.152 mm.
- Both: bilateral contact 22/22 frames in F499–520, lift F459, support-gated opening F600, 4.036 s independent support, zero final-15-frame drift, no ground or furniture contact, and all torso segments below execution limits.

The 250 Hz FK readback over 200 recorded post-step samples (F498–521, physical 6.508–7.304 s) measured Hermite vs legacy:

- Actual pad acceleration P95: 12,343 vs 28,060 mm/s² (56% lower).
- Actual pad jerk P95: 1.071M vs 6.580M mm/s³ (84% lower).
- Angular acceleration P95: 4,201 vs 16,300°/s² (74% lower).
- Angular jerk P95: 210,396 vs 2.861M°/s³ (93% lower).
- Actual pad speed P95 increased from 1,310 to 1,553 mm/s (19% higher).

Two source-left/four-view Hermite snapshots use exact F509 (carry) and F600 (release) trace states. Their visual-only support meshes come from the same frozen `table.obj`, `chair.obj`, `oven_cavity.obj`, and `oven_door.obj` files used for collision. This is a fixture test with the calibrated ep5 pair, not a newly calibrated MANO registration or full-scene camera validation.

