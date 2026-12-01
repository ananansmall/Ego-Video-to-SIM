## [2026-11-16] Isolated ep5 hand-object physics A/B

**Type**: Verification / simulation experiment  
**Scope**: `examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf` only

### Files and artifacts

- `package/`: byte-identical copy of the frozen refined source pair and its object/collision assets.
- `plan/ik_plan.npz`: copied strict F303–720 plan; package digest matches the copied pair.
- `runtime_replay.py`: isolated runner copy; holds the F426 closed aperture through F599 until the existing measured release gate, and adds visual-only OBJ actors only in `render_trace()`.
- `prepare_module_test.py`, `run_physics.sh`: reproducible isolated setup and A/B launch.
- `audit_ep5_control.py`, `controller_comparison.json`, `event_audit.json`, `baseline_event_audit.json`, `baseline_verdict.json`: copied audit helper and A/B/baseline trace evidence.
- `legacy/`: physics log, execution trace, controller I/O, per-frame CSVs, verdict, and contact audit for the position-target arm.
- `hermite/`: matching physics outputs for existing Hermite control in F499–520.
- `analyze_motion.py`, `motion_metrics.json`: source-to-physical time mapping, frame-rate pad tracking/motion, and constant-aperture readback.
- `analyze_substeps.py`, `substep_wrist_metrics.json`: SAPIEN FK from recorded 250 Hz qpos/commands and measured wrist acceleration/jerk.
- `prepare_keyframe_render.py`, `compose_keyframe_stills.py`, `render_keyframes_with_surfaces/`: exact F509/F600 trace slices, existing trace renderer output, source-left/four-view stills, and render metadata. The visible table, countertop, oven cavity, and oven door are visual-only actors loaded from the same OBJ files as the frozen colliders.
- `experiment_metadata.json`, `RUN_COMMANDS.md`, `artifacts.sha256`: pair/plan provenance, exact command record, and checksums.

### Verification

- Python compilation passed for all isolated scripts; `bash -n run_physics.sh` passed after converting the transferred shell file to LF.
- Pair and plan copies compare byte-for-byte with their frozen inputs; copied pair digest matches the strict plan.
- `audit_ep5_control.py` and `audit_pickplace_trace.py --require-pass` passed for both arms.
- Both runs completed F303–720 (3486 physics substeps / 13.944 s), preserved closed targets at 0.01135 m per finger from F426–599, opened at the measured F600 gate, supported the object independently for 4.036 s, and had zero final-15-frame drift or unexpected ground/furniture contact.
- The rendered F509/F600 composites were visually checked after adding the collider OBJ surfaces. Source-frame and output hashes are recorded.

### Scope limits and notes

- Hermite reduced F499–520 measured pad jerk P95 by 84% and angular jerk P95 by 93% versus legacy; pad speed P95 rose by 19%. Full measurements are in `substep_wrist_metrics.json`.
- The raw MANO-derived and executed pad references have large pose offsets in this frozen package. They are recorded as registration diagnostics only; this run does not claim calibrated MANO-following accuracy.
- The first SSH shell invocation returned status 1 after both complete physics verdicts because its PowerShell-fed shell file contained CRLF. The file was normalized to LF and syntax-checked; both traces then passed independent audits. No physics rerun was needed.
- No shared source, baseline output, root `CHANGE_LOG.md`, or project documentation was changed. The existing project learning already records the CRLF issue; no project-level reflection was added. The `code-graph` CLI is not available on dgx56.

