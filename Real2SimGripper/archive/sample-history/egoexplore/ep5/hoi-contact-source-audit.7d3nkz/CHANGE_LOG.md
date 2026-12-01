# Change log

## 2026-11-16

- Added an isolated EP5 F447–467 source contact audit with exact video/EF3R/tactile frame joins, direct right J0/J4/J8 provenance, same-frame object-pose candidates, flask-local geometry, nearest-triangle distances and source-frame projections.
- Prepared the exact-source F467 AGILE input from the existing MANO fit, source SAM3 candidate, same-frame hand-independent flask fit, camera intrinsics and metric depth. The native Parser/Dataset input contract passed.
- Attempted native one-frame AGILE HOI refinement at original and reduced raster settings. Both reached PyTorch3D Phong shading but OOMed before any optimizer iteration completed; no optimized output or R1 target was produced.
- Kept shared source, frozen calibrated pair, bottle-frame carry grasp, and accepted upright-release run untouched.

- Completed the full F467 native AGILE run using the pixel cap, 24 depth layers and 12,000 faces per bin; recorded zero bin overflows and the optimizer outputs/readback/overlay. Updated the verdict to no-go for target integration because fingertip-to-mesh distances worsened and valid contact samples fell from 4,016 to 276. The source-only fit and readback projection IoU disagreement is documented as a camera/render consistency limit.
- Updated `CONTACT_AUDIT.md`, `RUN_COMMANDS.md`, `PLAN.md`, `CHANGE_LOG.md`, and `artifacts.sha256`. No shared source, frozen pair, or source data was changed.


## [2026-11-16] F467 native AGILE contact run completion

**Type**: Diagnostic run and documentation update  
**Impact**: Isolated `examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz` artifacts only.

### Modified and generated files

- `CONTACT_AUDIT.md` — replaced the stale pre-optimizer failure verdict with the complete capped-run measurements and no-go target decision.
- `RUN_COMMANDS.md` — added the exact reproducible capped command, renderer settings, and readback command.
- `PLAN.md` — recorded the completed optimizer run and failed contact evidence gate.
- `f467_agile_contact_readback.json` — added optimizer completion, memory, projection consistency, and integration-gate fields.
- `F467_AGILE_before_after_contact_overlay.jpg` — same-source before/after image with corrected valid-contact counts.
- `agile_f467_contact/run_cap262144_f24_bin12000_gpu6.log` and `agile_f467_contact/f467_agile_contact_readback.log` — full run and readback logs.
- `agile_f467_contact/opt_result_cap262144_f24_bin12000_gpu6/` — completed one-frame AGILE output, config, aligned object/hand arrays and mesh/texture artifacts.
- `artifacts.sha256` — refreshed hashes for the source audit, exact input, run scripts, outputs, report and overlay.

### Verification

- Native AGILE completed 200 hand, 800 object, and 800 hand-object alignment iterations at 362×720, 24 faces per pixel, and 12,000 faces per bin with zero bin overflow warnings.
- Readback confirms valid z-buffer contact pixels decreased 4,016→276 and raw EF3R fingertip-to-mesh distances worsened from 23.30/12.42 mm to 42.81/47.88 mm; no new target was accepted.
- `sha256sum -c artifacts.sha256` verified all listed artifacts. No shared source, frozen pair, or source data was changed.
