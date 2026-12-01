# Stage 1 contact-window estimation

## Result

`contact_windows_verified.json` is the frozen bundle currently being compiled by Stage 2. Its two object-level groups are:

- `object_interaction_1`, `carry_continuation`: exact observed hand/object association samples from source F2016–2190. The overlapping right- and left-hand samples are grouped as one carry/handover episode. The bundle does not assert an initial closure. Release remains unresolved.
- `object_interaction_2`, `regrasp_candidate`: a later observed interaction from F4302–4416. Nearby per-hand revisits remain proposals within one group; they are not counted as separate grasp/release cycles.

The seven per-hand windows retain exact observed source IDs and object-relative pad targets. Every window is `proposed`, `physically_verified=false`, and `consumable=false`. No release window is emitted because the independent support and post-release evidence do not pass the gates.

The independent source-camera surface probe reports dominant horizontal surface heights as candidates only: 161.6 mm gap at the release-side observation and 119.9 mm before the regrasp. The allowed geometry tolerance is 25.1 mm. These candidate heights do not establish physical support. The local static point-cloud diagnostic in the frozen bundle spans samples across the long occlusion gap; it is not used to authorize any target. `contact_windows_support_qa.json` contains the later diagnostic using only contiguous source observations.

## Provenance and gate rules

- Stage0 trace, frame-error CSV, SAM3 masks, and full EF3R predictions are joined by exact source IDs. Inputs must refer to the same video.
- Only unfilled EF3R hand observations are used to form hand poses. Missing observations split per-hand windows; no interpolated hand pose becomes contact evidence.
- 2D fingertip overlap with the SAM3 object mask is labeled as image proximity, not physical contact.
- `T_object_pad` is a robust object-relative estimate from observed samples. Opposed mesh contact points are geometric candidates. Neither is an accepted grasp.
- `baseline_sha256` hashes the Stage0 trace used for the run. Stage2 should require explicit review before changing any `status` to `accepted`.

## Reproduction

Run the self-check and planner on dgx56:

```bash
P=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
E=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16
$P "$E/stage1-planning/plan_contact_windows.py" --self-test
$P "$E/stage1-planning/plan_contact_windows.py" \
  --trace "$E/stage0-replay/stage0_trace.npz" \
  --mesh "$E/stage0-replay/bottle_metric.glb" \
  --frame-errors "$E/stage0-replay/render_v2/stage0_frame_errors.csv" \
  --sam3-track "$E/paired-followup/identity_sam3_full_windows" \
  --scene-points "$E/stage0-replay/scene_points_clean.npz" \
  --ef3r "$E/full_video/ef3r/inference_output.pt" \
  --provenance "$E/stage0-replay/stage0_provenance.json" \
  --hand-projection "$E/source-reprojection/both_hands_evidence.json" \
  --support-probe "$E/source-reprojection/surface_probe.json" \
  --out "$E/stage1-planning/contact_windows.json"
```

`--support-probe` is optional. The self-check covers multiple contact intervals, splitting at missing observations, and rejecting invalid scale or unsupported targets. On the frozen input it passed; Python compilation passed; output QA confirmed exact source IDs, finite candidate transforms, unresolved release, and no consumable target.
