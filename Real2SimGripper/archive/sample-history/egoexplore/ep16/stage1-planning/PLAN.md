# Stage 1 contact-window planning

**Goal:** Produce source-indexed, proposed object-relative grasp windows from frozen Stage 0, SAM3, and EF3R evidence; never present proposals as physical verification.

**Approach:** One small Python planner joins exact source frame IDs, uses only explicitly observed hand/object samples for contact evidence, finds continuous episodes with missing samples breaking intervals, derives a robust object-relative pad pose from observed samples, and reports independent support and confidence checks. Geometry gates reject non-finite or non-positive scale and implausible support alignment. Output uses `windows[]` entries with `window_id`, `object_id`, `source_frames`, `contact_evidence_frames`, `status`, `physically_verified`, `T_object_pad`, and `grip`.

**Inputs:** `stage0-replay/stage0_trace.npz`, `stage0-replay/bottle_metric.glb`, `stage0-replay/render_v2/stage0_frame_errors.csv`, `paired-followup/identity_sam3_full_windows/tracks.csv`, full-window masks, static scene points, and full-video EF3R predictions.

**Outputs:** `stage1-planning/contact_windows.json`, a compact evidence report, and one runnable synthetic self-check covering separated contacts, missing observations, and invalid metric scale.

**Constraints:** Source IDs are read from inputs; no hand-entered frame windows, object labels, or grasp poses. The observed source range starts after an earlier hold, so it must not invent an initial closure. Candidate geometry remains proposed until Stage 3 physics validates contact, load-bearing release, and settled support.

**Verification:** Run the synthetic self-check, then execute the planner on the frozen artifacts. Verify every `contact_evidence_frames` entry is in the exact observed intersection and every transform is finite; confirm output intervals split at absent observations and invalid scale produces no consumable target.
