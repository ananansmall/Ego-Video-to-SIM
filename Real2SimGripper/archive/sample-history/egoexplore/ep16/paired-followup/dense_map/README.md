# Dense map diagnostic

This is a targeted file-015 mapping experiment for the carry and regrasp windows. It does not claim a calibrated scene or successful manipulation.

## Method

```text
20 preserved anchors from the original 50-frame RAS map
+ 29 exact source frames with EF3R metric depth
= 49 VGGT-Omega frames in one inference pass
```

The selected anchor IDs and the exact depth-frame IDs are recorded in [plan.json](plan.json). The 20 anchor frames are outside the original raw-camera holdout set. The new map is aligned to the original RAS coordinates by a similarity transform fit on those 20 anchor camera centers only. `ras_dense_merged.npz` retains the original rows verbatim and adds the 29 transformed rows. The raw VGGT output remains available as `ras_dense_raw.npz`.

## Results

- Exact-frame localization against the dense map: carry window 33/33 (100%; P95 reprojection 2.39 px); regrasp window 22/23 (95.7%; P95 2.83 px). The previous map localized 26/33 (78.8%) and 18/23 (78.3%) on the same sampled windows.
- A 20-anchor map-to-EF3R fit has 20 mm camera-center training RMSE in original map units. On 11 held-out PnP queries, dense-map camera position error is 199 mm median / 303 mm P95 and orientation error is 75° median / 104° P95. The original map baseline gives 174/314 mm and 74°/104°. This does not establish accurate camera tracking.
- Exact SAM3 ID0 object-mask depth ratios to EF3R vary between windows (2.84 m/map-unit median during carry; 1.61 during regrasp), so EF3R object depth does not provide one shared metric scale here.
- The independent MoGe background-depth check reports 1.727 m/raw-RAS-unit; held-out frame P95 depth-error medians are 138 mm and 112 mm for the two windows. This is provisional scale evidence, not contact acceptance.

Full per-frame results are in [dense_map_diagnostics.json](dense_map_diagnostics.json) and [heldout_camera_track.json](heldout_camera_track.json). The separate MoGe report is `../moge_dense_metric_validation.json`.

## Reproduction

Run from the repository root using the isolated RAS environment and VGGT-Omega checkpoint:

```bash
CUDA_VISIBLE_DEVICES=6 \
PYTHONPATH=/tmp/ras-file015.UBAoo8:/tmp/pkg-sam3:/tmp/pkg-sam3d-obj:/tmp/ras-extra \
/tmp/sam3d-local/bin/python examples/egoexplore/ep16/paired-followup/dense_map/run_ras_map_exact.py \
  --video /cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4 \
  --checkpoint /cto_studio/linzhengan/mano_ws/vggt-omega/checkpoints/VGGT-Omega-1B-512/vggt_omega_1b_512.pt \
  --frames-json examples/egoexplore/ep16/paired-followup/dense_map/frames.json \
  --out examples/egoexplore/ep16/paired-followup/dense_map/ras_dense_raw.npz

/tmp/sam3d-local/bin/python examples/egoexplore/ep16/paired-followup/dense_map/verify_dense_map.py
```
