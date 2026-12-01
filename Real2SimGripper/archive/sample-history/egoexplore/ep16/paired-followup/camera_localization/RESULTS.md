# file-015 paired follow-up: camera/depth audit

## Scope and provenance

- Source: EgoExplorer episode_000016 / `file-015.mp4`, 6,079 decoded frames at 30 fps. Frozen source metadata and hash remain in `../full_video/source.sha256`.
- Repro runs are isolated under `camera_localization/`; frozen RAS, EF3R, Stage2, SAM3, and baseline outputs were not modified.
- White-cap association comes from native SAM3 ID 0 in `../identity_sam3_depthlinked/`. The tracker contains 96 visible masks across 133 exact sampled source frames, including F2103 and F4326. The same bottle is visually confirmed in both windows; there is no continuous mask through the occlusion gap and no interpolation.
- Original hand evidence in `../../full_video/RESULTS.md` starts after the first grip: at F1755 the bottle is already held. This audit does not claim an initial autonomous closure at F2004.

## Camera localization

The camera poses are PnP solutions in frozen RAS map coordinates. The masked-camera pass excludes the exact SAM3 bottle mask from query features and excludes RAS mobile bottle/cup/beaker/glove feature masks from map anchors. Its source schedule is derived from `tracks.csv` and the window JSON.

| Map / method | Window | Localized | P95 reprojection | Camera-to-tracker held-out center P95 |
| --- | --- | ---: | ---: | ---: |
| Original 50-row map, masked | Carry F2004–F2196 | 38/47 | 3.01 px | 64.6 mm (free Sim3) |
| Original 50-row map, masked | Station/regrasp F4250–F4430 | 34/44 | 3.30 px | 133.7 mm (free Sim3) |
| Dense 49-row map, all-anchor PnP | Carry F2004–F2196 | 33/33 | 2.39 px | 273.1 mm at shared MoGe background scale |
| Dense 49-row map, all-anchor PnP | Regrasp F4290–F4424 | 22/23 | 2.83 px | 83.5 mm at shared MoGe background scale |

The dense PnP queries have better image-space coverage, but do not produce a calibrated metric camera trajectory. A free single-scale fit to the dense-map poses gives 61.6 mm overall held-out P95 (66.4 mm carry, 30.0 mm regrasp); the fixed shared background scale gives 269.8 mm overall (273.1/83.5 mm). Both exceed the 50 mm acceptance gate. The original masked-camera free-Sim3 held-out P95 is 81.9 mm overall (64.6/133.7 mm). These are diagnostics, not calibrated candidate arrays.

## Same-frame depth and scale

The same persistent SAM3 ID 0 mask was compared at exact source frames F2103 and F4326. The dense RAS map and native MoGe depth use the same RGB frames. EF3R depth is also measured at these exact source frames. No temporal interpolation is used.

| Depth source | Carry scale at F2103 | Regrasp scale at F4326 | Held-out regrasp error using carry scale | 50 mm gate |
| --- | ---: | ---: | ---: | --- |
| EF3R metric depth / dense RAS object depth | 2.047 m/RAS unit | 1.161 m/RAS unit | 142.2 mm median absolute; 184.2 mm P95 | Fail |
| Native MoGe v2 / dense RAS object depth | 2.566 m/RAS unit | 2.942 m/RAS unit | 61.1 mm median absolute; 69.6 mm P95 | Fail |

The independent MoGe background-region fit improves substantially: its shared scale is 1.7266 m/RAS unit, with carry/regrasp background medians 1.7527/1.7266 (about 1.5% apart). However, held-out background depth P95 remains 138.1 mm in carry and 111.8 mm in regrasp, and the exact white-cap object-mask holdout is still 69.6 mm P95. The object-scale discrepancy remains above the 50 mm gate even though the background scale is consistent.

The frozen full-video EF3R comparison shows object-scale drift: carry-trained held-out bottle P95 is 185.9 mm at F4326 and 184.6 mm at F4380. Two bounded native EF3R short runs were then evaluated using exact lossless crops. Their carry-trained bottle P95 improves to 64.8 mm at F4326 and 83.0 mm at F4380, but the carry anchor F2103 itself has 173.2 mm P95 error. The short-run background proxy P95 is 99.8 mm at F4326 and 89.0 mm at F4380. Thus the short clips improve cross-window object scale consistency over full-video inference, but they do not pass the 50 mm per-frame calibration gate. The frame-level results are in `../short_ef3r_independent_depth.json`; all inference outputs are isolated and the full-video output was not modified.

## Other object evidence

The native textured SAM3D candidate in `../bottle_sam3d/` is a camera anchor at F4284 (silhouette IoU 0.7935; model/mask depth medians 0.4008/0.4029 m). It does not resolve cross-window metric alignment. Its held-out static mask IoUs are 0.390 at F4269, 0.782 at F4296, and 0.527 at F4311.

## Decision

The source provides the same bottle identity across two visible interaction windows, and camera PnP coverage is useful for diagnostics. The short EF3R recalculation improves regrasp bottle scale consistency, but its carry anchor and static background residuals still exceed 50 mm; the dense-map camera-to-tracker test also fails. No calibrated multiwindow AGILE pair or physical replay is produced. Do not claim an initial closure from the current windows: the object is already held in the first observed carry evidence.

## Reproduction

Run from `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/full_video` on dgx56:

```bash
/home/linzhengan/miniconda3/envs/agile-optim/bin/python -u paired-followup/localize_dense.py \
  --video /cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4 \
  --ras-map ../paired-followup/dense_map/ras_dense_raw.npz \
  --windows paired-followup/windows.json --out paired-followup/dense_camera_localization.json \
  --step 6 --top-anchors 20

/home/linzhengan/miniconda3/envs/agile-optim/bin/python -u paired-followup/localize_masked_keyframes.py \
  --video /cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-015.mp4 \
  --ras-map ras/ras_map/ras_raw.npz --ras-masks ras/_pre_dedup_masks.pkl \
  --sam3-tracks /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/paired-followup/identity_sam3_depthlinked/tracks.csv \
  --sam3-mask-dir /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/paired-followup/identity_sam3_depthlinked \
  --windows paired-followup/windows_camera.json --step 1 --top-anchors 20 \
  --out paired-followup/masked_camera_localization.json
```

The EF3R crops use source frames 2053–2162 (carry; exclusive trim end 2163) and 4276–4385 (regrasp; exclusive trim end 4386), extracted separately with `ffmpeg -vf trim=start_frame=LO:end_frame=STOP,setpts=PTS-STARTPTS,format=yuv420p -c:v ffv1`. Source-to-crop framemd5 hashes match for all 110 YUV420 frames in each crop. The `depth_frame_indices` intersect the dense-map schedule at source F2103 for carry and F4326/F4380 for regrasp; the source/local maps are in `ef3r_short_native/source_frame_map.json`. Each run used the native checkpoint and `--input-fps 30 --global-stride 5 --chunk-seconds 2 --no-save-overlay --no-overlay-frame-images`, on GPU3 (carry) and GPU5 (regrasp). Outputs/logs and native summaries are in `ef3r_short_native/`. Full numerical details are in `dense_map_camera_tracker_validation.json`, `same_object_depth_dense_map_validation.json`, `same_object_depth_moge_dense_validation.json`, `../moge_dense_metric_validation.json`, and `../short_ef3r_independent_depth.json`.
