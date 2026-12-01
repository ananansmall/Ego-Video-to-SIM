# EgoExplore ep5 gravity scene test

## Status

Original RAS Stage1 and Stage2 ran on the same file-004 RGB source and cached VGGT-Omega map. Original Stage2 produced gravity-aligned points and 42 cross-deduplicated instances; after the hand/object guard below, the cached corrected inventory has 45 instances. The corrected Stage3-only retry is waiting for a GPU with at least 22 GiB free. No corrected RAS final_scene.glb exists yet. The first full attempt reached SAM3D texture baking and failed because Ninja was missing from the isolated PATH. After Ninja/nvcc were added to the private PATH, a cached-Stage2 Stage3 retry loaded SAM3D and its first DINO embedder, then failed with CUDA OOM during the second DINO embedder. No shared DDP process was stopped.

Current Stage2 deliverable: scene_assets_stage2_final/ contains source-RGB point geometry, the z=0 floor, and rack/countertop collision slabs. It does not contain oven_cavity.obj or oven_door.obj. The 3-case SAPIEN drop covers only ground, rack, and countertop support; it does not validate F303 oven entry/extraction clearance. Do not treat RAS object labels as accepted dynamic-object results.

## Source and lineage

- Video: /cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4
- Video SHA256: 36a8f86c1c218939f60dd9012d94d0efea7323ac3b6bca8cb6c2ad344bdc8627
- Frozen VGGT-Omega map: /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz
- Map SHA256: 2cd85711f59be01509eb5b4f35790c334eaeb0ddfa8b38a645ef04f229abe9a4
- Map source-frame IDs: [35, 210, 280, 303, 326, 345, 363, 380, 394, 405, 418, 430, 440, 447, 450, 455, 462, 469, 475, 482, 499, 508, 518, 531, 547, 565, 578, 584, 586, 600, 621, 650, 685, 710, 745, 780, 825, 880, 955, 1040]
- RAS snapshot: /tmp/ras-file015.UBAoo8 (commit 88405f964e1ae89b81b8a79977dcb16c623a5f14)
- All outputs are isolated under /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/. The main Real2SimGripper source tree was not changed. The RAS source snapshot under /tmp has local uncommitted changes for this run; the clean guard patch is saved as hand_object_dedup_guard.patch. No push was made.

Stage1 replay reused six actual detection responses for source frames [35, 345, 405, 508, 745, 825], then ran original object mapping, offline CLIP dedup, and relationship functions. Scene JSON SHA256: ebd05555217eafeaa52e11748ecf0963d19ef2e7b8cac749086ba3f93b191e01. The complete offline CLIP model/tokenizer/processor loaded; weight SHA256 99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d. CLIP merged device into machine at 0.90369856 similarity; 21 synonym-only categories became 20. Relationship replay took 68.20 seconds.

## Gravity and metric transform

Original mainv3 Stage2 used stage1_strict / floor+wall alignment. Pre-alignment floor normal was [0.095032841, -0.815552492, -0.570826498], with 55.19212° unoriented tilt from raw +Z; post-alignment residual against +Z was 0°. R and t are saved in ras_stage2_complete/coordinate_alignment.json.

Stage2 geometry is unscaled. For fixture/drop preview only, prior same-video scale 1.6493492836444301 m/raw-unit was applied; this estimate has not been independently calibrated in the new gravity frame. Formula: p_metric = scale * (p_raw @ R.T + t), followed by XY shift [-0.801667302, +0.228600545] m to move rack center to (0, 0.30). Z is unchanged; floor is z=0. See stage2_metric_calibration.json and scene_assets_stage2_final/scene_asset_manifest.json.

A matched-camera projection check is in ras_stage2_complete/camera_reprojection_invariance.json: transforming points and camera poses together preserved projection to max 1.71e-12 pixels; a global z shift of 0.1 raw units with cameras shifted too preserved projection to 5.45e-13 pixels. Reprojection alone does not establish absolute gravity or height. Compared with the old ep5 physical scene, this strict Stage2 floor frame differs in up axis by 3.001539° and its floor anchor maps to -56.21 mm in the old frame; old robot poses need registration before reuse.

## Static scene assets

scene_assets_stage2_final/scene_asset_manifest.json records hashes, bounds, source IDs, transforms, and roles.

- final_scene_world.glb contains same-source RGB point background plus observed rack/counter/cavity/door points. The point cloud is visual only and needs SAPIEN RenderPointCloudComponent with the point shader; it is not collision geometry.
- floor_stage2_z0_visual.glb and floor_stage2_z0_collision.obj are the source-colored z=0 floor patch (two triangles). Median near-floor source RGB was [166, 133, 117].
- table.obj is the oven-rack collider: 8 vertices/12 triangles, watertight, top z=1.054571 m, plane tilt 1.94°, half extents 0.13278 × 0.05740 m, 798 fitted points.
- chair.obj is the locally observed black-countertop landing collider: 8 vertices/12 triangles, watertight, top z=0.725019 m, plane tilt 4.29°, half extents 0.14619 × 0.06671 m, 1,157 fitted points. It is the local visible support patch, not a complete tabletop reconstruction.
- source_rgb_points_stage2_metric_unshifted.ply contains 1,180,800 RGB points. The parent also generated masked_stage2_background/source_background_visual_only.ply, removing 90,301 pre-dedup glove/flask/bottle pixels and retaining 1,090,499; its manifest notes other/missed moving items can remain.

Do not use scene_assets_stage2_corrected/ as the final collider set. Its widened counter used a legacy fixed z-band that selected a higher surface. The final package uses the local support ROIs verified by the drop.

## SAPIEN rigid-body drop

Command:
/home/linzhengan/miniconda3/envs/embodiedgen/bin/python /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/drop_test_sapien_floor.py

The test used PhysX at 1/240 s, gravity [0, 0, -9.81], the z=0 ground and both final OBJ colliders. Dynamic mesh was the same-video prior flask_F509_sam3d_local.glb, scale 0.144260 m/unit, rotated so model local +Y points along gravity +Z. Each object first touched support at 0.1875 s and settled with 0.0 mm motion over the final simulated second:

| Support | Top | Final flask center | Center above support | Contact |
|---|---:|---:|---:|---|
| z=0 ground | 0.000000 m | 0.072088 m | 72.088 mm | ground |
| Oven rack | 1.054571 m | 1.126660 m | 72.089 mm | oven_rack |
| Countertop patch | 0.725019 m | 0.797102 m | 72.083 mm | black_countertop |

Full 0.1 s traces are in drop_test_sapien_floor_results.json. This validates that prior same-video flask mesh against these isolated colliders; it does not validate the current RAS-generated flask instance or a full pick-place action.

## Original RAS Stage2/3 result and hard limit

Cached Stage1 entered original mainv3.main Stage2 on GPU3 and reused the frozen map. Stage2 completed in 812.3 s: 109 pre-cross-category instances, then 42 after original geometric-overlap dedup. The code attempted to load Stage2 CLIP but logged No module named transformers. Source inspection shows cross_category_deduplicate(..., **kwargs) does not read clip_model or clip_processor and computes 3D point-cloud overlap only; Stage2 executed that original algorithm.

Do not trust the original object-level dynamic result. The original overlap pass merged bottle_6 + flask_0 (one-way overlap 1.000), then flask_0 + glove_2 (one-way overlap 0.344); the 42 Stage3 instances had no flask class. The corrected mask cache keeps the bottle_6/flask_0 same-source group under `bottle` and keeps glove instances separate. Stage3.7 output from the original run remains untrusted; the corrected final mesh has not been generated.

ras_gpu03_full/ attempted original mainv3 but its first SAM3D asset failed during texture baking because its isolated PATH omitted Ninja. The private launcher now includes existing /tmp/sam3d-local/bin/ninja (1.13.2) and nvcc (12.4). Cached-Stage2 Stage3 replay loaded SAM3D weights and one DINO embedder, then failed while loading the second DINO embedder. OOM evidence from full_stage3_gpu4.log: GPU total 39.56 GiB, only 66.62 MiB free; RAS parent held 3.93 GiB, shared DDP held 25.23 GiB, and SAM3D worker held 10.31 GiB. No ras_gpu4_stage3_resumed/final_scene.glb was produced; exit code is in full_stage3_gpu4.exit_code.

The retry did not kill or alter shared DDP. The corrected Stage3-only watcher is active and waits for an idle GPU with at least 22 GiB free and utilization below 20%; it reuses the corrected cache and cached floor/wall masks. Do not rerun Stage1/Stage2 or claim a missing final GLB exists.


## Hand/object overlap correction and latest cached resume

The source change is in two shared ReplicateAnyScene merge boundaries in `/tmp/ras-file015.UBAoo8/src/sg_deduplication.py`: `cross_category_deduplicate` and post-generation `deduplicate_3d_assets`. A small `src/category_semantics.py` now holds the existing exact Stage1 body-part set and adds `glove`/gloved-hand aliases for hand/human protection. Stage1 imports the same exact predicate and its prior filtering behavior is unchanged. Both Stage2 point-cloud union and Stage3 mesh-bbox union skip edges between hand/human candidates and other categories before geometry checks. Bottle/flask object aliases still use the original geometry rules. The source patch was generated from clean commit `88405f964e1ae89b81b8a79977dcb16c623a5f14`, is saved as `hand_object_dedup_guard.patch`, and was applied in a clean worktree with `git apply --check`. Patch SHA256: `7c93af7cb90417e16210ae524dadec9975c1037e3a5912d3030b04ff0045ec71`.

The runnable synthetic regression is `test/test_cross_category_dedup_guard.py`. It passes both merge paths: bottle/flask can still merge; flask/glove cannot form a Stage2 transitive group; and coincident bottle/flask/glove meshes leave bottle plus glove after post-mesh dedup. `armchair`, `handbag`, `handle`, and `body_cream` remain non-human categories. Existing `test/test_body_part_filter.py` also passed under the actual Stage1 launcher; the optional real `86_verify` fixture was absent.

The full same-source mask replay used `ras_gpu03_full/_pre_dedup_masks.pkl` (109 candidates), `ras_raw.npz` confidence/source-frame map, original mainv3 candidate builder and cross-category function, and the exact overlap implementation. A cached cKDTree implementation was used for the full pair pass after matching all 12 directional values for the six historically logged hand/object merge edges against Open3D to 1e-10. Results:

| Candidate edge | Original directional overlap | Corrected grouping |
|---|---:|---|
| bottle_6 ↔ flask_0 | 0.221508 / 1.000000 | merged together as bottle_3 |
| flask_0 ↔ glove_2 | 0.343780 / 0.001198 | kept separate |
| glove_0 ↔ machine_4 | 0.003 / 0.562 | separated; machine_4 is a one-frame fragment and is dropped by the unchanged Stage2 minimum-two-frame output filter |
| glove_0 ↔ strap_8 | 0.029 / 0.996 | kept separate |
| glove_0 ↔ strap_9 | 0.037 / 0.997 | kept separate |
| glove_2 ↔ strap_5 | 0.000 / 0.926 | separated; strap_5 is a one-frame fragment and is dropped by the unchanged Stage2 filter |

The corrected pass skipped 420 cross-type candidate pairs. The corrected inventory is 45 instances versus the preserved original 42. Corrected cache SHA256 is `56a4eae185020bd4fa85db454316d9384b6319e58ced66290ffacf09e6c64ae0`; original cache remains at `stage2_resume_cache_pre_hand_guard/dedup_masks.pkl` with SHA256 `2cfe84f9704de03e528238b84d2548f1386957e85efdc74248916c4480ca1d1f`. Bottle_6 covers map rows 21–36; flask_0 is row 36 only, which maps to original video frame 1040. The corrected bottle_3 mask has 1.0 pixel coverage for both source tracks. Glove_0 and glove_2 remain distinct. This establishes mask identity only; it does not certify the RAS-generated object mesh.

`hand_object_scene_lineage_audit.json` verifies the corrected run uses the same source-frame list, R/t, unscaled Stage2 map, existing room masks (190 wall, 300 floor), and the prior fixture transform. `masked_stage2_background/background_manifest.json` excludes raw `glove`, `flask`, and `bottle` masks: 90,301 points removed and 1,090,499 retained from 1,180,800. The metric transform and XY shift match `scene_assets_stage2_final`; Z shift is zero and the collision floor is z=0. The prior PhysX drop results are unchanged and use an older same-video flask mesh, not the RAS-generated mesh. The metric scale remains an estimate and the background cloud is visual-only.

At 2026-11-16 19:53+08:00, no GPU met the 22 GiB free / below-20% utilization threshold; maximum free memory was 15,144 MiB on GPU6 at 92% utilization (GPU3 had 15,000 MiB free at 89%). The watcher PID is recorded in `stage3_ready_watcher.pid`, status in `full_stage3_ready.status`, and watcher stdout in `stage3_ready_watcher_restart.log`. It is active and waiting. At 2026-11-16 19:53:32+08:00 its heartbeat was current, with one watcher PID (608807) and no Stage3 child. The isolated output path `ras_stage3_ready_resumed/` and `final_scene.glb` do not exist yet; no exit code is present. The watcher polls 240 times at 30 seconds (nominal two-hour deadline about 20:53:43+08:00; its stopped interval extends wall time). It will start only the original mainv3 Stage3 path from the corrected cache when capacity is available. Mesh and texture generation remains outstanding.


Current RAS source hashes: `src/sg_deduplication.py` `1f8d91236b25f965c1e4b77b12b90001a95493fdcfcac921a9462954e5739e43`; `src/category_semantics.py` `6f48c6a4a8fc895140093701ef44bc371e551bf6e97a19b21ea194b9f0283112`. These are recorded with the corrected cache provenance and checked by the Stage3 resume preflight.


## Frozen 250 Hz release and merged-scene input preflight

### File-level collision inventory

A fresh file listing of scene_assets_stage2_final/ contains only chair.obj, table.obj, floor_stage2_z0_collision.obj, floor_stage2_z0_visual.glb, final_scene_world.glb, scene_asset_manifest.json, and scene_audit.json. There is no oven_cavity.obj or oven_door.obj collision mesh in the new RAS package. final_scene_world.glb contains same-source RGB points that visually cover rack/counter/cavity/door regions; it is visual-only point geometry and supplies no door/cavity collision surface. The F303 oven approach and F455-F469 extraction path therefore still lacks a verified new-frame door/cavity collider.

The old same-video meshes exist in replay-oven-agile.high/scene_assets/: oven_cavity.obj SHA256 c67433373945fc7987c45e049c96791fba9f382c1aa656f0bff48f76047b1720; oven_door.obj SHA256 0b408e11d4fb6af94b2cf3177e983c9d15ce5d338bd6851a5aa09afdc3fb3eef. They are in the old metric scene frame and are not files in the Stage2 package.

### Isolated old-mesh bridge candidates

Without changing either existing scene directory, both old meshes were transformed into preflight_old_oven_bridge_20261116/. bridge_manifest.json contains input/output hashes, source audit hashes, the exact bridge matrix, geometry counts, and bounds. Rounded T_new_from_old_metric is:

    [[ 0.149994625,  0.987754408,  0.042928345, -0.344891167],
     [-0.988413892,  0.148791665,  0.029983639,  0.221912877],
     [ 0.023229091, -0.046928357,  0.998628128, -0.042352668],
     [ 0.000000000,  0.000000000,  0.000000000,  1.000000000]]

This matrix maps the old metric scene into the new Stage2 metric frame from their shared source-map registrations. Rotation orthogonality max error is 4.44e-16, determinant is 1.0, singular values are [1, 1, 1]; it is a rigid transform with no added scale. Its full rotation is about 81.45 degrees because the scene headings differ; the old/new up direction differs about 3.00 degrees.

| Mesh | OBJ vertex records | Triangles | Trimesh used vertices | Output SHA256 | New observed-bounds comparison |
|---|---:|---:|---:|---|---|
| oven_cavity.obj | 9,039 | 16,976 | 8,923 (same input/output) | 45abc70ab1a33c377cbab3b5de0fefc5acff50de8ba6298858c9801f2410a2e2 | max AABB delta per axis: x 2.93 mm, y 6.30 mm, z 3.20 mm |
| oven_door.obj | 15,335 | 26,222 | 14,523 (same input/output) | 23b37657065722982a3d2aa93e891a4f177f7d1dbbae8efa418a3e71ff61d539 | x 6.34 mm, y 7.02 mm, z 174.34 mm |

All face records and vertex color fields were preserved; every face is a triangle, and the maximum per-vertex rigid-transform error is 2.22e-16 m. trimesh loads the same referenced vertex and face counts before and after. Both input/output OBJ meshes are open (is_watertight=false) surfaces. In particular, the bridged door mesh extends 174.34 mm below the lowest new door point bound, so its hidden lower extent needs source-image review and collision validation; bbox agreement alone is not proof of correct clearance.

These files are isolated preflight candidates, not approved collision assets. They are outside scene_assets_stage2_final/ and have not been inserted into a robot simulation. Before use, verify the old-to-new registration at the source RGB viewpoints and run full-body IK with the door and cavity colliders for the F303 entry, F455-F469 extraction, and door sweep. If those checks fail or the lower door extent is unsupported, rebuild from new source evidence.

### Frozen release pose and unit/up-axis bridge

hoi-release-upright-250hz.mbg1djn_/release_250hz_audit.json records the frozen fixed-scene result: source F604 open, 250 Hz physics, peak horizontal movement 0.795518 mm after both fingers opened, trace SHA256 0ec39f4a0333466e1ccffe7916996f1226fecc9937706ccfd87e3aaff74de3d5. The frozen runtime package pins the old replay-oven-agile.high/scene_assets frame and uses one physical flask actor (case_metric.obj); its geometry.json marks flask_0 dynamic.

Applying the exact bridge to the F604 actor gives center [-0.360010, 0.157003, 0.805859] m. The bottle axis becomes [0.038824, 0.035441, 0.998617], or 3.013 degrees from new gravity +Z. At the bridged F604 pose the lowest body vertex is at z 0.735146 m, 10.127 mm above the new countertop collider top 0.725019 m. Its first low corner lies inside the support rectangle, but the full bottom-ring projection extends beyond its local bounds by about 12.6 mm and 20.2 mm. The frozen robot base trace maps to new-frame z -81.86 mm at source F463 through -55.34 mm at F720; the old planar base poses cannot be pasted onto the new z=0 floor as-is.

The independent zero-speed test hoi-release-upright-250hz.mbg1djn_/new_gravity_release_probe.json confirms the reason to recompute: bridge-only bottle orientation (3.013 degrees tilt) fell off the local patch (408.736 mm peak XY, 0/250 supported final substeps); reorienting the same XY to new gravity and setting bottom clearance produced 0.119216 mm peak XY and 250/250 supported final substeps. This is a flask fixture, not an R1 run. Keep the controller logic; re-solve the release axis, bottom clearance, and base SE2 against the new supports, then rerun physical settling. The frozen 0.795518 mm value remains a result for its original scene and must not be carried over as a new-scene pass.

### GLB and single-actor integration rule

Source audit of /tmp/ras-file015.UBAoo8/mainv3.py:1383-1426 and src/geometry_utils.py:941-967 shows Stage2 applies gravity alignment in raw-map units, and save_final_glb() then exports Z-up geometry as Y-up. The generated RAS final_scene.glb is not a metric Z-up SAPIEN asset. Once it exists, convert GLB Y-up back to RAS Z-up ([x, y, z] = [x_glb, -z_glb, y_glb]), then apply the estimated 1.6493492836 m/raw-unit scale and world shift [-0.801667302, +0.228600545, 0] m. Do not apply a second Stage2 rotation/translation already baked into the GLB node transforms.

For a merged simulation, use the new metric Z-up floor/rack/countertop collision files and an object-free background (masked_stage2_background/source_background_visual_only.ply with the point shader, or a filtered static mesh). Keep a single physical flask actor. Exclude its same-source merged bottle/flask mesh node and glove nodes from static visuals; do not add the flask as a second actor. The generated Stage3 GLB and its node inventory are still pending, so these filter names and mesh origins need final verification before integration. New cavity/door colliders remain the bridged candidates above until full-body clearances pass.

At 2026-11-16T20:24:39+08:00, watcher PID 608807 remained alive and waiting; the largest free GPU had 15,144 MiB on GPU6, below its 22 GiB threshold. No Stage3 child, exit code, or corrected ras_stage3_ready_resumed/final_scene.glb existed. The watcher remains the only queued run; no shared job was stopped or relaunched.
