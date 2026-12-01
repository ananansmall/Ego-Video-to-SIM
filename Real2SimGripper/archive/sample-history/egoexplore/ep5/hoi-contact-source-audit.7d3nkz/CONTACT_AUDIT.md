# EP5 source contact audit — F447–467

## Result

The exact source frame, right-hand identity, direct EF3R joints, RGB camera model and tactile row are joined for each inspected keyframe. Same-source RGB evidence supports right-hand contact with the same flask during extraction at F460, F462 and F467. It does not establish that the human thumb/index tips directly pinch the flask neck: the glove and reflections obscure the contact patch, and the inferred flask neck axis is not directly visible in these frames.

The exact F467 input was prepared and read through AGILE's native Parser/Dataset path. After diagnosing the actual render size and increasing raster bin capacity, a capped native run completed the hand, object, and hand-object alignment stages (200/800/800 iterations). It wrote optimized outputs and a same-source before/after readback. The output fails the contact evidence gate: thumb/index nearest-mesh gaps increase, valid z-buffer contact samples fall, and the final object mask overlap does not improve in the AGILE renderer. This is a completed module diagnostic, not a calibrated R1 run or an accepted target.

No shared source, frozen calibrated pair, bottle-frame carry grasp, or accepted upright-release physics run was changed.

## Source and frame evidence

Source video: `file-004.mp4`, SHA-256 `36a8f86c1c218939f60dd9012d94d0efea7323ac3b6bca8cb6c2ad344bdc8627`. Exact video frame ID equals the EF3R timeline index; each reported frame also joins the tactile row by exact `video_frame_index`. Right-hand J0/J4/J8 are direct, non-filled decoded camera-space joint centers (J0 wrist, J4 thumb tip, J8 index tip). They are not skin surface points or R1 pad origins.

| Source frame | Right J0/J4/J8 direct | Right anchors | Right J4–J8 span | Flask fit IoU | J0/J4/J8 to nearest flask triangle | Source reading |
| --- | --- | ---: | ---: | ---: | --- | --- |
| F447 | yes | 1 | 51.04 mm | 0.901 | 87.9 / 22.9 / 1.9 mm | Both hands near the partially occluded flask; fit gives pose candidates, not a verified fingertip contact patch. |
| F450 | yes | 2 | 45.87 mm | 0.934 | 77.5 / 19.1 / 13.8 mm | Same limitation; object pose is a same-frame visible-strip silhouette fit. |
| F455 | yes | 0 | 62.79 mm | 0.939 | 99.5 / 12.7 / 8.9 mm | Glove/reflection obscure exact finger-to-flask contact. |
| F460 | yes | 0 | 90.66 mm | 0.679 | 70.5 / 24.7 / 15.7 mm | Right hand and flask co-move during extraction; pose uses a partial same-frame convex-hull silhouette fit. |
| F462 | yes | 2 | 98.89 mm | unavailable | unavailable | Right glove wraps and co-moves with the flask; right L4 tactile has 7 active zones. No same-frame flask pose is available, so no interpolation or 3D tip distance is reported. |
| F467 | yes | 0 | 97.70 mm | 0.905 | 105.0 / 23.3 / 12.4 mm | Right hand and flask co-move; source overlay places decoded tip centers near visible flask silhouette, but the neck axis is inferred from the partial fit. |

Across the audited F447–467 window, right J0/J4/J8 are direct rather than filled; eight frames have accepted EF3R anchors. L4 tactile zone counts increase from 5 to 7 on the right and 2 to 4 on the left. This supports a right-hand/object contact identity for extraction, not a precise neck contact location. The source image and projected landmarks are in [F447_F467_contact_source_reprojection.jpg](F447_F467_contact_source_reprojection.jpg).

The fixed flask mesh's long axis and narrow end are inferred from its geometry. Nearest-triangle distances above measure unsigned distance from decoded joint centers to the mesh; they are not distances from finger skin. Several lower-IoU silhouette alternatives at F447/F450/F455 move the inferred pose enough to reduce these distances substantially, confirming that a source-only silhouette does not uniquely determine the hidden contact geometry. The frame-by-frame candidates, local coordinates, camera axes, reprojection errors and input hashes are in `contact_source_audit.json`.

## F467 AGILE input contract

The input reuses the parent-prepared same-frame right MANO fit at `agile-F467-source-fit.npsxwiys/seq_mano_right`; it was not re-fit here. That fit reports 6.57 mm marker residual, 1.94 / 6.51 / 4.51 mm J0/J4/J8 input residuals, and a 97.70 → 92.40 mm J4–J8 span.

The object mask is the existing SAM3 `f467` candidate 6. The fixed-scale, hand-independent source flask silhouette fit has IoU 0.904946. The source RGB, camera intrinsics, camera-from-object transform, and metric-scaled RAS depth are recorded in `agile_f467_contact/input_manifest.json`. AGILE's native Parser/Dataset read found one RGB, hand mask, object mask, depth, MANO data and object pose at the expected 970×1920 size.

The candidate is an AGILE initialization input only. The 97.7 mm human tip-center span is not a target R1 finger-pad aperture; the frozen R1 bottle-frame contact readback has a 35.337 mm pad contact span and is retained as the independently measured robot grasp anchor.

## Native optimizer outcome

The first two native attempts are retained as failed memory diagnostics:

- Original renderer settings (512 image size, 48 faces per pixel), GPU3, PyTorch per-process fraction 0.25: failed in PyTorch3D Phong shading while requesting 342 MiB.
- Reduced settings (384 image size, 24 faces per pixel, 960 faces per bin), GPU6, fraction 0.25: still rendered the input at 1920×970 because the renderer used the source dimensions; it OOMed requesting 512 MiB. It also emitted coarse-bin overflow warnings in its later capped variant, so that output is not used for acceptance.

The successful isolated run used the same one-frame F467 right-hand input, fixed metric bottle, object mask, K, object contact objective and scale=1.0. It set `AGILE_RENDER_MAX_PIX=262144`, DINO/MANO local paths, offline Hugging Face mode, GPU6, and a 0.22 PyTorch memory fraction. The native renderer telemetry confirmed 362×720, 24 faces per pixel, `max_faces_per_bin=12000`, and zero bin-overflow warnings. The complete run reached 200/200 hand iterations, 800/800 object iterations, and 800/800 hand-object alignment iterations. It saved `aligned/object_poses.npz`, `aligned/optimized_mano_joints.npz`, `aligned/optimized_mano_verts.npz`, `aligned/mano_transforms.npz`, the textured `aligned/object_mesh.obj`, and the contact point cloud under `agile_f467_contact/opt_result_cap262144_f24_bin12000_gpu6/`. Peak PyTorch allocation was 7,058,358,272 bytes; peak reserved memory was 7,807,696,896 bytes. Object scale was explicitly frozen at 1.0, including AGILE's post-object alignment stage.

The fixed-mesh and z-buffer readback compares the same hand and exact source frame before and after object refinement:

| Measurement | Before object refinement | After AGILE refinement |
| --- | ---: | ---: |
| Raw EF3R J4/J8 nearest-triangle distance | 23.30 / 12.42 mm | 42.81 / 47.88 mm |
| Final MANO J4/J8 nearest-triangle distance | 19.53 / 12.44 mm | 38.69 / 44.87 mm |
| Native valid z-buffer contact pixels | 4,016 | 276 |
| Hand-occludes-object pixels | 2,360 | 0 |
| Object-occludes-hand pixels | 1,656 | 276 |
| Native z-buffer contact loss | 0.32369 | 0.32086 |

The contact loss changes by only 0.00283 while the valid contact sample count drops by 93%. The optimizer's logged hand-object alignment contact loss starts at 1.4667 and is 4.2076 at iteration 799. Those progress values are AGILE's internal loss and are not the same normalization as the before/after z-buffer readback.

The optimized object pose moves 91.27 mm and rotates 13.25° with scale fixed. The readback's AGILE-rendered mask IoU is 0.4993 before and 0.4418 after. The independent source-only silhouette fit reports 0.904946 at F467, so the different IoU values reveal a renderer/camera projection consistency discrepancy; do not treat these absolute IoUs as directly comparable or as a standalone calibrated metric. Within the readback's same render path, the final overlap is lower. The visible before/after overlay is `F467_AGILE_before_after_contact_overlay.jpg`.

The optimizer did run successfully, but its output moves both decoded fingertip centers farther from the fixed flask surface and leaves far fewer valid contact pixels. AGILE's one-frame optimizer cannot validate the hidden neck patch from this source: the right-hand/flask contact identity is visible, but the glove and reflections obscure the exact human contact point, and the long/narrow bottle axis is a mesh-PCA inference. This result is not a usable new R1 target.

## Decision

- Keep the source-confirmed right-hand contact identity and exact frame provenance.
- Keep the existing F459–591 bottle-frame carry grasp and accepted upright-release pair unchanged; the 35.337 mm R1 pad contact span remains the independently measured robot grasp anchor.
- Do not convert human J4/J8 into R1 pad targets, and do not integrate this F467 AGILE result. Its optimization worsened point-to-triangle fingertip proximity and reduced valid contact pixels; there is no source-supported neck contact patch or axis and no physical A/B for this target.
- The F467 native input and optimizer pipeline are now verified through full completion. The remaining gate is source-supported neck geometry/contact and an isolated physical A/B after a target passes that source gate.
