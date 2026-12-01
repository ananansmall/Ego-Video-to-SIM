# EP5 source gate

This readback is isolated from the shared scene/source and does not apply the HOT3D transform fit to EP5.

## Source path

The current EgoFound3R stream is 3D decoded `joint_xyz_cam` in the exact source-frame index. The candidate builder transforms each 21-joint pose to the local-floor world frame and generates the R1 pad candidate from `J0`, `J4` (thumb tip), and `J8` (index tip). It does not use the HOT3D `wrist_xform` translation. The existing right candidate through F427–498 is byte-for-byte pose-equivalent in the saved target matrices to the prior dense right path.

The old mocap `right_wrist` stream is native only through F427; frames F428 onward are filled. It cannot provide a direct wrist-based contact target for F447–467. At the first hand/object window, EgoFound3R has direct J0/4/8 on all 21 frames, but a wrist point is still not a gripper pad origin.

## Contact gate

| Source window | Evidence | R1 candidate vs executed pad | Decision |
|---|---|---|---|
| F447–467 | Right hand direct 21/21; tactile 21/21; same-frame 2D reprojection median 0.654 px | Position P95 167.861 mm; orientation P95 140.396° | Fails source→R1 pose gate. Candidate is marked unsafe. |
| F499–520 | Right direct 22/22 but tactile only 6/22; at F509 right has no tactile and thumb is >34 mm from the flask. Left tactile 22/22, but left EF3R is filled 22/22 (0 direct). | No valid source hand switch or new contact target. | Keep fixed bottle-frame grasp through carry. |
| F584–600 | Left direct 15/17 and right direct 17/17; tactile continues through the visible release | No source-only release gate. | Open only on measured R1 support/load. |

For F447–467 the generated candidate pad center is 105.418 mm median from decoded J0; the executed R1 pad is 164.353 mm median from J0. Treating a wrist point as the pad origin would therefore change the target by a large amount, and the proper J0/4/8 candidate still disagrees with the executed pad pose.

A same-side right-hand rigid registration improves held-out position but not full pose: on frames 408, 411, 414, 417, 419, 420, 423, 426, pad position P95 is 52.684 mm after fit while pad orientation P95 is 94.225°. This does not calibrate a contact axis.

## Disposition

No new EP5 contact target passes. Preserve the frozen `T_pad_object` and closed grip during carry; use measured R1 support/load to release. The independently run upright-seat C remains the accepted mechanical improvement, with source wrist and object input unchanged before F592.

Data: `ep5_source_gate.json`. The F509 source image and coordinates remain in [`hoi-source-map.9cR4ka/F509_source_both_hands_and_pad_candidates.png`](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-source-map.9cR4ka/F509_source_both_hands_and_pad_candidates.png).
