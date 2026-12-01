# ep5 source-to-R1 hand-object mapping readback

## Status

This isolated run produces side-aware MANO-to-R1-pad candidate poses and keeps the original source-frame, mocap row, quality, fill, anchor, tactile, and timestamp fields. It does not replace the calibrated physical grasp targets. The direct contact mapping is blocked because the candidate poses do not agree with the frozen fixture FK and the source contact evidence is not strong enough in the disputed windows.

No shared source file was modified. No new physics replay or contact target was launched.

## What changed

The old diagnostic called `svd_gripper_pose(..., "right")` for both human-hand sides. The new generator passes the observed side. The same right-hand EF3R targets over F427-F498 remain bit-identical to the old output (maximum delta 0). For left-hand frames F499-F685, the side-aware pad orientation differs by 180 degrees from the old wrong-prefix output; computed pad origin changes by median 38.0 mm and P95 76.0 mm. The source side and quality fields remain unchanged.

The robot still uses its right R1 gripper. Human side only chooses the SVD chirality. The verified bottle-frame `T_pad_object` and closed aperture remain fixed through carry.

## Observation windows

| Source frames | Right EF3R coverage | Accepted right anchors | Right tactile | Candidate vs fixed-fixture actual pad |
|---|---:|---|---:|---:|
| 447-467 | 21/21 valid, direct, 21 UV joints; 0 fill | 447, 450, 453, 456, 459, 462, 464, 465 | 21/21 | position median/P95 154.0/167.9 mm; orientation 135.7/140.4 deg |
| 499-520 | 22/22 valid, direct, 21 UV joints; 0 fill | 500, 503, 506, 509, 512, 515, 518 | 6/22 | position 198.1/339.1 mm; orientation 151.4/172.5 deg |
| 584-600 | 17/17 valid, direct, 21 UV joints; 0 fill | 584, 585, 587, 590, 593, 596, 599 | 17/17 | position 307.2/344.1 mm; orientation 171.9/177.9 deg |

These are candidate-versus-executed-fixture differences, not MANO accuracy scores. EF3R 3D-to-2D same-frame reprojection is low (per-window median of frame medians: 0.65, 0.09, and 0.83 px for the right hand), but this is a camera-input consistency check, not an independent world registration holdout.

A separate same-side right-hand registration fit uses accepted overlap frames F374-F405 for training and F408-F426 for holdout, with one proper SE(3), no scale. Holdout pad position improves to 52.68 mm P95, but pad orientation P95 is 94.23 deg (before fit 84.77 deg); the saved diagnostic therefore accepts position-only improvement and rejects a full-pose mapping. The mocap glove reprojection itself is poor (right-hand median/P95 44.40/72.61 px), so this comparison does not establish a calibrated source-to-R1 pose map.

At F509 the left hand has tactile evidence but all 22 left EF3R poses in F499-F520 are filled. The right pose is directly observed, but the independent contact diagnostic reports no right tactile at F509 and the right thumb is more than 34 mm from the flask surface. At F584-F600 tactile persists through visible release, so tactile alone does not authorize release. Keep the frozen object-frame grasp and use the R1 support/load release gate.

## Fixed physical fixture evidence

The reused fixture is `../hoi-module-fixedep.4Uwlnf`. Its Hermite variant interpolates arm/torso joint targets at F499-F520; it is not a wrist-only smoothing result. Both arms used the same calibrated reference, fixed scene, dynamic flask, body limits, and support/load release gate. Trace-level event audit reports carry slip 0.385 mm, bilateral contact through carry, release at F600 after measured support, 4.036 s independent support, and zero drift in the final 15 frames. This validates the fixture/controller path only; it does not validate MANO registration or a new source-derived contact target.

## F509 source projection

`F509_source_both_hands_and_pad_candidates.png` shows exact source RGB, both EF3R hand projections, side-aware pad candidates, and the actual R1 FK pad triad (x red, y green, z blue) reprojected with the same old local-floor camera C/R.

Recorded source-image coordinates (720x368): left candidate pad (307,267), right candidate pad (342,271), actual R1 origin (254,8); actual triad endpoints x=(314,15), y=(234,16), z=(249,-76) for 60 mm axes. The actual R1 triad is at the top edge/outside the source view; this is a readback of the frozen fixture, not an alignment fit.

F509 camera C/R uses the old `camera_mount_local_floor_1` map interpolated from exact RAS keyframes F508/F518 at alpha 0.1. Registration residuals at F508 are 33.37 mm / 2.13 deg and at F518 17.00 mm / 5.11 deg. There is no exact local-floor RAS pose at F509, so the interpolation error there is unmeasured. The separate stage2/full-RAS gauge was not mixed into the old execution route.

## Reproduction

See [RUN_COMMANDS.md](RUN_COMMANDS.md). Inputs and hashes are recorded in `source_map_summary.json`; the candidate NPZ retains the complete F303-F720 source-frame mapping and per-hand quality fields.
