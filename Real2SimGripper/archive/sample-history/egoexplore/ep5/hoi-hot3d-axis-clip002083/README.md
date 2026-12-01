# HOT3D wrist-axis and EP5 source gate audit

This isolated audit confirms a concrete HOT3D MANO coordinate issue and separately records the EP5 contact gate. It does not change the shared Real2SimGripper source, the frozen pair, or RAS output.

## HOT3D result

Input: local curated HOT3D clip `clip-002083.tar`, 150 frames at 30 Hz, with left/right MANO and UmeTrack poses, camera calibration/extrinsics, hand visibility boxes, and images. The full clip SHA-256 and camera calibration payloads are saved in `hot3d_wrist_axis_audit.json`.

The clip schema defines `mano_pose.wrist_xform[0:3]` as axis-angle and `[3:6]` as the translation input to the MANO decoder (`official_code/hot3d_toolkit/hot3d/clips/README.md:93-104`). With the official local MANO layer and the licensed local left/right models, decoded raw landmark J0 is **not** that translation input:

| Side | J0 minus `wrist_xform` translation | Frozen J0→UmeTrack holdout translation P95 | Orientation P95 |
|---|---:|---:|---:|
| Left | `[-93.649, +6.004, +6.136] mm` | `1.371 mm` | `0.997°` |
| Right | `[+93.650, +6.004, +6.135] mm` | `5.797 mm` | `7.306°` |

The J0 offset is constant across the 150 decoded frames to within `0.00013 mm` per side. A single per-side rigid wrist map fitted on frames 0–49 and frozen on frames 50–149 gives the holdout results above. Using the six-vector translation directly instead yields raw same-frame translation P95 `93.074 mm` left and `106.349 mm` right; a frozen rigid fit from that wrong origin leaves `74.321 mm` left and `157.863 mm` right. The map is a MANO↔UmeTrack representation check, not an R1 calibration.

The official decoder receives the six-vector’s last three values as `smplx.transl` (`ManoHandDataProvider.py:57-72`, `mano_layer.py:135-156`). The numeric check decodes the official MANO raw landmark ordering with `joint_mapper=None`; output J0 is the wrist root, and fingertip vertices are appended as thumb index 16 and index index 17 (`mano_layer.py:172-206`). This confirms the dataset transform origin and decoded J0 are distinct points for this clip.

## Axes, sides, and camera

The archive has independent left and right pose records and same-frame camera transforms. Left hand visibility is modeled in `1201-1` and `214-1` for all 150 frames; right visibility is modeled in `1201-2` for all 150 and in `214-1` for 92 of 99 boxed frames. This preserves the right hand in its own stream rather than substituting the left hand.

Camera extrinsics are `T_world_from_camera`; the audit uses the inverse for world-to-camera. With the Aria convention documented by official `render_3d.py:59-62` (`+Z` forward, `+Y` down, `+X` right), all 1,426 same-side visible MANO/UmeTrack wrist samples have positive camera depth and world-camera round-trip error is zero. Negating camera +Z makes all 1,426 samples negative. Applying `T_world_from_camera` forward as if it were world-to-camera still produces positive depth for 89.1% of points, so depth sign alone cannot reject a transform-direction mistake; the wrong path has median 275 mm / P95 832 mm 3D position error.

The raw camera calibrations are FISHEYE624. The report stores each full 15-parameter calibration and `K` assembled from its first four parameters; no pinhole-only image reprojection claim is made. `hand_crops.json` poses are virtual, reoriented crop cameras: their origins match the raw camera origins, while orientation differs by about 97° median. They are not used as raw camera extrinsics. Camera timestamps are also preserved: `1201-1`/`1201-2` are 58,737–115,164 ns after the reference timestamp; `214-1` is the reference.

Swapping sides is a strong negative control: held-out MANO-to-opposite-side UmeTrack translation P95 is 542–610 mm, with orientation P95 177.7–179.1°. This is a same-frame side/chirality check, not independent 2D finger-label validation; the clip provides amodal boxes and visibility metadata, not annotated 2D finger joints.

## EP5 gate

The HOT3D J0 finding is **not** transferred into EP5. The existing EP5 EgoFound3R candidate already reads 3D decoded `joint_xyz_cam` and uses same-frame J0/J4/J8 after camera-to-local-floor transformation. The old mocap `right_wrist` stream is native only through F427 and filled thereafter, so it cannot replace the direct right-hand candidate at F447–467.

At F447–467, right J0/J4/J8 are direct for all 21 frames with tactile evidence on all 21; the candidate still misses the executed R1 pad by P95 `167.861 mm` and `140.396°`. Its 2D reprojection is good, which does not validate the source-world→R1 pose. F499–520 remains blocked: right is direct 22/22 but tactile is present only 6/22; at F509 it has no tactile and its thumb is over 34 mm from the flask. Left has tactile 22/22 but EF3R is filled 22/22 and direct 0/22. At F584–600 tactile persists through the visible release and cannot authorize release.

The independent upright-seat physical run at [`hoi-release-upright.gq0rgtuc`](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-release-upright.gq0rgtuc) is the accepted release correction: the event audit passes with max carry slip 1.187 mm (baseline 0.385 mm, below the 10 mm limit); support carries F601–603 before F604 opens; tilt 10.003°→0.391°; peak lateral motion 23.716→0.631 mm; final drift 0; end coordinate error 2.113 mm. That run leaves the pre-F592 actual source wrist/object and input unchanged.

See [`EP5_SOURCE_GATE.md`](EP5_SOURCE_GATE.md) for the concise contact window table and [`hot3d_mano_j0_decode.json`](hot3d_mano_j0_decode.json), [`hot3d_wrist_axis_audit.json`](hot3d_wrist_axis_audit.json) for full machine-readable measurements. The F509 visual overlay is kept in the existing isolated source-map folder: [`F509_source_both_hands_and_pad_candidates.png`](/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-source-map.9cR4ka/F509_source_both_hands_and_pad_candidates.png).

## Scope limit

The HOT3D clips are not the EP5 capture. This audit provides a reproducible HOT3D decoder/frame-convention check only. It does not supply EP5 hand/object contact targets or certify R1 axes. Preserve the fixed bottle-frame `T_pad_object` and closed grip through carry; open on measured R1 support/load. AGILE new contact geometry remains gated on its own same-frame object and executed-pad evidence.
