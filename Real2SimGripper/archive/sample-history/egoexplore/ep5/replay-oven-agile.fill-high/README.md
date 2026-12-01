# ep5 hand fill and AGILE integration

This run uses the F303–720 source timeline, frozen ep5 V2 and the existing oven collision scene. All artifacts in this directory are isolated from the frozen runs.

## Reproduce the preflight

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/replay-oven-agile.fill-high
py=/tmp/embodiedgen-local/bin/python
ef=/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/ee5_oven
v2=../replay-next.e5kCas/refined/paired_targets.npz
$py export_hand_provenance.py "$ef/inference_output.pt" "$ef/hands/valid.npy"   ../replay-oven-agile.stageb-high/frame_mapping.csv .
$py build_dense_pad_reference.py > build_dense_pad_diagnostic.log
$py audit_f427_registration.py
$py check_contact_package.py "$v2" "$v2" hand_provenance.npz   baseline_contact_contract.json --window 402 456 --window 567 590
```

The contract command above is a negative control and must exit 2. Its windows are test inputs. Contact windows for a real run come from evidence on the source frames.

- `export_hand_provenance.py` joins the inference masks and accepted H-rate anchors on original source frame and hand side. The NPZ and CSV preserve fill mode, raw and accepted anchor counts, rejection bits and nearest accepted frames. A metric-valid interpolated row may still carry a fill flag.
- `build_dense_pad_reference.py` attaches those fields to its diagnostic output and labels each selected camera row as an accepted anchor, a temporal estimate, or a flagged fill. Its hard switches deliberately reproduce a rejected reference. Use its output only to diagnose sources.
- `audit_f427_registration.py` uses accepted, unfilled right-hand H anchors with matching native mocap IDs. It fits a proper rigid transform on earlier rows and scores later holdout frames. F427 itself has an interpolated mocap row and no accepted H anchor. A source correction requires held-out support.
- `segment_F578.py` and `fit_F578_pose.py` produce an exact F578 SAM3 mask and a metric silhouette fit using the shared-scale flask. The fitted mask is observation evidence for seating pose. Fingertip proximity is a diagnostic and contact needs its own validation.

## Measured result

- F427 corrected registration is recorded in `f427_registration_diagnostic.json`. Position improved to 32.39 mm while orientation was 43.75 degrees. Held-out orientation p95 rose from 84.77 to 94.23 degrees. The full-pose gate failed.
- `audit_f499_f520_contact.py` joins source frames, L4 tactile and hand quality. Its CSV and JSON preserve the full interval. `f509_left_mocap_corroboration.py` adds independent native glove reprojection onto the F509 RGB. Tactile and the visual or native glove geometry did not yield a qualified R1 contact anchor. The same-scale sparse flask fit is archived in `handoff_object_pose_candidates.json`.
- The run stopped before AGILE integration and did not produce a new F303–720 replay. `frozen_inputs_audit.json` records preserved V2, oven reference and pickplace7 hashes.

## Integrate after the evidence passes

1. Generate an approved continuous pad reference with per-frame quality. Fit same-side source transforms only when holdout residuals support them. Use reliable RAS/mocap camera calibration, model wrist versus fingertip error separately, and keep source IDs.
2. For the human handoff, establish an R1 pad-to-flask transform from verified grasp contacts. Keep that transform and jaw command through carry and compose it with the validated flask trajectory. The tested `build_object_frame_carry.py OBJECT_TRACK CONTACT_ANCHOR OUTPUT_NPZ` accepts source-indexed `T_world_object` plus per-frame `pose_verified`, and a verified anchor with `T_world_pad` and `grip`. Record hand sides and tactile events as source evidence. Validate the resulting pad steps before IK.
3. Use the existing native AGILE Runner on exact mapped source IDs in the grasp and place windows. Keep the calibrated flask scale. A place observation must predate separation and agree with the flask pose and support. The 456 wrapper has an index-times-three rule and needs an explicit source-frame mapping for this ep5 sequence. The 456 carry refiner applies weights over the entire carry and cannot directly enforce two local windows.
4. Write the verified reference and the locally optimized trajectory to the pair file. Keep weight zero at both ends of each window and all outside frames. Reuse the existing rotation interpolation and preserve pad and jaw arrays exactly at zero weight. `check_contact_package.py` validates those invariants, requires a real edit in each window and lists position, rotation and jaw increments at the joins. The contract checker has passed synthetic in-window and out-of-window tests.
5. Feed the qualified pair into the existing R1 full-body IK and PhysX runner using the frozen oven scene. Compare per-frame target and executed pad pose, robot and flask clearance, finger contacts, object motion relative to the pad, consecutive table load, measured opening and settling. Render the original source on the left and four PhysX views on the right, plus the independent right wrist, from the same trace.
