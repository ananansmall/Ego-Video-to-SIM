# HOI4D +25 mm seat-IK C episode

`hoi4d-plus25/episode.hdf5` is the Agent5 export from the corrected continuous seat-IK C replay. The adapter was assembled from that replay's trace, verdict, handoff check, camera poses, and rendered media. It uses the derived +25 mm package whose SHA is `9b0cead5f936b4b0c6ff3df7e1cfa16e2429d26b2c8f5f7bb1bd17e8b344bd02`; the source parent SHA is recorded separately in `labels.json` and `hoi4d-plus25/evidence/compose.identity.json`.

The C trace SHA is `ae5ae88ccf64fc67bf1255ae4a3ae30e94a15063a1e752258ca65c39357244f4`. It differs from A and B and matches the trace in `followup/seat-ik/hoi4d/plus25/physics/`. The augmentation receipt supplied the `[25, 0]` mm shift. The helper checked the augmentation's parent pair, parent trace, source video, and derived pair hashes before assembling the adapter.

## Results


- Agent5 export and readback passed: 94 checks, 0 failures, 269 rows. The HDF5 pair and trace hashes match the derived package and C replay.
- Agent6 camera yaw and head/wrist mount checks passed. No registered source-camera labels were supplied, so source camera imagery is not claimed.
- The object settled on the table. Release authorization was at source frame 177, measured opening at frame 179, and the validated one-second rest covered frames 186–200. Goal displacement error was 3.402 mm.
- Measured carry slip was 5.557 mm. The 16 blocked plan-motion rows are reported separately from measured locked-base drift: max 1.875 mm, with 0 locked rows over 5 mm.
- Robot-support and gated self-collision counts were zero. Mechanical joint limits passed. The recorded torso angles exceeded the evaluation reference while planning used a soft cost. The candidate quality label is false, and `training_positive` remains null. The HDF5 exporter wrote `training_status=not_assessed_by_exporter`.

The 10 mm carry-slip cutoff is a pilot reporting rule and did not change the physics configuration. No hardware logs were used.

## Reproduce from the checkout root


```bash
source pipeline/portable_env.sh
: "${R1_PY:?set the installed R1 simulation interpreter}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

review=outputs/experiments/agent4-1-20261203/followup/episode-seat
sample="$review/rebuild-example"
physics=outputs/experiments/agent4-1-20261203/followup/seat-ik/hoi4d/plus25/physics
variant=outputs/experiments/agent4-1-20261203/placement/hoi4d/plus25/package
parent=inputs/frozen/hoi4d/package
parent_trace=outputs/regression/five-intake-20261202/hoi4d/episode/evidence/multicontact_trace.npz
stage0=inputs/frozen/hoi4d/stage0_trace.npz
video=inputs/frozen/hoi4d/ZY20210800001_H1_C5_N15_S57_s03_T1.mp4

"$R1_PY" pipeline/agent5/prepare_derived_episode.py \
  --output "$sample" \
  --physics-dir "$physics" \
  --variant-package "$variant" \
  --parent-package "$parent" \
  --parent-trace "$parent_trace" \
  --stage0-trace "$stage0" \
  --source-video "$video"
"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$sample" "$sample/frozen" "$video"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$sample/episode.hdf5" --evidence "$sample/evidence"
"$R1_PY" pipeline/agent6/test/checks/r1_camera_yaw.py
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$sample/episode.hdf5"
```

Use a new, empty output directory for each build. The helper rejects outputs inside the variant package and rejects registered source-camera poses; those require calibration inputs this adapter does not provide. For another replay, pass its physics directory, variant package, matching source package/trace, Stage 0 trace, and source video. The shift is read from the package's `augmentation.json`, never passed as a hard-coded value.
