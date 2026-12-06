# Agent5/6 episode review reproduction

Run from the repository root with the installed R1 simulation interpreter. The stored `hoi4d-plus25` adapter contains the derived pair and variant trace; its media sidecars link to the already rendered A4.1 +25 replay. The frozen adapter contains the exact derived pair plus the source HOI4D Stage0 trace. The derived package is SHA `9b0cead5f936b4b0c6ff3df7e1cfa16e2429d26b2c8f5f7bb1bd17e8b344bd02`; the parent pair is separately retained in `inputs/parent_paired_targets.npz` with SHA `3b18e22f3e9c679130e72192aa1d5aeb8d218d1314e3d49ca5e343e9ce3ab6eb`.

```bash
source pipeline/portable_env.sh
: "${R1_PY:?set the installed R1 simulation interpreter}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

review=outputs/experiments/agent4-1-20261203/followup/episode-review
sample="$review/hoi4d-plus25"
frozen="$review/frozen"
video=inputs/frozen/hoi4d/ZY20210800001_H1_C5_N15_S57_s03_T1.mp4

"$R1_PY" pipeline/agent3/stage2/export_mobile_episode.py "$sample" "$frozen" "$video"
"$R1_PY" pipeline/agent5/test/robotwin/check_mobile_episode.py "$sample/episode.hdf5" --evidence "$sample/evidence" > "$review/readback.json"
"$R1_PY" pipeline/agent6/test/checks/r1_camera_yaw.py > "$review/agent6/r1_camera_yaw.json"
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py "$sample/episode.hdf5" > "$review/agent6/hoi4d_plus25_mounts.json"
# The final command is a negative control: exit 1 is expected for the frozen pre-mount episode.
"$R1_PY" pipeline/agent6/test/checks/check_episode_mounts.py outputs/regression/five-intake-20261202/hoi4d/episode/episode.hdf5 > "$review/agent6/hoi4d_frozen_mounts.json" || test "$?" -eq 1
```

The readback must report `passed`, zero failed checks, and the derived pair SHA above. The new +25 mount check must pass; the frozen original check must fail because its recorded camera axes are 120°/180° from the current URDF mount model. This is an offline model consistency check only. The A4.1 episode remains diagnostic negative: its candidate-quality label is false and the exporter must keep `training_status=not_assessed_by_exporter`.


A4.1 interpretation update: the legacy 16 `premature_transport` flags describe blocked planned motion before transport authorization. Actual measured XY drift across each contiguous transport-lock interval is 1.875198 mm maximum (peak source frame 55), and zero locked rows exceed 5 mm. The quality label uses the corrected measured-drift field; the candidate remains negative because carry slip and torso hard limits fail.
