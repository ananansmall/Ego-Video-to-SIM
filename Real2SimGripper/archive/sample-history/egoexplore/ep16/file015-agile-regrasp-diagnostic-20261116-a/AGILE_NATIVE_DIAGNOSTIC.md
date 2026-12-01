# File 015 native AGILE regrasp diagnostic

## Scope

This isolated run executes native AGILE on the exact source frames F4326 and F4338 (local frame IDs 0 and 1). These are source-backed right-hand visual-contact diagnostic frames. The contact window gate in `agile_result_no_dino/scene_input.json` is explicitly limited to F4326/F4338. Both `support_for_initialization` fields are null. This does not establish tactile right-hand contact, physical rack support, release, or an accepted R1 trajectory.

Inputs were prepared from the source-camera RGB, exact-frame MoGe depth, SAM3 object masks, boxed native WiLoR outputs, Stage0/RAS poses, and the metric textured object asset. The WiLoR boxes came from the observed EgoFound3R right-hand boxes at 1920x970. No synthetic joints were used.

## Run

Prepared data: `seq_native/`, `seed_aligned/`, `frames_map.json`, `windows_entry.json`.
Native log: `agile_native_retry.log`.
Output: `agile_result_no_dino/`.

To rerun the same native refinement while preserving the completed output, use a fresh output directory:

```bash
A=/cto_studio/linzhengan/mano_ws/AGILE
REPO=/cto_studio/linzhengan/3d_ws/Real2SimGripper
RUN=/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep16/file015-agile-regrasp-diagnostic-20261116-a
PY=/home/linzhengan/miniconda3/envs/agile-optim/bin/python
cd "$A"
PYTHONPATH="$A" "$PY" "$RUN/refine_agile_windows.py" \
  --map "$REPO/examples/egoexplore/ep16/paired-followup/dense_map/ras_dense_merged.npz" \
  --geometry "$RUN/seed_aligned/geometry.json" \
  --seed-aligned "$RUN/seed_aligned" \
  --config "$RUN/config_ep16.json" \
  --windows "$RUN/windows_entry.json" \
  --frames-map "$RUN/frames_map.json" \
  --output "$RUN/agile_result_replay"
```

The generated effective options are recorded in `agile_result_no_dino/config.json`: DINO/object-feature loss disabled, object scale frozen at 1.0, stride 1, 18 hand iterations and 32 object iterations per frame, and contact/hand-object relative-pose losses enabled only for the declared evidence frames. Contact begins at iteration 4. The retry loaded both frames, then saved the aligned textured mesh, object poses, MANO parameters, camera arrays, optimization videos, and contact point clouds.

## Result and limitations

The run completed and all numeric arrays in the aligned NPZ exports are finite. Both object stages exhausted their iteration budgets. The contact loss was finite and nonzero, but the gradients were unstable:

| Source frame | Contact loss, first logged iteration to last | Maximum logged rotation / translation gradient norm |
| --- | ---: | ---: |
| F4326 | 1.1837 to 1.0637 | 9.85e8 / 5.65e9 |
| F4338 | 1.5462 to 1.5640 | 2.45e9 / 5.56e9 |

The first logged contact-loss value is iteration 5 and the last is iteration 31. The F4338 loss increases slightly across this range. These results are a diagnostic optimization only and do not validate contact acceptance.

The RAS common-pair depth corrections applied to the raw object-pose seeds were -116.746 mm at F4326 and +19.096 mm at F4338. After that correction, the seed camera-z values were 0.160858 m and 0.265385 m; the exported optimized camera-z values were 0.192749 m and 0.257790 m, shifts of +31.891 mm and -7.595 mm. Object scale remained 1.0.

Evidence limits remain: the right tactile L4 counts at F4311/F4326/F4338 were 0/0/0, and support geometry at the cyan rack is unconfirmed. Do not interpret this output as a physically accepted regrasp or release simulation.
