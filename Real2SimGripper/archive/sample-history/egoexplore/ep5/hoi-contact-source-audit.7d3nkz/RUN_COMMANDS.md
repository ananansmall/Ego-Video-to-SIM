# Reproduction commands

All generated artifacts and attempted AGILE outputs are under:

`/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz`

The following commands reproduce the read-only source audit, exact F467 input contract, initial OOM diagnostics, and final capped native optimizer run. All outputs are isolated in the audit directory.

## Source evidence

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
/home/linzhengan/miniconda3/envs/embodiedgen-local/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/audit_source_contact.py
```

## Prepare and validate exact F467 AGILE input

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
/home/linzhengan/miniconda3/envs/agile-optim/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/prepare_f467_agile_contact.py
```

The preparation reuses the existing F467 MANO fit, source RGB, SAM3 candidate 6, same-frame flask pose fit, camera intrinsics and metric depth. It does not resegment or change shared code.

## Native single-frame AGILE attempts

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
CUDA_VISIBLE_DEVICES=3 /home/linzhengan/miniconda3/envs/agile-optim/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/run_agile_f467_contact.py > examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/agile_f467_contact/run.log 2>&1
CUDA_VISIBLE_DEVICES=6 /home/linzhengan/miniconda3/envs/agile-optim/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/run_agile_f467_contact_r384.py > examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/agile_f467_contact/run_r384_f24.log 2>&1
```

Both wrappers set the PyTorch per-process memory fraction to 0.25 and use the same source frame, right hand, object mask, object pose, object-contact setting and frozen object scale. The second lowers raster settings to 384/24/960. Both attempts failed before optimization output; their logs and saved configs are under `agile_f467_contact/`.

## Verification

```bash
/home/linzhengan/miniconda3/envs/agile-optim/bin/python -m py_compile examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/*.py
sha256sum examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/{contact_source_audit.json,F447_F467_contact_source_reprojection.jpg,agile_f467_contact/input_manifest.json}
```

For the accepted frozen R1 physical baseline, see `examples/egoexplore/ep5/hoi-release-upright.gq0rgtuc` and the separate 250 Hz audit. This source-contact audit did not modify that pair or its traces.


## Complete capped native F467 optimizer run

The renderer had to receive the native `AGILE_RENDER_MAX_PIX` cap because the prior nominal 384 size was overridden by the 970×1920 input. This command preserves the exact source frame, intrinsics, metric object, contact objective, and 24 z-buffer layers while sizing the renderer and camera intrinsics together. The bin capacity is high enough for all combined mesh faces; the run emitted zero overflow warnings.

```bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
CUDA_VISIBLE_DEVICES=6 AGILE_RENDER_MAX_PIX=262144 DINO_MODEL_PATH=/cto_studio/linzhengan/mano_ws/GENMO/weights/dinov3-vitl16 HO3D_MANO_ROOT=/cto_studio/linzhengan/mano_ws/AGILE/data/MANO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/linzhengan/miniconda3/envs/agile-optim/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/run_agile_f467_contact_cap262144_f24_bin12000.py > examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/agile_f467_contact/run_cap262144_f24_bin12000_gpu6.log 2>&1
/home/linzhengan/miniconda3/envs/agile-optim/bin/python examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/analyze_f467_agile_output.py
```

The wrapper freezes object scale in both the object optimization and post-object hand alignment stage, enables `object_contact_loss`, keeps 24 faces per pixel, sets `max_faces_per_bin=12000`, and applies a 0.22 PyTorch memory fraction. The output is `agile_f467_contact/opt_result_cap262144_f24_bin12000_gpu6/`; renderer, GPU-memory and zero-overflow telemetry are in its run log. The readback JSON and before/after overlay are at the audit directory root. The optimized result is diagnostic only and does not alter an EP5 pair.
