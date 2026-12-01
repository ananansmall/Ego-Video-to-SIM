"""Prepare exact reviewed views for native textured A/B rendering."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

stage, fit, out = map(Path, sys.argv[1:])
data = json.loads(fit.read_text())
match = np.array(data["source_frames"], dtype=int)
shared = data["shared_axis_mask_fit"]["all_views_diagnostic"]
out.mkdir(parents=True, exist_ok=False)
with np.load(stage / "stage0_trace.npz", allow_pickle=False) as frozen:
    source = frozen["src_frames"]
    ids = np.searchsorted(source, match)
    if not np.array_equal(source[ids], match):
        raise ValueError("The frozen reproject trace does not have the reviewed source frames")
    sample = {key: frozen[key] for key in frozen.files}
    sample = {key: value[ids] if key != "object_depth_anchors" and value.ndim and len(value) == len(source)
              else value for key, value in sample.items()}
    np.savez_compressed(out / "before.npz", **sample)
    rigid = np.eye(4)
    rigid[:3, :3] = shared["R_world_object"]
    rigid[:3, 3] = shared["t_world_object_m"]
    sample["T_world_object"] = np.broadcast_to(rigid, (len(match), 4, 4))
    np.savez_compressed(out / "after.npz", **sample)
with (stage / "render_v2/stage0_frame_errors.csv").open() as stream:
    source_rows = csv.DictReader(stream)
    with (out / "joint_rows.csv").open("w") as target:
        writer = csv.DictWriter(target, fieldnames=source_rows.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in source_rows if int(row["source_frame"]) in match)
mesh = trimesh.load(stage / "bottle_metric.glb", force="scene")
mesh.apply_scale(shared["scale"])
mesh.export(out / "shared_bottle_candidate.glb")
