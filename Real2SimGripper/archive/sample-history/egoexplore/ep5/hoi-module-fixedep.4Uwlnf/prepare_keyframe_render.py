#!/usr/bin/env python3
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/hoi-module-fixedep.4Uwlnf")
SOURCE = ROOT / "examples/egoexplore/ep5/contact-replay.qDMqST/ep5/refined"
TRACE = RUN / "hermite/exec_trace.npz"
OUT = RUN / "render_keyframes_with_surfaces"
PACKAGE = OUT / "package"
PACKAGE.mkdir(parents=True, exist_ok=True)
selected_frames = np.array([509, 600], dtype=int)

for name in ("geometry.json", "case_metric.obj", "material.mtl", "material_0.png", "case_collision.obj"):
    p = SOURCE / name
    if p.is_file():
        shutil.copy2(p, PACKAGE / name)

with np.load(SOURCE / "paired_targets.npz") as z:
    full_frames = z["src_frames"].astype(int)
    indices = np.array([int(np.flatnonzero(full_frames == f)[0]) for f in selected_frames])
    package_data = {k: (z[k][indices] if z[k].ndim > 0 and z[k].shape[0] == len(full_frames) else z[k])
                    for k in z.files}
np.savez_compressed(PACKAGE / "paired_targets.npz", **package_data)

names = ["paired_targets.npz", "geometry.json", "case_metric.obj", "material.mtl", "material_0.png"]
if (PACKAGE / "case_collision.obj").is_file():
    names.append("case_collision.obj")
digest = hashlib.sha256()
for name in names:
    digest.update(name.encode())
    digest.update(hashlib.sha256((PACKAGE / name).read_bytes()).digest())
package_sha = digest.hexdigest()

with np.load(TRACE) as z:
    trace_data = {}
    for k in z.files:
        v = z[k]
        if k == "package_sha256":
            trace_data[k] = np.asarray(package_sha)
        elif v.ndim > 0 and v.shape[0] == len(full_frames):
            trace_data[k] = v[indices]
        else:
            trace_data[k] = v
np.savez_compressed(OUT / "hermite_keyframes_trace.npz", **trace_data)
shutil.copy2(RUN / "hermite/verdict.json", OUT / "verdict.json")
metadata = {
    "source_video": "/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4",
    "source_frames": selected_frames.tolist(),
    "source_pair_sha256": hashlib.sha256((SOURCE / "paired_targets.npz").read_bytes()).hexdigest(),
    "sample_package_sha256": package_sha,
    "original_trace_sha256": json.loads((RUN / "hermite/verdict.json").read_text())["trace_sha256"],
    "render": "existing runtime_replay.py render_trace, sliced to exact F509 and F600 states",
    "visual_only_scene_meshes": ["table.obj", "chair.obj", "oven_cavity.obj", "oven_door.obj"],
    "mesh_source": json.loads((PACKAGE / "geometry.json").read_text())["full_scene"]["scene_asset_dir"],
    "physics_or_collider_changes": False
}
(OUT / "render_keyframes_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata, indent=2))

