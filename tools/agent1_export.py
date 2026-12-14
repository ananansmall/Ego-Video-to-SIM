"""Export the same Omega reconstruction used by mainv3, before world alignment."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_destination(output):
    ras = Path(output).resolve()
    if ras.name != "ras" or (ras.exists() and any(ras.iterdir())):
        raise ValueError("Use a fresh RUN/ras directory")
    for name in ("ras_map", "agent1_manifest.json", "registration"):
        if (ras.parent / name).exists():
            raise FileExistsError(ras.parent / name)


def save_raw(output, video, ids, data):
    folder = Path(output).resolve().parent / "ras_map"
    folder.mkdir()
    arrays = dict(source_frames=np.asarray(ids, dtype=np.int64), w2c=data["extrinsics"],
                  K_mean=data["intrinsic"], depth=data["depths"], rgb=data["colors"],
                  confidence=data["world_points_conf"], points=data["world_points"])
    if len(ids) < 2 or np.any(np.diff(ids) <= 0):
        raise ValueError("Invalid decoded frame indices")
    for key, array in arrays.items():
        if key != "K_mean" and len(array) != len(ids):
            raise ValueError(f"Frame count mismatch: {key}")
    tmp = folder / "raw.partial.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.rename(folder / "ras_raw.npz")
    (folder / "source.json").write_text(json.dumps(dict(
        video=str(Path(video).resolve()), video_sha256=digest(video), source_frames=ids)))


def publish(output, video, glb):
    ras = Path(output).resolve()
    root = ras.parent
    source = json.loads((root / "ras_map/source.json").read_text())
    if Path(glb).resolve() != ras / "final_scene_stage5.glb" or digest(video) != source["video_sha256"]:
        raise ValueError("Mismatch in Stage 5 scene or source video")
    graph = json.loads((ras / "relations_scene_graph.json").read_text())
    paths = ["ras_map/ras_raw.npz", "ras/coordinate_alignment.json",
             "ras/relations_scene_graph.json", "ras/final_scene_stage5.glb"]
    for optional in ("pick_place_frames.json", "dynamic_detection_status.json"):
        if (ras / optional).is_file():
            paths.append("ras/" + optional)
    hashes = {key: digest(root / key) for key in paths}
    shutil.copyfile(glb, ras / "final_scene.glb")
    hashes["ras/final_scene.glb"] = digest(ras / "final_scene.glb")
    if hashes["ras/final_scene.glb"] != hashes["ras/final_scene_stage5.glb"]:
        raise ValueError("Scene copy mismatch")
    source.update(files=hashes, layout_status=graph.get("status", "unknown"),
                  unresolved=graph.get("unresolved", []), acceptance="pending")
    tmp = root / "agent1_manifest.partial"
    tmp.write_text(json.dumps(source, indent=2))
    tmp.rename(root / "agent1_manifest.json")
