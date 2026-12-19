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
    for optional in ("point_cloud.ply", "all_instances.pkl", "pick_place_frames.json", "dynamic_detection_status.json"):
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


def record_checks(output):
    """Attach automatic evidence without signing off visual quality."""
    ras = Path(output).resolve()
    path = ras.parent / "agent1_manifest.json"
    doc = json.loads(path.read_text())
    report = ras / "view/render_case.json"
    view = json.loads(report.read_text()) if report.is_file() else {}
    sim = (view.get("media") or {}).get("simulation") or {}
    glb = doc["files"]["ras/final_scene.glb"]
    if sim and (sim.get("source_video_sha256") != doc["video_sha256"]
                or sim.get("glb_sha256") != glb
                or digest(ras / "final_scene.glb") != glb):
        raise ValueError("Simulation source differs from Agent 1 export")
    checks = {k: sim.get(k) for k in ("native_check_passed", "source_view_check_passed")}
    doc["checks"] = dict(checks, simulation=sim.get("status", "missing"), visual="pending")
    review_path = sim.get("review_json")
    review = json.loads(Path(review_path).read_text()) if review_path and Path(review_path).is_file() else {}
    issues = review.get("issues") or {}
    doc["checks"]["issues"] = issues
    missing_camera = review.get("source_views") == "missing_source_calibration"
    doc["checks"]["source_calibration_missing"] = missing_camera if review else None
    folder = Path(sim["output_dir"]) if sim.get("output_dir") else (
        Path(review_path).parent if review_path else None)
    doc["checks"]["import_pose"] = sim.get("import_pose", "unrecorded")
    # End-of-run drift alone misses objects ejected before the last second.
    if folder and all((folder / n).is_file() and (folder / n).stat().st_size
                      for n in ("placement.json", "check.json")):
        placed = json.loads((folder / "placement.json").read_text())
        settled = json.loads((folder / "check.json").read_text()).get("objects", {})
        motion = {}
        for name, item in placed.items():
            start, end = item.get("initial_center"), settled.get(name, {}).get("pos")
            if start and end and len(start) == len(end) == 3:
                delta = [b - a for a, b in zip(start, end)]
                motion[name] = {"delta_xyz": delta, "distance": sum(x*x for x in delta)**0.5}
        doc["checks"]["settling_motion_scene_units"] = motion
    missing = []
    for name in ("check.json", "review.json", "source_views.json", "source_camera_replay.mp4"):
        item = folder / name if folder else None
        if not item or not item.is_file() or not item.stat().st_size:
            missing.append(name)
    if not review and "review.json" not in missing:
        missing.append("review.json")
    doc["checks"]["missing_evidence"] = missing
    doc["checks"]["simulation_exit_code"] = sim.get("exit_code")
    failed = checks["native_check_passed"] is False or (
        checks["source_view_check_passed"] is False and
        (not missing_camera or bool(set(issues) - {"source_camera"})))
    doc["acceptance"] = ("failed" if failed else "incomplete" if missing_camera or missing or sim.get("exit_code") != 0 else
                         "review_required" if all(v is True for v in checks.values())
                         and sim.get("status") == "rendered" else "incomplete")
    if report.is_file():
        doc["files"]["ras/view/render_case.json"] = digest(report)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(path)
