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
    if data.get("intrinsics_per_frame") is not None:
        K = np.asarray(data["intrinsics_per_frame"])
        if K.shape != (len(ids), 3, 3) or not np.isfinite(K).all():
            raise ValueError("Invalid per-frame K for Omega source frames")
        arrays["K_per_frame"] = K
    for key, array in arrays.items():
        if key != "K_mean" and len(array) != len(ids):
            raise ValueError(f"Frame count mismatch: {key}")
    # Relative motion alone cannot distinguish a stationary camera from pose collapse.
    E = np.asarray(arrays["w2c"], dtype=np.float64)
    if E.shape != (len(ids), 4, 4) or not np.isfinite(E).all():
        raise ValueError("Invalid raw Omega camera matrices")
    centers = np.linalg.inv(E)[:, :3, 3]
    motion = dict(frame="raw_omega", units="relative_scene", independent_check="unverified",
                  centers=centers.tolist(),
                  max_from_first=float(np.linalg.norm(centers-centers[0], axis=1).max()),
                  path_length=float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()),
                  intrinsics="K_per_frame" if "K_per_frame" in arrays else "K_mean")
    tmp = folder / "raw.partial.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.rename(folder / "ras_raw.npz")
    (folder / "source.json").write_text(json.dumps(dict(
        video=str(Path(video).resolve()), video_sha256=digest(video), source_frames=ids,
        camera_motion=motion)))


def publish(output, video, glb):
    ras = Path(output).resolve()
    root = ras.parent
    source = json.loads((root / "ras_map/source.json").read_text())
    if Path(glb).resolve() != ras / "final_scene_stage5.glb" or digest(video) != source["video_sha256"]:
        raise ValueError("Mismatch in Stage 5 scene or source video")
    graph = json.loads((ras / "relations_scene_graph.json").read_text())
    paths = ["ras_map/ras_raw.npz", "ras/coordinate_alignment.json",
             "ras/relations_scene_graph.json", "ras/final_scene_stage5.glb"]
    for optional in ("point_cloud.ply", "all_instances.pkl", "pick_place_frames.json",
                     "dynamic_detection_status.json", "instance_reconciliation.json"):
        if (ras / optional).is_file():
            paths.append("ras/" + optional)
    hashes = {key: digest(root / key) for key in paths}
    shutil.copyfile(glb, ras / "final_scene.glb")
    hashes["ras/final_scene.glb"] = digest(ras / "final_scene.glb")
    if hashes["ras/final_scene.glb"] != hashes["ras/final_scene_stage5.glb"]:
        raise ValueError("Scene copy mismatch")
    source.update(files=hashes, layout_status=graph.get("status", "unknown"),
                  unresolved=graph.get("unresolved", []), acceptance="pending")
    if isinstance(graph.get("integrity"), dict):
        source["integrity"] = graph["integrity"]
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
    placed = settled = None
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
        doc["checks"]["floor_clearance"] = {
            name: row["floor_clearance"] for name, row in placed.items() if row.get("floor_clearance")}
        doc["checks"]["placement_sha256"] = digest(folder / "placement.json")
        doc["checks"]["placement_path"] = str((folder / "placement.json").resolve())
        doc["checks"]["support_motion"] = json.loads((folder / "check.json").read_text()).get("support_motion", {})
    # Instance audit including the physics import / settled object lists.
    if placed is not None and settled is not None:
        try:
            from tools.support_integrity import reconcile_simulation
            graph_nodes = []
            graph_path = ras / "relations_scene_graph.json"
            if graph_path.is_file():
                graph_nodes = [obj["instance"] for obj in
                               json.loads(graph_path.read_text()).get("scene_graph_objects", [])
                               if isinstance(obj, dict) and "instance" in obj]
            doc["checks"]["instance_reconciliation"] = reconcile_simulation(
                graph_nodes, placed.keys(), settled.keys())
        except Exception as exc:
            doc["checks"]["instance_reconciliation"] = {"error": str(exc)}
    missing = []
    for name in ("check.json", "review.json", "source_views.json", "source_camera_replay.mp4"):
        item = folder / name if folder else None
        if not item or not item.is_file() or not item.stat().st_size:
            missing.append(name)
    if not review and "review.json" not in missing:
        missing.append("review.json")
    doc["checks"]["missing_evidence"] = missing
    doc["checks"]["simulation_exit_code"] = sim.get("exit_code")
    doc["checks"]["physics_recovery"] = sim.get("physics_recovery")
    counts = doc["checks"].get("instance_reconciliation") or {}
    floor_review = (doc.get("integrity") or {}).get("floor_fit_review") or {}
    doc["checks"]["floor_fit_review"] = floor_review
    incomplete_import = bool(floor_review) or not (counts.get("expected") and counts.get("import_consistent")
                             and counts.get("settled_consistent"))
    failed = checks["native_check_passed"] is False or (
        checks["source_view_check_passed"] is False and
        (not missing_camera or bool(set(issues) - {"source_camera"})))
    doc["acceptance"] = ("failed" if failed else "incomplete" if incomplete_import or missing_camera or missing or sim.get("exit_code") != 0 else
                         "review_required" if all(v is True for v in checks.values())
                         and sim.get("status") == "rendered" else "incomplete")
    if report.is_file():
        doc["files"]["ras/view/render_case.json"] = digest(report)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(path)

def save_static_background(output, observations, walls, floors, masks):
    """Keep only wall/floor voxels supported by two distinct aligned camera views."""
    import cv2
    data = observations
    points = data["world_points"]
    confidence = data.get("world_points_conf")
    dest = Path(output) / "view" / "static_background.npz"
    if dest.exists():
        raise FileExistsError(f"Use a fresh run for background export: {dest}")
    if confidence is None:
        return None
    structural, excluded = {}, {}
    for row in list(walls) + list(floors):
        structural.setdefault(int(row["frame_id"]), []).append(row["mask"])
    for groups in masks.values():
        for group in groups:
            for row in group:
                if row.get("mask") is not None:
                    excluded.setdefault(int(row["frame_id"]), []).append(row["mask"])
    frames = []
    for i in sorted(structural):
        if not 0 <= i < len(points):
            continue
        xyz = np.asarray(points[i])
        conf = np.asarray(confidence[i]).squeeze()
        rgb = np.asarray(data["colors"][i])
        if conf.shape != xyz.shape[:2] or rgb.shape != xyz.shape or rgb.dtype != np.uint8:
            continue
        def union(items):
            result = np.zeros(conf.shape, np.uint8)
            for item in items:
                mask = np.asarray(item).squeeze()
                if mask.shape != conf.shape:
                    raise ValueError("Background and instance masks must match the point grid")
                result[mask > 0] = 1
            return result
        bg = union(structural[i])
        fg = cv2.dilate(union(excluded.get(i, [])), np.ones((5, 5), np.uint8))
        keep = (bg > 0) & (fg == 0) & np.isfinite(xyz).all(-1) & np.isfinite(conf)
        if keep.sum() < 64:
            continue
        keep &= conf >= np.quantile(conf[keep], .35)
        stride = max(1, int(np.ceil(keep.sum()/80000)))
        frames.append((xyz[keep][::stride], rgb[keep][::stride]))
    if len(frames) < 2:
        return None
    sample = np.vstack([x[::40] for x, _ in frames])
    pitch = float(np.linalg.norm(np.diff(np.quantile(sample, [.05,.95],axis=0),axis=0))/320)
    if not np.isfinite(pitch) or pitch <= 1e-8:
        return None
    rows = []
    for xyz, rgb in frames:
        _, idx = np.unique(np.floor(xyz / pitch).astype(np.int64),axis=0,return_index=True)
        rows.append(np.column_stack((xyz[idx], rgb[idx])))
    rows = np.vstack(rows)
    _, inv, count = np.unique(np.floor(rows[:,:3]/pitch).astype(np.int64),
                              axis=0,return_inverse=True,return_counts=True)
    avg = np.column_stack([np.bincount(inv.ravel(),weights=col)/count for col in rows.T])
    stable = avg[count >= 2]
    if not len(stable):
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, xyz=stable[:,:3].astype(np.float32),
                        rgb=np.rint(stable[:,3:]).astype(np.uint8), pitch=pitch,
                        alignment_sha256=digest(Path(output)/"coordinate_alignment.json"))
    return dest


def save_masks(output, data, wall, floor, masks=None, labels=None):
    import pickle
    from tools.stage5_a03 import pack_support_masks
    dest = Path(output) / ("room.pkl" if masks is None else "stage2.pkl")
    state = dict(stage2_transform_fingerprint=data["_stage2_transform_fingerprint"],
                 support_source_frames=data["_contact_source_frames"],
                 room_masks_v1=pack_support_masks({"wall":[wall], "floor":[floor]}))
    if masks is not None:
        state.update(support_masks_v1=pack_support_masks(masks), labels_sha=digest(labels))
    tmp = dest.with_suffix(".partial")
    with tmp.open("xb") as f:
        pickle.dump(state, f, protocol=5)
    tmp.rename(dest)


def _legacy_direction_conflict(align, old):
    """Honor an existing independent-direction cross-check when present."""
    info = align.get("independent_geocalib_crosscheck") or {}
    if not info and (old / "geocalib_crosscheck.json").is_file():
        info = json.loads((old / "geocalib_crosscheck.json").read_text())
    if not isinstance(info, dict):
        return None
    delta = info.get("direction_difference_deg")
    independent = info.get("independent") is True
    compared = info.get("status") == "direction_compared_candidate_available"
    if independent and compared and delta is not None and (not np.isfinite(delta) or delta > 10.0):
        return float(delta)
    return None


def recover_legacy_floor_audit(old, out, align, raw, state, ids, R, t):
    """Re-run the floor audit for a legacy coordinate_alignment.json written before
    mainv3 stored floor_alignment_audit. Uses only the original raw point cloud, the
    stored room floor masks and the stored R/t (never a hand-filled pass). The result
    is written only inside the fresh output run; the legacy source stays read-only.
    """
    import json as _json
    import numpy as _np
    from src.geometry_utils import verify_floor_alignment
    from tools.stage5_a03 import unpack_support_masks

    record = {
        "schema": "legacy_floor_audit_recovery_v1",
        "source_alignment": str(old / "coordinate_alignment.json"),
        "source_raw": str(raw),
        "transform_fingerprint": align.get("transform_fingerprint"),
        "mode": "validate_stored_transform",
        "applied_to_frame": False,
        "note": "verify_floor_alignment recomputed on original raw points, stored room floor masks "
                "and stored R/t; stored R/t is kept because existing basic GLB/instances are in that "
                "frame. Returned correction is recorded, not re-applied.",
    }
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "floor_audit_recovery.json"

    def reject(reason, report=None):
        record.update(status="rejected", reason=reason)
        if report is not None:
            record["audit"] = report
        record_path.write_text(_json.dumps(record, ensure_ascii=False, indent=1))
        raise ValueError("Repair Stage 2 floor before resuming: legacy audit " + reason)

    conflict = _legacy_direction_conflict(align, old)
    if conflict is not None:
        reject("geocalib_direction_conflict_%.2fdeg" % conflict)
    if "room_masks_v1" not in state:
        reject("legacy_checkpoint_missing_room_masks_v1")
    with _np.load(raw, allow_pickle=False) as d:
        if list(d["source_frames"]) != ids:
            raise ValueError("Omega frame mismatch")
        if len(ids) != int(align["n_frames"]):
            raise ValueError("Omega frame mismatch")
        if not _np.allclose(d["w2c"][0], align["extrinsics_before_first_frame"]):
            raise ValueError("Wrong raw camera")
        points = _np.asarray(d["points"])
        raw_w2c = _np.asarray(d["w2c"], dtype=_np.float64)
    camera_positions = -_np.einsum("nji,nj->ni", raw_w2c[:, :3, :3], raw_w2c[:, :3, 3])
    room = unpack_support_masks(state["room_masks_v1"])
    tracks = room.get("floor") or []
    floor_masks = []
    if tracks:
        for row in tracks[0]:
            floor_masks.append({"frame_id": int(row["frame_id"]), "mask": _np.asarray(row["mask"])})
    if not floor_masks:
        reject("no_room_floor_masks")
    R2, t2, report = verify_floor_alignment(points, floor_masks, R, t, camera_positions)
    record["audit"] = report
    record["floor_mask_count"] = len(floor_masks)
    dR = _np.asarray(R2) @ _np.asarray(R).T
    rot_deg = float(_np.degrees(_np.arccos(_np.clip((_np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    dt = _np.asarray(t2) - _np.asarray(t)
    record["stored_transform_correction"] = {
        "rotation_deg": rot_deg, "translation_delta": [float(x) for x in dt],
        "translation_norm": float(_np.linalg.norm(dt)),
        "recommended_R": _np.asarray(R2).tolist(), "recommended_t": [float(x) for x in _np.asarray(t2)],
    }
    if report.get("status") != "geometry_consistent" or report.get("direction_conflict"):
        reject("status_%s_%s" % (report.get("status"), report.get("reason")), report)
    if report.get("source_frames") not in (None, list(ids)):
        reject("audit_frame_mismatch", report)
    audit = dict(report)
    audit["source_frames"] = list(ids)
    audit["final_up_raw"] = [float(x) for x in R[2]]
    audit["recovered_from_legacy"] = True
    audit["stored_transform_validated"] = True
    audit["recovery_record"] = str(record_path)
    record.update(status="geometry_consistent", accepted_transform="stored_R_t")
    record_path.write_text(_json.dumps(record, ensure_ascii=False, indent=1))
    return audit, record


def restore_inputs(args):
    # Only locally produced, trusted pickle files are accepted by the operator.
    import pickle
    from tools.stage5_a03 import unpack_support_masks
    old, out = Path(args.resume_ras).resolve(), Path(args.output_path).resolve()
    labels, = old.glob("scene_*_stage1.json")
    src = old.parent / "ras_map"
    raw = src / "ras_raw.npz"
    source = json.loads((src/"source.json").read_text())
    if digest(args.input_video) != source["video_sha256"]:
        raise ValueError("Video SHA mismatch")
    ids = source["source_frames"]
    align = json.loads((old/"coordinate_alignment.json").read_text())
    R, t = np.asarray(align["R"]), np.asarray(align["t"]).reshape(3)
    fp = hashlib.sha256(R.astype("<f8").tobytes()+t.astype("<f8").tobytes()).hexdigest()
    path = old / {"masks":"room.pkl", "3":"stage2.pkl"}.get(args.resume_from,"all_instances.pkl")
    if not path.exists():
        path = old/"all_instances.pkl"
    manifest = old.parent/"agent1_manifest.json"
    files = json.loads(manifest.read_text())["files"] if manifest.exists() else {}
    raw_sha = digest(raw)
    for p in (raw, path, old/"coordinate_alignment.json"):
        key = str(p.relative_to(old.parent))
        if key in files and files[key] != (raw_sha if p == raw else digest(p)):
            raise ValueError("Manifest mismatch: "+key)
    with path.open("rb") as f:
        state = pickle.load(f)
    if fp != align["transform_fingerprint"] or fp != state["stage2_transform_fingerprint"]:
        raise ValueError("Transform mismatch")
    audit = align.get("floor_alignment_audit") or {}
    recovered = None
    if audit.get("status") != "geometry_consistent" or audit.get("direction_conflict"):
        # Legacy version: coordinate_alignment.json predates floor_alignment_audit.
        # Recompute it from the original raw/floor masks/stored R,t; never fill a pass.
        if audit:
            raise ValueError("Repair Stage 2 floor before resuming")
        audit, recovered = recover_legacy_floor_audit(old, out, align, raw, state, ids, R, t)
        print("Legacy floor audit recovered:", audit["status"], "correction_deg=",
              round(recovered["stored_transform_correction"]["rotation_deg"], 4),
              "->", recovered["status"], flush=True)
    if list(state["support_source_frames"]) != ids or audit.get("source_frames", ids) != ids:
        raise ValueError("Mask frame mismatch")
    args.scene_json = args.scene_json or str(labels)
    if args.resume_from != "masks":
        sha = digest(args.scene_json)
        prov = old/"stage1_vlm_provenance.json"
        if sha != digest(labels) or state.get("labels_sha", sha) != sha or (
                prov.exists() and json.loads(prov.read_text())["source_json_sha256"] != sha):
            raise ValueError("Changed labels require masks")
    with np.load(raw, allow_pickle=False) as d:
        if list(d["source_frames"]) != ids or len(ids) != align["n_frames"]:
            raise ValueError("Omega frame mismatch")
        data = dict(colors=d["rgb"], intrinsic=d["K_mean"], depths=d["depth"],
                    extrinsics=d["w2c"], world_points=d["points"], world_points_conf=d["confidence"],
                    _contact_source_frames=ids, _stage2_transform_fingerprint=fp)
        if "K_per_frame" in d:
            data["intrinsics_per_frame"] = d["K_per_frame"]
    from src.geometry_utils import align_vggt_predictions
    if not np.allclose(data["extrinsics"][0], align["extrinsics_before_first_frame"]):
        raise ValueError("Wrong raw camera")
    align_vggt_predictions(data, R, t)
    if not np.allclose(data["extrinsics"][0], align["extrinsics_after_first_frame"], atol=1e-5):
        raise ValueError("Wrong aligned camera")
    room = unpack_support_masks(state["room_masks_v1"])
    wall, floor = room["wall"][0], room["floor"][0]
    if args.resume_from != "masks" and "support_masks_v1" not in state:
        raise ValueError("Legacy checkpoint missing support_masks_v1; regenerate Stage 2 masks before resuming")
    masks = {} if args.resume_from == "masks" else unpack_support_masks(state["support_masks_v1"])
    if args.resume_from == "3" and path.name == "all_instances.pkl":
        if set(masks) != set(json.loads(labels.read_text())):
            raise ValueError("Legacy masks lost categories. Resume masks")
        print("Legacy masks: check retained instances before acceptance")
    xyz = data["world_points"]
    for groups in (room, masks):
        for tracks in groups.values():
            for track in tracks:
                for row in track:
                    if not 0 <= row["frame_id"] < len(ids) or row["mask"].squeeze().shape != xyz.shape[1:3]:
                        raise ValueError("Mask grid mismatch")
    pts = [xyz[row["frame_id"]][row["mask"].squeeze()][::25] for row in floor]
    data["_gravity_profile"] = (xyz[:, ::5, ::5].reshape(-1,3),
        data["colors"][:, ::5, ::5].reshape(-1,3), np.vstack(pts) if pts else np.empty((0,3)))
    target = out.parent/"ras_map"
    target.mkdir()
    (target/raw.name).symlink_to(raw.resolve(strict=True))
    source["video"] = str(Path(args.input_video).resolve())
    (target/"source.json").write_text(json.dumps(source))
    for key in ("coordinate_alignment.json","intrinsic.txt","geocalib_crosscheck.json"):
        if (old/key).is_file():
            shutil.copyfile(old/key, out/key)
    if recovered is not None:
        # Record the recovered audit in the new run only; the legacy JSON is untouched.
        new_align = json.loads((out/"coordinate_alignment.json").read_text())
        new_align["floor_alignment_audit"] = audit
        new_align["floor_alignment_audit_recovery"] = {
            "mode": recovered["mode"], "applied_to_frame": False,
            "stored_transform_correction": recovered["stored_transform_correction"],
            "record": "floor_audit_recovery.json",
        }
        (out/"coordinate_alignment.json").write_text(json.dumps(new_align, ensure_ascii=False, indent=2))
    for key in ("color","depth","extrinsics","point_cloud.ply","room.pkl","stage2.pkl"):
        if key == "stage2.pkl" and args.resume_from == "masks":
            continue
        if (old/key).exists():
            (out/key).symlink_to((old/key).resolve(strict=True))
    if args.resume_from == "masks":
        if not all((out/"color"/f"{i}.jpg").is_file() for i in range(len(ids))):
            raise ValueError("Missing RGB frames for SAM")
        meta = old/"keyframes/keyframes_metadata.json"
        if meta.exists():
            (out/"keyframes").mkdir(exist_ok=True)
            shutil.copyfile(meta, out/"keyframes"/meta.name)
    if args.resume_from in ("5","register"):
        data["_stage5_pick_candidates"] = state.get("support_pick_candidates")
        for key in ("pick_place_frames.json","dynamic_detection_status.json"):
            if (old/key).is_file():
                shutil.copyfile(old/key, out/key)
    (out/"resume.json").write_text(json.dumps(dict(stage=args.resume_from, source=str(old),
        raw_sha256=raw_sha, checkpoint=str(path), checkpoint_sha256=digest(path),
        transform_fingerprint=fp, labels_sha=digest(args.scene_json),
        relation_sha=digest(args.support_map) if args.support_map else None,
        floor_audit="recovered_legacy" if recovered is not None else "stored",
        floor_audit_recovery=("floor_audit_recovery.json" if recovered is not None else None)), indent=2))
    return data, masks, wall, floor, state, align["total_frames"]
