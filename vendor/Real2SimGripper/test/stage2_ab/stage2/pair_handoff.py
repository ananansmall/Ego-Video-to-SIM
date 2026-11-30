"""Check and describe the frozen right-hand, object and support handoff before IK."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def validate_pose(pose, n, field):
    if pose.shape != (n, 4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{field} must provide one finite 4×4 world pose per source row")
    r = pose[:, :3, :3]
    if (not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-5)):
        raise ValueError(f"{field} contains an invalid rigid transform")


def check_handoff(package, out):
    path = package / "paired_targets.npz"
    contents = path.read_bytes()
    pair_sha = hashlib.sha256(contents).hexdigest()
    import io
    meta = json.loads((package / "geometry.json").read_text())
    manifest_path = package / "agile_pair_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if manifest and manifest.get("pair_sha256") != pair_sha:
        raise ValueError("Handoff pair differs from its registered manifest")
    with np.load(io.BytesIO(contents), allow_pickle=False) as pair:
        frames = pair["src_frames"]
        if frames.ndim != 1 or frames.dtype.kind not in "iu" or not len(frames) or np.any(np.diff(frames) != 1):
            raise ValueError("Handoff needs a nonempty, contiguous integer source axis")
        n = len(frames)
        pad, obj, grip = (pair[k] for k in ("T_world_pad", "T_world_object", "grip"))
        validate_pose(pad, n, "T_world_pad")
        validate_pose(obj, n, "T_world_object")
        if grip.shape != (n, 2) or not np.isfinite(grip).all():
            raise ValueError("Handoff needs two finite jaw positions per source row")
        ids, supports = (pair[k] for k in ("object_ids", "support_ids"))
        if ids.shape != (n,) or supports.shape != (n,):
            raise ValueError("Object and support labels must share the source axis")
        missing_objects = set(ids) - set(meta["objects"])
        missing_supports = set(supports) - set(meta["supports"]) - {""}
        if missing_objects or missing_supports:
            raise ValueError(f"Unknown object or support labels: {missing_objects}, {missing_supports}")

        local_pad = np.linalg.solve(obj, pad)
        surface_mm = np.empty(n)
        below_box_mm = np.full(n, np.nan)
        collider_hashes = {}
        for name in np.unique(ids):
            rows = np.flatnonzero(ids == name)
            asset = meta["objects"][name]
            path = package / asset.get("collision_mesh", asset["mesh"])
            collider_hashes[str(name)] = hashlib.sha256(path.read_bytes()).hexdigest()
            mesh = trimesh.load(path, force="mesh").convex_hull
            for chunk in np.array_split(rows, 1 + len(rows)//32):
                _, d, _ = trimesh.proximity.closest_point_naive(mesh, local_pad[chunk, :3, 3])
                surface_mm[chunk] = 1000*d
        for name, support in meta["supports"].items():
            if "collision_mesh" in support:
                continue  # Box tops are analytic. Non-convex supports need a mesh query.
            rows = np.flatnonzero(supports == name)
            center = np.asarray(support["center"], float)
            yaw = float(support.get("yaw", 0.))
            c, s = np.cos(yaw), np.sin(yaw)
            xy = (pad[rows, :2, 3] - center[:2]) @ [[c, -s], [s, c]]
            on_box = np.all(abs(xy) <= support["half_extents"], axis=1)
            rows = rows[on_box]
            below_box_mm[rows] = (center[2] - pad[rows, 2, 3])*1000

        closing = np.r_[False, np.diff(grip.max(axis=1)) < -.002]
        source_displacement_mm = np.full(n, np.nan)
        if "T_world_pad_retarget" in pair:
            source_pad = pair["T_world_pad_retarget"]
            validate_pose(source_pad, n, "T_world_pad_retarget")
            source_displacement_mm = np.linalg.norm(source_pad[:, :3, 3]-pad[:, :3, 3], axis=1)*1000
        observed = {}
        for field in ("hand_observed", "object_observed", "source_wrist_observed"):
            if field in pair:
                mask = pair[field]
                if mask.shape != (n,) or mask.dtype.kind != "b":
                    raise ValueError(f"{field} must be a source-row boolean mask")
                observed[field] = mask

    def snapshot(index):
        i = int(index)
        return {"source_frame": int(frames[i]), "pad_to_collider_surface_mm": float(surface_mm[i]),
                "pad_below_box_top_mm": float(below_box_mm[i]) if np.isfinite(below_box_mm[i]) else None,
                "jaw_target_m": grip[i].tolist()}

    pad_under = np.flatnonzero(below_box_mm > 0)
    close = np.flatnonzero(closing)
    report = dict(
        pair_sha256=pair_sha, stage0_sha256=manifest.get("stage0_sha256"),
        source_video_sha256=manifest.get("source_video_sha256"), collider_sha256=collider_hashes,
        source_frames=frames[[0,-1]].tolist(), rows=n,
        observation_masks={name: int(value.sum()) for name, value in observed.items()},
        registered_windows=[w.get("source_frames") for w in manifest.get("windows", [])],
        first_row=snapshot(0), first_aperture_decrease=snapshot(close[0]) if len(close) else None,
        first_pad_under_box_top=snapshot(pad_under[0]) if len(pad_under) else None,
        scope="Geometric handoff diagnostics. A pad point and an aperture cue alone do not prove contact.",
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pair_handoff_frames.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_frame", "object_id", "support_id", "aperture_decrease", "pad_to_collider_surface_mm",
                         "pad_below_box_top_mm", "retarget_to_pair_pad_mm", "right_finger1_m", "right_finger2_m", *observed])
        writer.writerows(zip(frames, ids, supports, closing, surface_mm, below_box_mm,
                             source_displacement_mm, grip[:,0], grip[:,1], *observed.values(), strict=True))
    (out / "pair_handoff_check.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_handoff(args.package, args.out), indent=2))
