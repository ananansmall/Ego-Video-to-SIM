"""Export a visual-only RGB background in the ep5 Stage2 support frame."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh


def export(attempt, out):
    before_dedup = attempt / "ras_gpu03_full" / "_pre_dedup_masks.pkl"
    support_audit = attempt / "scene_assets_stage2_final" / "scene_audit.json"
    audit = json.loads(support_audit.read_text())
    scale = audit["registration"]["scale"]
    shift = np.r_[audit["world_shift_xy"], 0.]
    with before_dedup.open("rb") as f:
        snapshot = pickle.load(f)
    points = snapshot["world_points"]
    colors = snapshot["images_dict"]

    excluded = np.zeros(points.shape[:-1], dtype=bool)
    classes = ("glove", "flask", "bottle")
    for name in classes:
        for instance in snapshot["all_masks"][name]:
            for observation in instance:
                row = observation["frame_id"]
                mask = np.asarray(observation["mask"], dtype=bool)
                if mask.shape != excluded[row].shape:
                    raise ValueError(f"Mismatched source mask {name} row {row}")
                excluded[row] |= mask

    sampled = points[:, ::3, ::3]
    valid = np.isfinite(sampled).all(axis=-1)
    kept = valid & ~excluded[:, ::3, ::3]
    rgb = np.stack([colors[row][::3, ::3] for row in range(len(points))])
    if rgb.shape != sampled.shape or rgb.dtype != np.uint8:
        raise ValueError("Aligned Stage2 points and source RGB do not match")
    if int(kept.sum()) == 0 or int((valid & ~kept).sum()) == 0:
        raise ValueError("The source mask union did not produce a usable background")
    cloud = trimesh.points.PointCloud(sampled[kept] * scale + shift, colors=rgb[kept])

    out.mkdir(parents=True, exist_ok=True)
    cloud.export(out / "source_background_visual_only.ply")
    source_frames = audit["map_frames"]
    report = dict(scope="Observed source background only. Mask misses or moving items outside the selected classes can remain.",
                  excluded_mask_classes=list(classes), support_audit=str(support_audit),
                  source_mask_cache=str(before_dedup), scale_estimate=scale, world_shift_xyz_m=shift.tolist(),
                  kept_points=int(kept.sum()), removed_points=int((valid & ~kept).sum()),
                  frames=[dict(source_frame=frame, kept_points=int(keep.sum()),
                               removed_points=int((present & ~keep).sum()))
                          for frame, keep, present in zip(source_frames, kept, valid, strict=True)])
    (out / "background_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Kept {report['kept_points']} visual points; excluded {report['removed_points']} source-mask points")


if __name__ == "__main__":
    export(*(Path(arg) for arg in sys.argv[1:]))
