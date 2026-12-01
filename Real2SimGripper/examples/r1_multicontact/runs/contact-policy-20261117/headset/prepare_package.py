#!/usr/bin/env python3
"""Assemble the headset case package from the frozen positive 456 source replay."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "examples/456483158-mobile-grasp/scene_agile/regression-456.3DnRGB"
PAIR = SOURCE / "refined/paired_targets.npz"
IK = SOURCE / "refined_ik/ik_plan.npz"
AGILE_MASKS = Path("/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/seq/wilor_raw")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def obj_vertices(path):
    rows = []
    with path.open() as f:
        for line in f:
            if line.startswith("v "):
                rows.append([float(x) for x in line.split()[1:4]])
    return np.asarray(rows, dtype=float)


def support_labels(T, vertices, supports, tolerance_m=0.003):
    labels, details = [], []
    for frame, pose in enumerate(T):
        world = vertices @ pose[:3, :3].T + pose[:3, 3]
        candidates = []
        for name, support in supports.items():
            center = np.asarray(support["center"], dtype=float)
            half = np.asarray(support["half_extents"], dtype=float)
            yaw = float(support.get("yaw", 0.))
            c, s = np.cos(yaw), np.sin(yaw)
            R_world_to_local = np.array([[c, -s], [s, c]])
            local_xy = (world[:, :2] - center[:2]) @ R_world_to_local
            overlaps = np.all(local_xy.max(0) >= -half) and np.all(local_xy.min(0) <= half)
            gap = float(world[:, 2].min() - center[2])
            if overlaps and abs(gap) <= tolerance_m:
                candidates.append((abs(gap), name, gap))
        if candidates:
            _, chosen, gap = min(candidates)
            labels.append(chosen)
            details.append({"source_frame": frame, "support_id": chosen,
                            "mesh_bottom_gap_mm": 1000*gap})
        else:
            labels.append("")
    return np.asarray(labels, dtype="U16"), details


def main():
    if not PAIR.is_file() or not IK.is_file():
        raise FileNotFoundError("frozen positive source pair or IK plan missing")
    package = OUT / "package-world-base-v2"
    if package.exists() and any(package.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty package: {package}")
    package.mkdir(parents=True, exist_ok=True)
    assets = package / "scene_assets"
    assets.mkdir()
    source_assets = SOURCE / "scene_assets"
    source_files = {
        "case_metric.obj": SOURCE / "refined/case_metric.obj",
        "material_0.png": SOURCE / "refined/material_0.png",
        "material.mtl": SOURCE / "refined/material.mtl",
        "table.obj": source_assets / "table.obj",
        "chair.obj": source_assets / "chair.obj",
        "final_scene_world.glb": source_assets / "final_scene_world.glb",
    }
    for name, source in source_files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, assets / name)

    with np.load(PAIR, allow_pickle=False) as source:
        data = {k: source[k].copy() for k in source.files}
    with np.load(IK, allow_pickle=False) as plan:
        frames_ik = plan["source_frames"].copy()
        if not np.array_equal(frames_ik, data["src_frames"]):
            raise ValueError("old IK plan and frozen pair source frames do not align")
        base_abs = plan["base_se2"].copy()
        seed = plan["arm_joint_targets"][0].copy()
    if len(data["src_frames"]) != 300 or not np.array_equal(data["src_frames"], np.arange(300)):
        raise ValueError("expected exact contiguous 300-frame 30fps 456 source timeline")

    old_geometry = json.loads((SOURCE / "refined/geometry.json").read_text())
    supports = old_geometry["supports"]
    vertices = obj_vertices(assets / "case_metric.obj")
    support_ids, support_rows = support_labels(data["T_world_object"], vertices, supports)
    if not np.any(support_ids == "table") or not np.any(support_ids == "chair"):
        raise ValueError("geometry-derived support labels did not identify table and chair")

    data["object_ids"] = np.full(300, "headset_case", dtype="U16")
    data["support_ids"] = support_ids
    sys.path.insert(0, str(ROOT / "scripts"))
    from cb_large_range_sim import rg
    base_ref = base_abs.copy()
    base_ref[:, :2] += np.asarray(rg.R1_BASE_P)[:2]
    base_ref[:, 2] = np.unwrap(base_ref[:, 2])
    data["base_reference_se2"] = base_ref
    np.savez_compressed(package / "paired_targets.npz", **data)

    meta = {
        "objects": {"headset_case": {
            "mesh": "scene_assets/case_metric.obj",
            "collision_mesh": "scene_assets/case_metric.obj",
            "texture": "scene_assets/material_0.png",
            "mass_kg": 0.08,
            "mesh_sha256": sha256(assets / "case_metric.obj"),
            "mass_provenance": "frozen positive replay simulator setting; not a direct source measurement"
        }},
        "supports": {
            name: {**spec, "collision_mesh": f"scene_assets/{name}.obj",
                   "visual_mesh": f"scene_assets/{name}.obj"}
            for name, spec in supports.items()
        },
        "scene_visual": "scene_assets/final_scene_world.glb",
        "ik_initial_arm_seed_rad": seed.tolist(),
        "base_reference_weight": 3.0,
        "release_support_fraction": 0.5,
        "support_label_rule": {
            "source": "RAS case mesh bottom and projected footprint against the same RAS table/chair support map",
            "bottom_gap_tolerance_m": 0.003,
            "footprint_rule": "case mesh XY bounds overlap RAS support rectangle after support-yaw transform",
            "support_ids_are_contact_candidates": True,
            "physics_release_still_requires_measured_impulse": True
        },
        "provenance": {
            "source_video": "/cto_studio/linzhengan/3d_ws/456483158.mp4",
            "source_video_sha256": "5bbe3bc8b3b22258ec14f675699c79bd7e533ba743a17318ae9c20816ba54fc2",
            "frozen_pair": str(PAIR),
            "frozen_pair_sha256": sha256(PAIR),
            "old_ik_plan": str(IK),
            "old_ik_sha256": sha256(IK),
            "ras_scene_sha256": old_geometry["full_scene"]["ras_final_glb_sha256"],
            "case_mesh_sha256": sha256(assets / "case_metric.obj"),
            "case_mesh_scale_already_baked": True,
            "timeline": "source frames 0..299 at 30fps, original playback speed 1.0",
            "base_xy_conversion": "old plan base-relative XY plus default R1_BASE_P XY to shared-schema world XY",
            "base_yaw_conversion": "keep old base-relative yaw; runner adds default R1_BASE_Q yaw internally, then unwrap"
        }
    }
    (package / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")
    (package / "support_labels.json").write_text(json.dumps({
        "rule": meta["support_label_rule"],
        "support_intervals": {name: [int(x) for x in np.flatnonzero(support_ids == name)]
                              for name in ("table", "chair")},
        "labeled_rows": support_rows
    }, indent=2) + "\n")

    mask_files = sorted(AGILE_MASKS.glob("*_mask.png"))
    mask_frames, masks = [], []
    shape = None
    for path in mask_files:
        local = int(path.name.split("_")[0])
        with Image.open(path) as im:
            array = np.asarray(im.convert("L"))
        if shape is None:
            shape = array.shape
        if array.shape != shape:
            raise ValueError("WILOR right-hand mask sizes are inconsistent")
        mask_frames.append(3*local)
        masks.append(array)
    if not masks:
        raise FileNotFoundError(f"no WILOR source hand masks under {AGILE_MASKS}")
    np.savez_compressed(package / "source_right_hand_masks_10hz.npz",
        source_frames=np.asarray(mask_frames, dtype=np.int32), masks=np.asarray(masks, dtype=np.uint8),
        source_fps=np.float32(30.), mask_sample_fps=np.float32(10.),
        source_frame_stride=np.int32(3),
        semantics=np.asarray("WILOR right-hand mask; source-derived, ancillary evidence only"))
    (OUT / "BUILD_REPORT.json").write_text(json.dumps({
        "package": str(package), "frames": 300, "fps": 30.0,
        "object_id": "headset_case", "support_counts": {
            name: int(np.count_nonzero(support_ids == name)) for name in ("table", "chair")},
        "support_intervals": {name: [int(np.flatnonzero(support_ids == name)[0]),
                                      int(np.flatnonzero(support_ids == name)[-1])]
                              for name in ("table", "chair")},
        "base_world_xy_first": base_ref[0, :2].tolist(),
        "base_world_xy_last": base_ref[-1, :2].tolist(),
        "base_old_relative_xy_first": base_abs[0, :2].tolist(),
        "yaw_seed_first_old_relative": float(base_abs[0, 2]),
        "yaw_seed_first_shared_relative": float(base_ref[0, 2]),
        "yaw_seed_last_old_relative": float(base_abs[-1, 2]),
        "yaw_seed_last_shared_relative": float(base_ref[-1, 2]),
        "ik_seed_rad": seed.tolist(),
        "right_hand_mask_count": len(masks), "right_hand_mask_shape": list(shape),
        "right_hand_mask_first_source_frame": int(mask_frames[0]),
        "right_hand_mask_last_source_frame": int(mask_frames[-1]),
        "support_contact_candidate_rows": len(support_rows)
    }, indent=2) + "\n")
    print((OUT / "BUILD_REPORT.json").read_text())


if __name__ == "__main__":
    main()
