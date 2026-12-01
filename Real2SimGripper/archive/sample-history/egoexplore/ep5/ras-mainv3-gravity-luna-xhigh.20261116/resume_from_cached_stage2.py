"""Run the original mainv3 Stage3 from the recovered Stage2 checkpoint."""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

import resume_from_cached_stage1 as resume

from cached_map import load_cached

mainv3 = resume.mainv3


def room_masks(prediction):
    cache = resume.ATTEMPT / "stage2_resume_cache" / "room_plane_masks.pkl"
    source_frames = prediction["source_frames"].tolist()
    if cache.is_file():
        with cache.open("rb") as stream:
            planes = pickle.load(stream)
        if planes["source_frames"] != source_frames:
            raise ValueError("Stored room masks belong to different source frames")
        return planes["walls"], planes["floor"]

    sam = mainv3.load_sam3_image_model()
    walls, floor = mainv3.segment_wall_and_floor(prediction["colors"], sam)
    mainv3.unload_model(sam)
    temporary = cache.with_suffix(".pending")
    with temporary.open("wb") as stream:
        pickle.dump(dict(source_frames=source_frames, walls=walls, floor=floor), stream, protocol=5)
    temporary.replace(cache)
    print(f"Saved {len(walls)} wall masks and {len(floor)} floor masks to {cache}", flush=True)
    return walls, floor


def reuse_stage2(input_video, output_path, categories, **_):
    original = resume.ATTEMPT / "ras_gpu03_full"
    cache = resume.ATTEMPT / "stage2_resume_cache" / "dedup_masks.pkl"
    align_path = original / "coordinate_alignment.json"
    info = json.loads(align_path.read_text())
    if Path(input_video).resolve() != resume.VIDEO.resolve():
        raise ValueError("Cached Stage2 belongs to another source video")
    if Path(os.environ["RAS_FROZEN_MAP"]).resolve() != resume.MAP.resolve():
        raise ValueError("Cached Stage2 belongs to another VGGT map")

    with cache.open("rb") as stream:
        masks = pickle.load(stream)
    visible = {category: {str(i): sorted(row["frame_id"] for row in instance)
                         for i, instance in enumerate(instances)}
               for category, instances in masks.items()}
    cache_provenance = json.loads((cache.parent / "provenance.json").read_text())
    expected_path = cache.parent / "instance_visibility.json"
    expected = json.loads(expected_path.read_text())
    dedup_source = resume.RAS / "src/sg_deduplication.py"
    semantics_source = resume.RAS / "src/category_semantics.py"
    if (cache_provenance.get("output_sha256") != resume.sha256(cache)
            or cache_provenance.get("corrected_count") != sum(map(len, masks.values()))
            or not cache_provenance.get("post_mesh_hand_human_guard")
            or cache_provenance.get("dedup_source_sha256") != resume.sha256(dedup_source)
            or cache_provenance.get("category_semantics_sha256") != resume.sha256(semantics_source)
            or visible != expected or not masks.keys() <= categories.keys()):
        raise ValueError("Corrected Stage2 masks or shared hand/object guards fail provenance validation")

    prediction = load_cached()
    if (len(prediction["source_frames"]) != info["n_frames"]
            or not np.allclose(prediction["extrinsics"][0], info["extrinsics_before_first_frame"], atol=1e-7)):
        raise ValueError("Frozen raw camera map differs from the cached Stage2 map")
    wall_masks, floor_masks = room_masks(prediction)

    prediction = mainv3.align_vggt_predictions(prediction, np.asarray(info["R"]), np.asarray(info["t"]))
    if not np.allclose(prediction["extrinsics"][0], info["extrinsics_after_first_frame"], atol=1e-7):
        raise ValueError("Replayed Stage2 alignment changed the original aligned camera pose")

    out = Path(output_path)
    for name in ("coordinate_alignment.json", "color", "depth", "extrinsics", "intrinsic.txt",
                 "point_cloud.ply", "instance_masks.mp4"):
        source, destination = original / name, out / name
        if not source.exists():
            raise FileNotFoundError(source)
        if destination.is_symlink() and destination.resolve() == source.resolve():
            continue
        destination.symlink_to(source, target_is_directory=source.is_dir())
    provenance = dict(stage2_cache=str(cache), stage2_geometry=str(align_path),
                      masks_sha256=resume.sha256(cache),
                      dedup_source_sha256=resume.sha256(dedup_source),
                      category_semantics_sha256=resume.sha256(semantics_source),
                      hand_human_guards=["stage2_cross_category", "post_mesh_bbox_iou"],
                      object_count=sum(map(len, masks.values())), wall_masks=len(wall_masks),
                      floor_masks=len(floor_masks), alignment_replay="matched",
                      instance_visibility_replay="matched")
    (out / "cached_stage2_resume_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"RESUME_FROM_CACHED_STAGE2: {json.dumps(provenance)}", flush=True)
    return prediction, masks, wall_masks, floor_masks


if __name__ == "__main__":
    if sys.argv[1:] == ["--cache-planes"]:
        room_masks(load_cached())
    else:
        mainv3.run_stage2 = reuse_stage2
        resume.run()
