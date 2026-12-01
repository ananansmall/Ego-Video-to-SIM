"""Recompute only Stage2 cross-category masks with the hand/object guard."""

import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

BASE = Path(__file__).resolve().parent
RAS = Path("/tmp/ras-file015.UBAoo8")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(RAS))
from recover_stage2_masks import Overlap
from src import sg_deduplication as dedup


class SourceOverlap:
    def __init__(self, instance):
        self.frames = {row["frame_id"]: row["mask"].astype(bool) for row in instance}


def mask_coverage(source, target):
    frames = {row["frame_id"]: row["mask"].astype(bool) for row in target}
    total = sum(int(mask.sum()) for mask in source.frames.values())
    overlap = sum(int((mask & frames.get(fid, np.zeros_like(mask))).sum())
                  for fid, mask in source.frames.items())
    return overlap / total if total else 0.0


def visibility(masks):
    return {cat: {str(i): sorted(int(row["frame_id"]) for row in instance)
                  for i, instance in enumerate(instances)}
            for cat, instances in masks.items()}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    started = perf_counter()
    run = BASE / "ras_gpu03_full"
    stage1_path = BASE / "ras_gpu03_clip_relations" / "scene_file-004_stage1.json"
    source_cache = run / "_pre_dedup_masks.pkl"
    raw_map = BASE.parent / "registration-keyframes.ruwkkg2l" / "ras_raw.npz"
    old_cache = BASE / "stage2_resume_cache" / "dedup_masks.pkl"
    corrected_dir = BASE / "stage2_resume_cache"
    archive = BASE / "stage2_resume_cache_pre_hand_guard"
    with source_cache.open("rb") as stream:
        original = pickle.load(stream)
    with old_cache.open("rb") as stream:
        old_masks = pickle.load(stream)
    with np.load(raw_map, allow_pickle=False) as raw:
        confidence = raw["confidence"]
        source_frames = raw["source_frames"].astype(int).tolist()

    source_candidates = dedup._build_candidates(
        original["all_masks"], original["world_points"], confidence
    )
    candidates = {(c["category"], c["inst_idx"]): c for c in source_candidates}
    historical_pairs = [
        ("bottle_6_flask_0", ("bottle", 6), ("flask", 0)),
        ("flask_0_glove_2", ("flask", 0), ("glove", 2)),
        ("glove_0_machine_4", ("glove", 0), ("machine", 4)),
        ("glove_0_strap_8", ("glove", 0), ("strap", 8)),
        ("glove_0_strap_9", ("glove", 0), ("strap", 9)),
        ("glove_2_strap_5", ("glove", 2), ("strap", 5)),
    ]
    required = sorted({key for _, a, b in historical_pairs for key in (a, b)})
    if any(key not in candidates for key in required):
        raise RuntimeError(f"Expected same-source candidates missing: {required}")

    exact_overlap = {}
    accelerated = Overlap()
    optimized_overlap = {}
    for label, a, b in historical_pairs:
        x, y = candidates[a]["points"], candidates[b]["points"]
        exact_overlap[label] = [dedup.get_overlap_ratio(x, y), dedup.get_overlap_ratio(y, x)]
        optimized_overlap[label] = [accelerated(x, y), accelerated(y, x)]
    for key in exact_overlap:
        if not np.all(np.isclose(exact_overlap[key], optimized_overlap[key], rtol=0, atol=1e-10)):
            raise RuntimeError(f"Accelerated overlap differs from original for {key}: "
                               f"{exact_overlap[key]} vs {optimized_overlap[key]}")

    old_count = sum(map(len, old_masks.values()))
    old_visibility = visibility(old_masks)
    original_overlap = dedup.get_overlap_ratio
    try:
        dedup.get_overlap_ratio = Overlap()
        corrected = dedup.cross_category_deduplicate(
            original["all_masks"], original["world_points"], confidence
        )
    finally:
        dedup.get_overlap_ratio = original_overlap
    whitelist = json.loads(stage1_path.read_text())
    corrected = {key: value for key, value in corrected.items() if key in whitelist}
    new_count = sum(map(len, corrected.values()))
    if old_count != 42 or new_count != 45:
        raise RuntimeError(f"Expected original/corrected inventory 42→45, got {old_count}→{new_count}")

    refs = [(cat, i, instance) for cat, instances in corrected.items()
            for i, instance in enumerate(instances)]
    source_instances = {
        key: SourceOverlap(original["all_masks"][key[0]][key[1]]) for key in required
    }
    best = {}
    partial_matches = {}
    for key, source in source_instances.items():
        ranked = sorted(((mask_coverage(source, instance), cat, i)
                         for cat, i, instance in refs), reverse=True)
        if ranked and ranked[0][0] >= 0.999:
            best[key] = {"coverage": ranked[0][0], "category": ranked[0][1], "index": ranked[0][2]}
        else:
            best[key] = None
            partial_matches[str(key)] = ({"coverage": ranked[0][0], "category": ranked[0][1],
                                          "index": ranked[0][2]} if ranked else None)
    required_preserved = [("bottle", 6), ("flask", 0), ("glove", 0), ("glove", 2),
                          ("strap", 8), ("strap", 9)]
    for key in required_preserved:
        if best[key] is None or best[key]["coverage"] < 0.999:
            raise RuntimeError(f"Source instance {key} was not preserved: {best[key]}")

    def ref(key):
        return (best[key]["category"], best[key]["index"]) if best[key] else None

    if ref(("bottle", 6)) != ref(("flask", 0)):
        raise RuntimeError(f"Same-source bottle/flask evidence did not remain grouped: {best}")
    forbidden_pairs = [
        (("flask", 0), ("glove", 2)), (("glove", 0), ("machine", 4)),
        (("glove", 0), ("strap", 8)), (("glove", 0), ("strap", 9)),
        (("glove", 2), ("strap", 5)),
    ]
    for a, b in forbidden_pairs:
        if ref(a) is not None and ref(b) is not None and ref(a) == ref(b):
            raise RuntimeError(f"Hand proxy still joined object candidate {a}+{b}: {best}")

    source_flask_frames = sorted({source_frames[row["frame_id"]]
                                  for row in original["all_masks"]["flask"][0]})
    source_bottle_frames = sorted({source_frames[row["frame_id"]]
                                   for row in original["all_masks"]["bottle"][6]})
    if not set(source_flask_frames) & set(source_bottle_frames):
        raise RuntimeError("Bottle/flask source tracks have no common original video frame")

    old_refs = [(cat, i, instance) for cat, instances in old_masks.items()
                for i, instance in enumerate(instances)]
    old_best = {}
    for key, source in source_instances.items():
        ranked = sorted(((mask_coverage(source, instance), cat, i)
                         for cat, i, instance in old_refs), reverse=True)
        old_best[key] = {"coverage": ranked[0][0], "category": ranked[0][1], "index": ranked[0][2]}
    old_edge_refs = [((old_best[a]["category"], old_best[a]["index"]),
                      (old_best[b]["category"], old_best[b]["index"]))
                     for _, a, b in historical_pairs]
    if any(a != b for a, b in old_edge_refs):
        raise RuntimeError(f"Historical output does not reproduce all logged merges: {old_edge_refs}")

    new_visibility = visibility(corrected)
    info = {
        "method": "original cross_category_deduplicate with hand/human-object edge guard",
        "elapsed_s": perf_counter() - started,
        "input_candidates": len(source_candidates),
        "old_count": old_count,
        "corrected_count": new_count,
        "old_visibility_sha256": hashlib.sha256(json.dumps(old_visibility, sort_keys=True).encode()).hexdigest(),
        "corrected_visibility": new_visibility,
        "source_cache": str(source_cache),
        "source_cache_sha256": sha(source_cache),
        "source_raw_map": str(raw_map),
        "source_raw_map_sha256": sha(raw_map),
        "stage1_json": str(stage1_path),
        "stage1_json_sha256": sha(stage1_path),
        "ras_code_root": str(RAS),
        "ras_code_commit": "88405f964e1ae89b81b8a79977dcb16c623a5f14",
        "dedup_source_sha256": sha(RAS / "src/sg_deduplication.py"),
        "category_semantics_sha256": sha(RAS / "src/category_semantics.py"),
        "post_mesh_hand_human_guard": True,
        "source_patch_sha256": sha(BASE / "hand_object_dedup_guard.patch"),
        "old_cache_sha256": sha(old_cache),
        "old_cache_archive": str(archive / "dedup_masks.pkl"),
        "historical_logged_merges": [label for label, _, _ in historical_pairs],
        "exact_open3d_overlaps": exact_overlap,
        "accelerated_overlaps": optimized_overlap,
        "old_class_counts": {cat: len(rows) for cat, rows in old_masks.items()},
        "corrected_class_counts": {cat: len(rows) for cat, rows in corrected.items()},
        "source_identity": {
            "source_frame_ids": {str(key): sorted({source_frames[row["frame_id"]]
                                                    for row in original["all_masks"][key[0]][key[1]]})
                                 for key in required},
            "old_best_output_groups": {str(key): value for key, value in old_best.items()},
            "corrected_best_output_groups": {str(key): value for key, value in best.items()},
            "corrected_partial_mask_matches_not_treated_as_identity": partial_matches,
        },
        "single_frame_object_fragments_dropped_by_original_filter": [
            str(key) for key in (("machine", 4), ("strap", 5)) if best[key] is None
        ],
        "original_room_support_transform_reused": True,
        "original_dynamic_background_mask_reused": True,
    }

    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite preserved original cache: {archive}")
    archive.mkdir(parents=True)
    shutil.copy2(old_cache, archive / "dedup_masks.pkl")
    old_provenance = corrected_dir / "provenance.json"
    if old_provenance.exists():
        shutil.copy2(old_provenance, archive / "provenance.json")
    (archive / "instance_visibility.json").write_text(
        json.dumps(old_visibility, indent=2, sort_keys=True) + "\n"
    )

    pending_cache = corrected_dir / "dedup_masks.pkl.pending"
    with pending_cache.open("wb") as stream:
        pickle.dump(corrected, stream, protocol=5)
    info["output_sha256"] = sha(pending_cache)
    info["corrected_cache"] = str(old_cache)
    pending_visibility = corrected_dir / "instance_visibility.json.pending"
    pending_visibility.write_text(json.dumps(new_visibility, indent=2, sort_keys=True) + "\n")
    pending_provenance = corrected_dir / "provenance.json.pending"
    pending_provenance.write_text(json.dumps(info, indent=2) + "\n")
    pending_cache.replace(old_cache)
    pending_visibility.replace(corrected_dir / "instance_visibility.json")
    pending_provenance.replace(corrected_dir / "provenance.json")
    print(json.dumps({key: value for key, value in info.items()
                      if key != "corrected_visibility"}, indent=2))


if __name__ == "__main__":
    main()
