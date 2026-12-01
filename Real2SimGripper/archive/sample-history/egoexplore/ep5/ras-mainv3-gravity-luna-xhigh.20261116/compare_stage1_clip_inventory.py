#!/usr/bin/env python3
"""Compare original Stage1 inventory with verified offline CLIP enabled."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RAS = Path("/tmp/ras-file015.UBAoo8")
ATTEMPT = Path(__file__).resolve().parent
RELATION_OUT = ATTEMPT / "ras_gpu34_relations"
CACHE = ATTEMPT / "clip-offline"
MAP = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
sys.path.insert(0, str(RAS))
import tools.generate_scene_json_stage1 as stage1


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    with np.load(MAP, allow_pickle=False) as m:
        vggt = {
            "extrinsics": np.asarray(m["w2c"]),
            "intrinsic": np.asarray(m["K_mean"]),
            "world_points": np.asarray(m["points"])[None],
            "world_points_conf": np.asarray(m["confidence"])[None],
            "colors": np.asarray(m["rgb"]),
        }
    detections_path = RELATION_OUT / "cached_detections.json"
    detections = json.loads(detections_path.read_text(encoding="utf-8"))
    instances = stage1.build_object_instances(detections, vggt)
    synonym_only = stage1.deduplicate_objects(instances, clip_matcher=None)

    stage1.CLIPSemanticMatcher.CLIP_LOCAL_PATH = str(CACHE)
    matcher = stage1.CLIPSemanticMatcher(device="cpu")
    similarity_rows = []
    original_similarity = matcher.compute_text_similarity

    def record_similarity(a, b):
        score = float(original_similarity(a, b))
        similarity_rows.append({"a": a, "b": b, "similarity": score})
        return score

    matcher.compute_text_similarity = record_similarity
    with_clip = stage1.deduplicate_objects(instances, clip_matcher=matcher)
    del matcher

    names_synonym = sorted(x["name"] for x in synonym_only)
    names_clip = sorted(x["name"] for x in with_clip)
    report = {
        "source_map": str(MAP),
        "source_map_sha256": sha256(MAP),
        "cached_detections": str(detections_path),
        "cached_detections_sha256": sha256(detections_path),
        "clip_local_path": str(CACHE),
        "clip_weight_sha256": sha256(CACHE / "model.safetensors"),
        "clip_execution_device": "cpu",
        "clip_merge_threshold": stage1.CLIP_MERGE_THRESHOLD,
        "original_functions": ["build_object_instances", "deduplicate_objects"],
        "mapped_instance_count": len(instances),
        "synonym_only_unique_count": len(names_synonym),
        "clip_unique_count": len(names_clip),
        "synonym_only_names": names_synonym,
        "clip_names": names_clip,
        "inventory_identical": names_synonym == names_clip,
        "clip_merges": [r for r in similarity_rows if r["similarity"] >= stage1.CLIP_MERGE_THRESHOLD],
        "pairwise_similarity_count": len(similarity_rows),
        "pairwise_similarities": similarity_rows,
        "note": "CLIP is actually loaded from the attempt-local offline checkpoint and passed into the original RAS deduplicate_objects function.",
    }
    out = RELATION_OUT / "clip_dedup_comparison.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
