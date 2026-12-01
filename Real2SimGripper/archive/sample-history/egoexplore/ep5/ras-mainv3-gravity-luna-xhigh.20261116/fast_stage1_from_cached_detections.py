#!/usr/bin/env python3
"""Re-run only original Stage1 relation inference from saved six-frame detections."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

RAS = Path("/tmp/ras-file015.UBAoo8")
ATTEMPT = Path(__file__).resolve().parent
SOURCE_OUT = ATTEMPT / "ras_gpu6"
OUT = Path(os.environ.get("RAS_FAST_STAGE1_OUT", ATTEMPT / "ras_gpu34_relations"))
VIDEO = Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
MAP = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
VLM = Path("/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B")
CACHE = ATTEMPT / "clip-offline"
CLIP_REPORT = ATTEMPT / "ras_gpu34_relations/clip_dedup_comparison.json"
sys.path.insert(0, str(RAS))

import tools.generate_scene_json_stage1 as stage1
from src.vlm_logger import set_vlm_log_dir


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    key_dir = OUT / "keyframes"
    key_dir.mkdir(parents=True, exist_ok=True)

    with np.load(MAP, allow_pickle=False) as m:
        source_rows = m["source_frames"].astype(int)
        map_rows = np.asarray(m["points"])
        confidences = np.asarray(m["confidence"])
        rgb = np.asarray(m["rgb"])
        extrinsics = np.asarray(m["w2c"])
        intrinsic = np.asarray(m["K_mean"])

    map_row_manifest = json.loads((SOURCE_OUT / "keyframes/map_rows_to_source_frames.json").read_text())
    selected_rows = sorted(int(row) for row in map_row_manifest)
    source_frame_ids = [int(map_row_manifest[str(row)]) for row in selected_rows]
    if source_frame_ids != [int(source_rows[row]) for row in selected_rows]:
        raise ValueError("Saved frame manifest does not match frozen map source frame IDs")

    conversations = [
        json.loads(line)
        for line in (SOURCE_OUT / "keyframes/vlm_conversation.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    detection_rows = [r for r in conversations if r.get("caller") == "stage1_detect"]
    if len(detection_rows) != len(selected_rows):
        raise ValueError(f"Expected {len(selected_rows)} cached detection responses, found {len(detection_rows)}")

    frame_paths_with_indices = []
    all_detections = []
    for row, record in zip(selected_rows, detection_rows):
        frame_path = key_dir / f"frame_source{int(source_rows[row]):06d}.png"
        Image.fromarray(rgb[row]).save(frame_path)
        Image.fromarray(rgb[row]).save(key_dir / f"frame_vid{row}.jpg", quality=95)
        frame_paths_with_indices.append((row, str(frame_path)))
        data = json.loads(stage1._extract_json_from_text(record["response"]))
        objects = data if isinstance(data, list) else data.get("objects", data.get("detections", []))
        h, w = rgb[row].shape[:2]
        valid = []
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            if "label" in obj and "name" not in obj:
                obj["name"] = obj.pop("label")
            bbox = obj.get("bbox", obj.get("bbox_2d"))
            if bbox and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                obj["center_x"] = (int(bbox[0]) + int(bbox[2])) // 2
                obj["center_y"] = (int(bbox[1]) + int(bbox[3])) // 2
                obj["bbox"] = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
            if "center_x" not in obj or "center_y" not in obj:
                obj["center_x"], obj["center_y"] = w // 2, h // 2
            if "name" in obj:
                valid.append(obj)
        all_detections.append({
            "frame_idx": row,
            "frame_path": str(frame_path),
            "objects": valid,
            "cached_response_timestamp": record.get("timestamp"),
        })

    detections_path = OUT / "cached_detections.json"
    detections_path.write_text(json.dumps(all_detections, indent=2), encoding="utf-8")
    vggt_results = {
        "extrinsics": extrinsics,
        "intrinsic": intrinsic,
        "world_points": map_rows[None],
        "world_points_conf": confidences[None],
        "colors": rgb,
    }
    object_instances = stage1.build_object_instances(all_detections, vggt_results)
    synonym_only = stage1.deduplicate_objects(object_instances, clip_matcher=None)
    stage1.CLIPSemanticMatcher.CLIP_LOCAL_PATH = str(CACHE)
    clip_matcher = stage1.CLIPSemanticMatcher(device="cpu")
    unique_objects = stage1.deduplicate_objects(object_instances, clip_matcher=clip_matcher)
    del clip_matcher
    clip_evidence = json.loads(CLIP_REPORT.read_text(encoding="utf-8"))
    synonym_names = sorted(obj["name"] for obj in synonym_only)
    clip_names = sorted(obj["name"] for obj in unique_objects)
    if clip_names != clip_evidence["clip_names"]:
        raise RuntimeError(f"Offline CLIP inventory mismatch: {clip_names}")
    if not unique_objects:
        raise RuntimeError("Original Stage1 object mapping/dedup produced no objects")

    sam_results = {
        "has_floor": None,
        "has_wall": None,
        "floor_masks": [],
        "wall_masks": [],
        "keyframe_floor_masks": {},
    }
    set_vlm_log_dir(str(key_dir))
    original_inference = stage1.vlm_inference

    def bounded_relation_inference(*args, **kwargs):
        kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens", 384)), 384)
        kwargs["caller"] = "stage1_relation_fast_clip"
        return original_inference(*args, **kwargs)

    stage1.vlm_inference = bounded_relation_inference
    print(f"Fast relation replay: {len(all_detections)} saved detections, "
          f"{len(object_instances)} mapped instances, {len(synonym_only)} synonym-only / "
          f"{len(unique_objects)} CLIP-deduplicated objects.", flush=True)

    model, processor = stage1.load_vlm_model(str(VLM))
    existing_relation = next((r for r in conversations if r.get("caller") == "unknown"), None)
    if existing_relation:
        token_count = len(processor.tokenizer(existing_relation.get("response", ""))["input_ids"])
        print(f"Prior original relation response: {len(existing_relation.get('response', ''))} chars, "
              f"{token_count} tokens; fast replay cap=384.", flush=True)

    start = time.time()
    relationships = stage1.vlm_judge_relationships(
        unique_objects,
        sam_results,
        frame_paths_with_indices,
        model,
        processor,
        all_detections=all_detections,
    )
    elapsed = time.time() - start
    del model, processor

    stage1_json = OUT / "scene_file-004_stage1.json"
    stage1.generate_scene_json(relationships, str(stage1_json))
    provenance = {
        "mode": "original Stage1 functions replayed from cached detections; no detection VLM prompts repeated",
        "source_video": str(VIDEO),
        "source_map": str(MAP),
        "source_map_sha256": sha256(MAP),
        "source_rows": selected_rows,
        "source_frame_ids": source_frame_ids,
        "detection_conversation_path": str(SOURCE_OUT / "keyframes/vlm_conversation.jsonl"),
        "detection_conversation_sha256": sha256(SOURCE_OUT / "keyframes/vlm_conversation.jsonl"),
        "detection_response_count": len(detection_rows),
        "cached_detections_json": str(detections_path),
        "cached_detections_json_sha256": sha256(detections_path),
        "map_to_object_functions": ["build_object_instances", "deduplicate_objects"],
        "clip_checkpoint_path": str(CACHE),
        "clip_weight_sha256": sha256(CACHE / "model.safetensors"),
        "clip_execution_device": "cpu",
        "clip_merge_threshold": stage1.CLIP_MERGE_THRESHOLD,
        "clip_comparison_path": str(CLIP_REPORT),
        "clip_unique_count": len(clip_names),
        "synonym_only_unique_count": len(synonym_names),
        "clip_merges": clip_evidence["clip_merges"],
        "relation_function": "vlm_judge_relationships",
        "relation_token_cap": 384,
        "relation_duration_seconds": elapsed,
        "scene_json": str(stage1_json),
        "scene_json_sha256": sha256(stage1_json),
        "relationships": relationships,
        "sam_floor_masks": "none; matches the original --use_sam no Stage1 invocation",
        "gpu_visibility": os.environ.get("CUDA_VISIBLE_DEVICES", "unspecified"),
    }
    (OUT / "fast_stage1_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"FAST_STAGE1_JSON_READY {json.dumps(provenance)}", flush=True)


if __name__ == "__main__":
    run()
