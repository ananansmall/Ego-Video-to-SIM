#!/usr/bin/env python3
"""Resume original RAS mainv3 after its Stage1 JSON has been written."""

import argparse
import hashlib
import os
import json
import shutil
import sys
from pathlib import Path

RAS = Path("/tmp/ras-file015.UBAoo8")
ATTEMPT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("RAS_RESUME_OUTPUT_PATH", ATTEMPT / "ras_gpu6"))
VIDEO = Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4")
MAP = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/registration-keyframes.ruwkkg2l/ras_raw.npz")
STAGE1 = Path(os.environ.get("RAS_STAGE1_JSON", OUTPUT / "scene_file-004_stage1.json"))
VLM = Path("/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B")

sys.path.insert(0, str(RAS))
import mainv3


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def reuse_cached_stage1(input_video, output_path, vlm_checkpoint,
                        max_frames_stage1=6, vggt_max_frames=40):
    if not STAGE1.is_file():
        raise FileNotFoundError(f"Stage1 JSON has not been serialized: {STAGE1}")
    categories = json.loads(STAGE1.read_text(encoding="utf-8"))
    if not isinstance(categories, dict) or not categories:
        raise ValueError(f"Stage1 JSON is empty or invalid: {STAGE1}")

    source_keyframes = Path(os.environ.get("RAS_RESUME_KEYFRAMES", RAS / "assets" / "key_frames" / VIDEO.stem))
    target_keyframes = Path(output_path) / "keyframes"
    target_keyframes.mkdir(parents=True, exist_ok=True)
    copied = 0
    if source_keyframes.is_dir():
        for src in source_keyframes.iterdir():
            dst = target_keyframes / src.name
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)
                copied += 1

    manifest = {
        "stage1_json": str(STAGE1),
        "stage1_json_sha256": sha256(STAGE1),
        "source_video": str(VIDEO),
        "source_map": str(MAP),
        "source_map_sha256": sha256(MAP),
        "reused_categories": len(categories),
        "copied_keyframe_files": copied,
        "resume_mode": "original mainv3.main with only run_stage1 replaced by saved JSON reader",
    }
    (OUTPUT / "cached_stage1_resume_provenance.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("RESUME_FROM_CACHED_STAGE1 " + json.dumps(manifest), flush=True)
    return str(STAGE1), categories


def run():
    if not VIDEO.is_file() or not MAP.is_file():
        raise FileNotFoundError("Source video or frozen same-source map is missing")
    mainv3.run_stage1 = reuse_cached_stage1
    args = argparse.Namespace(
        input_video=str(VIDEO),
        input_images=None,
        output_path=str(OUTPUT),
        vlm_checkpoint=str(VLM),
        max_frames=40,
        vggt_model="vggt_omega",
        max_frames_stage1=6,
        enable_stage4=False,
        enable_stage5=False,
        stage5_method="scene_graph",
        stage4_iterations=8,
        stage4_temporal_radius=5,
        stage4_use_mast3r=False,
        enable_stage6=False,
        enable_physics_validation=False,
        physics_sim_steps=300,
    )
    mainv3.main(args)


if __name__ == "__main__":
    run()
