#!/usr/bin/env python3
"""Render one existing physical trace twice with the project's SAPIEN renderer.

A uses default scene lighting. B changes actual SAPIEN ambient and directional
lights. Both renders reuse the same package, trace states, scene geometry, and
camera setup; this is offline rendering, not a dynamics rerun.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

DEFAULT_PACKAGE_REL = Path("inputs/tabletop/7/frozen/package")
DEFAULT_TRACE_REL = Path("outputs/experiments/tabletop7-friction.nnzytu46/tabletop-7/7/baseline/exec_trace.npz")

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def state_sha(trace):
    h = hashlib.sha256()
    for key in ("source_frames", "base_se2", "q_actual", "actual_object"):
        arr = np.ascontiguousarray(trace[key])
        h.update(key.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.dtype.str.encode())
        h.update(arr.tobytes())
    return h.hexdigest()

def load_renderer(repo):
    source = repo / "examples/tabletop/7/replay_frozen.py"
    sys.path.insert(0, str(repo / "pipeline/shared"))
    sys.path.insert(0, str(repo / "scripts/compat"))
    spec = importlib.util.spec_from_file_location("r1_tabletop7_replay_frozen", source)
    rf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rf)
    # Source-scene rendering otherwise attempts a dataset export that requires
    # a physics verdict; this A/B consumes the renderer output only.
    rf.export_dataset = lambda *args, **kwargs: None
    return rf, source

def visual_mesh_manifest(urdf_path):
    root = ET.parse(urdf_path).getroot()
    result = []
    for link in root.findall("link"):
        for mesh in link.findall("./visual/geometry/mesh"):
            fn = mesh.get("filename")
            if fn:
                path = Path(urdf_path).parent / fn[2:] if fn.startswith("./") else Path(fn)
                result.append((fn, sha(path)))
    return len(result), hashlib.sha256(
        json.dumps(sorted(result), separators=(",", ":")).encode()).hexdigest()

def repo_relative(path, repo):
    try:
        return str(Path(path).resolve().relative_to(repo))
    except ValueError:
        return str(Path(path).resolve())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True,
                        help="repository root; relative package/trace inputs resolve from here")
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_REL)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE_REL)
    parser.add_argument("--out", type=Path, required=True,
                        help="explicit result directory; created if absent")
    args = parser.parse_args()
    repo = args.repo.resolve()
    package = (args.package if args.package.is_absolute() else repo / args.package).resolve()
    trace_path = (args.trace if args.trace.is_absolute() else repo / args.trace).resolve()
    out_root = args.out.resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"result directory must be empty: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    rf, source_renderer = load_renderer(repo)

    targets = np.load(package / "paired_targets.npz")
    meta = json.loads((package / "geometry.json").read_text())
    supports = meta["supports"]
    finish = meta.get("finish_456", meta.get("mobile_release"))
    scene_asset = package / "scene_assets" if (package / "scene_assets").is_dir() else (
        Path(finish["scene_asset"]) if finish is not None else None)
    scene_meshes = scene_asset if meta.get("full_scene") is not None else None
    package_digest = rf.package_sha256(package)
    fps = float(targets["video_fps"])
    frames = np.asarray(targets["src_frames"])
    with np.load(trace_path) as tr:
        trace_digest = sha(trace_path)
        if str(tr["package_sha256"]) != package_digest or not np.array_equal(tr["source_frames"], frames):
            raise ValueError("trace/package/frame identity mismatch")
        substeps_total = int(tr["physics_substeps"].sum())
        if len(frames) != 113 or substeps_total != 941:
            raise ValueError("expected the verified 113-frame, 941-substep tabletop-7 trace")
        physical_time = float(substeps_total * tr["dt"])
        signals_digest = state_sha(tr)

    default_build = rf.build_scene
    def render(label, light_variant=False):
        render_out = out_root / label
        render_out.mkdir(parents=True, exist_ok=True)
        if light_variant:
            def build_with_actual_light_change(*scene_args, **scene_kwargs):
                scene, robot, material = default_build(*scene_args, **scene_kwargs)
                # Actual SAPIEN scene lighting; B changes ambient fill and adds a
                # warm directional light. Its shadow map is disabled because the
                # project default directional light already owns the shadow map.
                scene.set_ambient_light([0.24, 0.25, 0.30])
                scene.add_directional_light(
                    [-0.65, -0.25, -1.0], [1.20, 0.92, 0.70], shadow=False)
                return scene, robot, material
            rf.build_scene = build_with_actual_light_change
        else:
            rf.build_scene = default_build
        try:
            rf.render_trace(package, render_out, supports, fps, frames,
                            package_digest, trace_path, scene_asset, scene_meshes)
        finally:
            rf.build_scene = default_build
        return render_out / "four_views.mp4"

    a_path = render("A_default_light", False)
    b_path = render("B_warm_key_low_ambient", True)
    ab_path = out_root / "lighting_ab_front.mp4"
    still_path = out_root / "lighting_ab_frame_000.png"
    reader_a = imageio.get_reader(a_path)
    reader_b = imageio.get_reader(b_path)
    if reader_a.count_frames() != len(frames) or reader_b.count_frames() != len(frames):
        raise ValueError("render frame count differs from trace")
    diff_sum = 0.0
    diff_max = 0
    different_pixels = 0
    total_pixels = 0
    with imageio.get_writer(ab_path, fps=fps, macro_block_size=8) as writer:
        for i in range(len(frames)):
            a_front = reader_a.get_data(i)[:360, :480, :3]
            b_front = reader_b.get_data(i)[:360, :480, :3]
            d = np.abs(a_front.astype(np.int16) - b_front.astype(np.int16))
            diff_sum += float(d.mean())
            diff_max = max(diff_max, int(d.max()))
            different_pixels += int(np.any(d != 0, axis=2).sum())
            total_pixels += int(d.shape[0] * d.shape[1])
            canvas = Image.fromarray(np.hstack((a_front, b_front)))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, 205, 27), fill=(0, 0, 0))
            draw.text((8, 6), "A: default SAPIEN light", fill=(255, 255, 255))
            draw.rectangle((480, 0, 650, 27), fill=(0, 0, 0))
            draw.text((488, 6), "B: warm key light", fill=(255, 255, 255))
            writer.append_data(np.asarray(canvas))
            if i == 0:
                canvas.save(still_path)
    reader_a.close()
    reader_b.close()

    urdf_path = Path(rf.bp.R1_URDF)
    visual_count, visual_digest = visual_mesh_manifest(urdf_path)
    scene_hashes = ({p.name: sha(p) for p in sorted(scene_asset.iterdir()) if p.is_file()}
                    if scene_asset is not None and scene_asset.is_dir() else {})
    manifest = {
        "scope": "offline rendering only; no dynamics rerun",
        "renderer": repo_relative(source_renderer, repo),
        "renderer_sha256": sha(source_renderer),
        "runner_sha256": sha(Path(__file__)),
        "scene_builder_sha256": sha(repo / "pipeline/shared/cb_large_range_sim.py"),
        "r1_scene_setup_sha256": sha(repo / "pipeline/shared/robotwin_r1_duck_grasp.py"),
        "trace": repo_relative(trace_path, repo),
        "trace_sha256": trace_digest,
        "package": repo_relative(package, repo),
        "package_sha256": package_digest,
        "scene_asset_hashes_sha256": scene_hashes,
        "r1_urdf_path": repo_relative(urdf_path, repo),
        "r1_urdf_sha256": sha(urdf_path),
        "r1_visual_mesh_count": visual_count,
        "r1_visual_meshes_sha256": visual_digest,
        "rendered_state_arrays": ["source_frames", "base_se2", "q_actual", "actual_object"],
        "rendered_state_arrays_sha256_A_B": signals_digest,
        "trace_frames": int(len(frames)),
        "trace_physics_substeps": substeps_total,
        "trace_physical_time_s": physical_time,
        "render_duration_at_fps_s": float(len(frames) / fps),
        "output": "lighting_ab_front.mp4",
        "output_sha256": sha(ab_path),
        "still": "lighting_ab_frame_000.png",
        "a_four_views": "A_default_light/four_views.mp4",
        "a_four_views_sha256": sha(a_path),
        "b_four_views": "B_warm_key_low_ambient/four_views.mp4",
        "b_four_views_sha256": sha(b_path),
        "front_camera_each_side": [480, 360],
        "combined_frame": [960, 360],
        "fps": fps,
        "lighting": {
            "A": {"ambient_rgb": [0.90, 0.90, 0.90],
                  "directional": {"direction": [0.3, 0.4, -1], "rgb": [0.40, 0.40, 0.40], "shadow": True}},
            "B": {"ambient_rgb": [0.24, 0.25, 0.30],
                  "additional_directional": {"direction": [-0.65, -0.25, -1.0], "rgb": [1.20, 0.92, 0.70], "shadow": False}}
        },
        "mean_abs_rgb_difference_A_B": diff_sum / len(frames),
        "max_abs_rgb_difference": diff_max,
        "fraction_of_front_view_pixels_changed": different_pixels / total_pixels,
        "limitations": [
            "A/B is a SAPIEN rendering comparison of an already executed physical trace; lighting never fed into control.",
            "It does not evaluate visual policy robustness, real camera photometry, exposure, sensor noise, or randomized geometry/materials.",
            "The selected physics trace has lift/carry/release event evidence but strict audit status FAIL; it is a valid trace input, not an all-threshold task pass."
        ]
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
