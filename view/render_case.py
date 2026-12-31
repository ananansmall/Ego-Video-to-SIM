#!/usr/bin/env python3
"""Stable post-stage media entry: reuse verified media or call existing renderers."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

VIEW = Path(__file__).resolve().parent
SRC = VIEW.parents[1]
AGENT = SRC / "agent合集/测试仿真agent"
REGISTRY_PATH = VIEW / "renderer_registry.json"
REFRESH = VIEW / "refresh_view.py"
RUN_MOBRT = SRC / "simulation_generation/run_mobrt_scene.sh"
MOBRT_SOURCE = SRC / "simulation_generation/MobRT"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def collect(value: Any, keys: set[str]) -> list[Any]:
    result: list[Any] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in keys:
                result.append(child)
            result.extend(collect(child, keys))
    elif isinstance(value, list):
        for child in value:
            result.extend(collect(child, keys))
    return result


def first_sha(value: Any, keys: set[str]) -> str | None:
    for item in collect(value, keys):
        if isinstance(item, str) and re.fullmatch(r"[0-9a-fA-F]{64}", item):
            return item.lower()
    return None


def safe_id(value: str) -> str:
    value = value.strip()
    if not value or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("--case-id accepts only letters, digits, dot, underscore, and dash")
    return value


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames,nb_read_frames",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream in source: {path}")
    stream = streams[0]
    raw_frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    count = int(raw_frames) if raw_frames not in (None, "N/A") else None
    duration = (data.get("format") or {}).get("duration")
    return {
        "codec": stream.get("codec_name"), "width": stream.get("width"),
        "height": stream.get("height"), "fps": stream.get("r_frame_rate"),
        "frame_count": count, "duration_seconds": float(duration) if duration else None,
    }


def load_acceptance(run_dir: Path) -> tuple[dict[str, Any] | None, Path | None]:
    for path in (run_dir / "acceptance.json", run_dir / "artifacts/acceptance/acceptance.json"):
        value = read_json(path)
        if value is not None:
            return value, path
    return None, None


def accepted_source_sha(acceptance: dict[str, Any] | None) -> str | None:
    if not acceptance:
        return None
    source = acceptance.get("source") or {}
    for key in ("video_sha256", "source_video_sha256", "sha256"):
        value = source.get(key)
        if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value):
            return value.lower()
    return first_sha(acceptance, {"source_video_sha256", "video_sha256"})


def accepted_glb_sha(acceptance: dict[str, Any] | None) -> str | None:
    if not acceptance:
        return None
    stage5 = acceptance.get("stage5") or {}
    final_glb = stage5.get("final_glb") or {}
    if final_glb.get("sha256"):
        return str(final_glb["sha256"]).lower()
    entity = acceptance.get("entity_render") or {}
    if entity.get("glb_sha256"):
        return str(entity["glb_sha256"]).lower()
    return first_sha(acceptance, {"final_glb_sha256", "glb_sha256"})


def preflight_source(video: Path, acceptance: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    if not video.is_file():
        raise FileNotFoundError(f"source video is missing: {video}")
    digest = sha256(video)
    expected = accepted_source_sha(acceptance)
    if expected and digest != expected:
        raise ValueError(f"HARD STOP: source SHA mismatch: supplied={digest}; acceptance={expected}")
    probe = probe_video(video)
    if not probe.get("frame_count"):
        raise ValueError(f"HARD STOP: ffprobe returned no source frame count: {video}")
    accepted_count = (acceptance.get("source") or {}).get("total_frames") if acceptance else None
    if accepted_count is not None and int(accepted_count) != probe["frame_count"]:
        raise ValueError(f"HARD STOP: source frame count mismatch: ffprobe={probe['frame_count']}; acceptance={accepted_count}")
    return digest, probe


def validate_glb(glb: Path, acceptance: dict[str, Any] | None) -> str:
    if not glb.is_file():
        raise FileNotFoundError(f"GLB is missing: {glb}")
    digest = sha256(glb)
    expected = accepted_glb_sha(acceptance)
    if expected and digest != expected:
        raise ValueError(f"HARD STOP: GLB SHA mismatch: supplied={digest}; acceptance={expected}")
    return digest


def point_source_sha(pointcloud: Path) -> str | None:
    for path in (pointcloud.parent / "provenance.json",
                 pointcloud.parent / "pointcloud_source_provenance.json",
                 pointcloud.with_suffix(".json")):
        value = read_json(path)
        found = first_sha(value, {"source_video_sha256", "video_sha256"}) if value else None
        if found:
            return found
    return None


def params(registry: dict[str, Any], mode: str) -> dict[str, Any]:
    return registry["renderers"][mode]["parameters"]


def find_cloud_reuse(run_dir: Path, point_hash: str, source_hash: str,
                     settings: dict[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    sidecars = sorted(run_dir.glob("artifacts/pointcloud_render/*/run.json"))
    sidecars += sorted(run_dir.glob("view/media/cloud/*/run.json"))
    shared_cloud = AGENT / "test/output/2026-12-11/eight-render-01/cloud"
    sidecars += sorted(shared_cloud.glob("*/run.json"))
    for sidecar in sidecars:
        meta = read_json(sidecar)
        if not meta:
            continue
        input_record = meta.get("input") or {}
        camera = meta.get("camera") or {}
        renderer = meta.get("renderer") or {}
        output = meta.get("outputs") or {}
        gif = Path(str(output.get("orbit_gif", "")))
        if not gif.is_absolute():
            gif = sidecar.parent / gif
        input_path = Path(str(input_record.get("path", "")))
        provenance = read_json(Path(str(input_record.get("source_provenance", ""))))
        proven_source_hash = first_sha(provenance, {"source_video_sha256", "video_sha256"}) if provenance else None
        actual = {
            "frame_count": camera.get("frame_count"),
            "image_size_px": camera.get("image_size_px"),
            "gif_frame_duration_ms": camera.get("gif_frame_duration_ms"),
            "projection": camera.get("projection"),
            "points_per_frame": input_record.get("rendered_sample_count"),
        }
        expected = {k: settings[k] for k in ("frame_count", "image_size_px", "gif_frame_duration_ms", "projection", "points_per_frame")}
        if (
            gif.is_file() and input_record.get("sha256") == point_hash
            and (not input_path.is_file() or sha256(input_path) == point_hash)
            and proven_source_hash in (None, source_hash)
            and actual == expected and renderer.get("backend") == settings["backend"]
            and (sidecar.resolve().is_relative_to(run_dir.resolve()) or proven_source_hash == source_hash)
        ):
            meta["_sidecar_path"] = str(sidecar.resolve())
            return gif.resolve(), meta
    return None


def gravity_profile(output, xyz, rgb, floor, glb=None, *, label="地板复核", profile_name=None):
    """Orthographic side profiles with a fixed world origin and scale."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import trimesh
    dest = Path(output) / "view/gravity"
    dest.mkdir(exist_ok=True, parents=True)
    xyz = np.asarray(xyz).reshape(-1, 3)
    rgb = np.asarray(rgb).reshape(-1, 3)
    valid = np.isfinite(xyz).all(1)
    xyz, rgb = xyz[valid], rgb[valid]
    floor = np.asarray(floor).reshape(-1, 3)
    floor = floor[np.isfinite(floor).all(1)]
    if not len(xyz):
        raise ValueError("No finite points for gravity profile")
    mesh = None
    if glb:
        scene = trimesh.load(str(glb), force="scene", process=False)
        verts = scene.dump(concatenate=True).vertices
        mesh = np.asarray(verts)[:, [0, 2, 1]].copy()
        mesh[:, 1] *= -1
        mesh = mesh[::max(1,len(mesh)//65000)]
    path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    font = ImageFont.truetype(path, 18)
    latin = ImageFont.truetype("DejaVuSans.ttf", 15)
    extent = max(float(np.percentile(np.linalg.norm(xyz[:, :2],axis=1),99.5)),.001)
    height = max(float(np.percentile(xyz[:,2],99.5)),.001)
    scale = min(480/extent, 360/height)
    frames = []
    for theta in np.arange(24)*np.pi/12:
        def pixels(p):
            x = p[:,0]*np.cos(theta)+p[:,1]*np.sin(theta)
            return np.rint(540+x*scale).astype(int),np.rint(445-p[:,2]*scale).astype(int)
        canvas = np.full((530,1080,3), [14,24,39],dtype=np.uint8)
        def draw_points(p, color):
            x,y=pixels(p)
            ok=(x>8)&(x<1071)&(y>61)&(y<490)
            canvas[y[ok],x[ok]]=color[ok] if isinstance(color,np.ndarray) else color
        draw_points(xyz,np.clip(rgb*.84+26,0,255).astype(np.uint8))
        draw_points(floor,[40,237,211])
        if mesh is not None:
            draw_points(mesh,[255,156,65])
        im=Image.fromarray(canvas)
        pen=ImageDraw.Draw(im)
        pen.text((24,15),label,font=font,fill="white")
        pen.text((548,15),"青色  地板点",font=font,fill="#28edd3")
        if glb:
            pen.text((736,15),"橙色  实体网格顶点",font=font,fill="#ff9c41")
        for i in range(8,1060,22):
            pen.line((i,445,i+12,445),fill="#ffdf57",width=1)
        pen.line((540,445,540,90),fill="#ffdf57",width=2)
        pen.polygon([(534,96),(546,96),(540,81)],fill="#ffdf57")
        pen.ellipse((535,440,545,450),fill="#ffdf57")
        pen.text((551,84),"+Z",font=latin,fill="#ffdf57")
        pen.text((550,453),"Z = 0",font=latin,fill="#ffdf57")
        pen.text((24,497),"正交侧视    黄色虚线为地面基准    原点固定    等比例旋转",font=font,fill="#c5d4e7")
        pen.text((945,498),f"{np.degrees(theta):03.0f} deg",font=latin,fill="white")
        frames.append(im)
    target=dest/(profile_name or ("mesh_profile.gif" if glb else "floor_profile.gif"))
    frames[0].save(target,save_all=True,append_images=frames[1:],duration=260,loop=0)
    return target


def render_cloud(case_id: str, run_dir: Path, video: Path, source_hash: str, pointcloud: Path,
                 point_hash: str, registry: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    side_source = point_source_sha(pointcloud)
    if side_source and side_source != source_hash:
        raise ValueError(f"HARD STOP: point-cloud source SHA mismatch: {side_source} != {source_hash}")
    helper = SRC / registry["renderers"]["cloud"]["implementation"]
    if not helper.is_file():
        raise FileNotFoundError(f"existing cloud renderer is missing: {helper}")
    spec = importlib.util.spec_from_file_location("_ras_existing_cloud_renderer", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import existing cloud renderer: {helper}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cid = safe_id(case_id)
    stage_root = run_dir / "view/.cache/pointcloud" / cid
    stage_case = stage_root / cid
    stage_case.mkdir(parents=True, exist_ok=True)
    original_provenance = read_json(pointcloud.parent / "provenance.json") or {}
    coordinate_mode = "raw" if pointcloud.name.lower().startswith("raw") or str(original_provenance.get("coordinate_mode", "")).lower() == "raw" else "aligned"
    input_name = "raw.ply" if coordinate_mode == "raw" else "aligned.ply"
    staged = stage_case / input_name
    if staged.exists() or staged.is_symlink():
        if staged.resolve() != pointcloud.resolve():
            staged.unlink()
    if not staged.exists():
        staged.symlink_to(pointcloud.resolve())
    write_json(stage_case / "provenance.json", {
        "source_video": str(video.resolve()), "source_video_sha256": source_hash,
        "source_pointcloud": str(pointcloud.resolve()), "source_pointcloud_sha256": point_hash,
        "coordinate_mode": coordinate_mode, "points_units": original_provenance.get("points_units"),
        "input_transform_applied_once": original_provenance.get("input_transform_applied_once"),
        "renderer_reapplied_transform": False,
    })
    write_json(stage_root / "manifest.json", {
        "case_id": cid, "source_video": str(video.resolve()), "source_video_sha256": source_hash,
        "source_pointcloud": str(pointcloud.resolve()), "source_pointcloud_sha256": point_hash,
    })
    case = {
        "name": cid, "status": "Gravity and floor status are in the same-source acceptance record",
        "status_en": "unverified", "verdict": "Existing point coordinates are read without transformation",
        "verdict_source": str(run_dir / "acceptance.json"), "z0": "z=0 follows supplied point-cloud coordinates",
        "gravity": "Not inferred by renderer", "input": input_name,
    }
    module.SRC = stage_root
    module.RUN = run_dir / "view/media/cloud"
    module.CASES = {cid: case}
    settings = params(registry, "cloud")
    module.run_case(cid, int(settings["frame_count"]), int(settings["points_per_frame"]))
    gif = module.RUN / cid / "orbit.gif"
    sidecar = module.RUN / cid / "run.json"
    meta = read_json(sidecar) or {}
    meta["case_id"] = cid
    meta["input"]["path"] = str(pointcloud.resolve())
    meta["input"]["sha256"] = point_hash
    meta["input"]["source_video"] = str(video.resolve())
    meta["input"]["source_video_sha256"] = source_hash
    meta["input"]["source_provenance"] = str(stage_case / "provenance.json")
    meta["input"]["renderer_reapplied_transform"] = False
    meta["outputs"]["orbit_gif"] = str(gif.resolve())
    write_json(sidecar, meta)
    if not gif.is_file():
        raise RuntimeError(f"cloud renderer did not produce {gif}")
    return gif.resolve(), {
        "status": "rendered", "renderer": str(helper), "renderer_sha256": sha256(helper),
        "parameters": settings, "sidecar": str(sidecar),
        "source_pointcloud_sha256": point_hash, "source_video_sha256": source_hash,
    }


def axis_record() -> dict[str, Any]:
    return {
        "name": "y_up_to_z_up_once",
        "matrix": [[1.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, -1.0, 0.0],
                   [0.0, 1.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 1.0]],
    }


def convert_glb_for_view(glb: Path, destination: Path) -> dict[str, Any]:
    import numpy as np
    import trimesh
    loaded = trimesh.load(str(glb), force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        nodes = [("mesh_0", np.eye(4), loaded)]
    else:
        nodes = []
        for index, node in enumerate(loaded.graph.nodes_geometry):
            transform, geom_name = loaded.graph[node]
            nodes.append((str(node or f"mesh_{index}"), np.asarray(transform, dtype=float),
                          loaded.geometry[geom_name].copy()))
    if not nodes:
        raise ValueError(f"No triangle geometry in GLB: {glb}")
    rotation = np.asarray(axis_record()["matrix"], dtype=float)
    output_scene = trimesh.Scene()
    before, after = [], []
    for index, (name, node_transform, geometry) in enumerate(nodes):
        geometry = geometry.copy()
        geometry.apply_transform(node_transform)
        before.append(geometry.bounds.copy())
        geometry.apply_transform(rotation)
        after.append(geometry.bounds.copy())
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or f"mesh_{index}"
        output_scene.add_geometry(geometry, geom_name=f"view_geom_{index}_{safe_name}",
                                  node_name=f"view_node_{index}_{safe_name}", transform=np.eye(4))
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_scene.export(str(destination), file_type="glb")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"axis-normalized view copy was not written: {destination}")
    return {
        "matrix": rotation.tolist(), "application": "once after GLB node-world transform",
        "source_glb_unchanged": True, "geometry_node_count": len(nodes),
        "bounds_before": [np.min([b[0] for b in before], axis=0).tolist(),
                          np.max([b[1] for b in before], axis=0).tolist()],
        "bounds_after": [np.min([b[0] for b in after], axis=0).tolist(),
                         np.max([b[1] for b in after], axis=0).tolist()],
        "view_glb_sha256": sha256(destination),
    }


def mesh_sidecar(run_dir: Path, case_id: str) -> Path:
    return run_dir / "view" / f"mesh_{safe_id(case_id)}.json"


def find_mesh_reuse(run_dir: Path, case_id: str, source_hash: str, glb_hash: str,
                    renderer_hash: str, settings: dict[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    metadata = read_json(mesh_sidecar(run_dir, case_id))
    if not metadata:
        return None
    output = metadata.get("output") or {}
    gif = Path(str(output.get("gif", "")))
    expected = {
        "source_video_sha256": source_hash, "source_glb_sha256": glb_hash,
        "renderer_sha256": renderer_hash, "parameters": settings, "axis_transform": axis_record(),
    }
    if not gif.is_absolute():
        gif = run_dir / gif
    if gif.is_file() and all(metadata.get(key) == value for key, value in expected.items()):
        if output.get("gif_sha256") == sha256(gif):
            return gif.resolve(), metadata
    return None


def render_mesh(case_id: str, run_dir: Path, video: Path, source_hash: str, glb: Path,
                glb_hash: str, registry: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    settings = params(registry, "mesh")
    helper_candidates = [
        run_dir / "artifacts/render_glb_orbit.py",
        SRC / registry["renderers"]["mesh"]["fallback_implementation"],
    ]
    helper = next((path for path in helper_candidates if path.is_file()), None)
    if helper is None:
        raise FileNotFoundError("existing pyrender orbit helper is missing")
    renderer_hash = sha256(helper)
    temp_glb = run_dir / "view/.cache/mesh" / safe_id(case_id) / "scene_y_up_to_z_up.glb"
    axis_audit = convert_glb_for_view(glb, temp_glb)
    output_dir = run_dir / "view/media/mesh" / safe_id(case_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = run_dir / "view/logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"mesh_{safe_id(case_id)}.log"
    command = [sys.executable, str(helper), str(output_dir), str(temp_glb), safe_id(case_id)]
    env = os.environ.copy()
    env["PYOPENGL_PLATFORM"] = settings.get("backend", "egl")
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, cwd=str(run_dir), env=env, stdout=log, stderr=subprocess.STDOUT)
    gif = output_dir / "entity_orbit.gif"
    png = output_dir / "entity_orbit_000.png"
    if proc.returncode != 0 or not gif.is_file():
        raise RuntimeError(f"existing pyrender helper failed ({proc.returncode}); see {log_path}")
    data = {
        "case_id": safe_id(case_id), "source_video_sha256": source_hash,
        "source_glb": str(glb.resolve()), "source_glb_sha256": glb_hash,
        "renderer": str(helper.resolve()), "renderer_sha256": renderer_hash,
        "parameters": settings, "axis_transform": axis_record(), "axis_audit": axis_audit,
        "output": {"gif": str(gif.resolve()), "gif_sha256": sha256(gif), "gif_bytes": gif.stat().st_size,
                   "png": str(png.resolve()) if png.is_file() else None,
                   "png_sha256": sha256(png) if png.is_file() else None},
        "status": "rendered", "source_glb_unchanged": True,
    }
    write_json(mesh_sidecar(run_dir, case_id), data)
    return gif.resolve(), data


def find_graph(run_dir: Path, simulation_dir: Path | None) -> Path | None:
    candidates = []
    if simulation_dir:
        candidates += [simulation_dir / "relations_scene_graph.json",
                       simulation_dir.parent / "relations_scene_graph.json"]
    candidates += [run_dir / "relations_scene_graph.json", run_dir / "final_relations.json",
                  run_dir / "artifacts/relations_scene_graph.json"]
    return next((path for path in candidates if path.is_file()), None)


def camera_index_semantics(source: str) -> str:
    value = source.lower()
    if value.endswith("/extrinsics") or value == "extrinsics":
        return "stage2_sample_indices"
    if "source_view_calibration" in value or "source_frame" in value:
        return "source_video_frame_ids"
    return "indexed_camera_values_unmapped"


def get_camera_ids(run_dir: Path, acceptance: dict[str, Any] | None,
                   simulation_dir: Path | None) -> tuple[list[int] | None, str]:
    if acceptance:
        calibration = (acceptance.get("mobrt_sapien_physx") or {}).get("source_view_calibration") or {}
        frames = calibration.get("frames")
        if isinstance(frames, list):
            values = [int(item["id"]) for item in frames if isinstance(item, dict) and "id" in item]
            if values:
                return values, "acceptance.mobrt_sapien_physx.source_view_calibration.frames"
    roots = [run_dir] + ([simulation_dir] if simulation_dir else [])
    for root in roots:
        for name in ("camera_source_index.json", "source_camera_index.json", "source_views.json"):
            for path in (root / name, root / "artifacts" / name):
                data = read_json(path)
                if data:
                    for value in collect(data, {"frame_ids", "source_frame_ids", "camera_frame_ids"}):
                        if isinstance(value, list) and value:
                            try:
                                return [int(frame) for frame in value], str(path)
                            except (ValueError, TypeError):
                                pass
        for ext in root.glob("**/extrinsics"):
            if any(part in (".cache", "cache", "tmp", "temp") for part in ext.parts):
                continue
            ids = []
            for path in ext.glob("*.txt"):
                try:
                    ids.append(int(path.stem))
                except ValueError:
                    pass
            if ids:
                return sorted(set(ids)), str(ext)
    return None, "no frame-indexed camera list; ffprobe video count is used"


def graph_audit(graph_path: Path, glb: Path, source_hash: str) -> dict[str, Any]:
    graph = read_json(graph_path)
    if not graph:
        raise ValueError(f"relationship graph is unreadable: {graph_path}")
    graph_source = first_sha(graph, {"source_video_sha256", "video_sha256"})
    if graph_source and graph_source != source_hash:
        raise ValueError(f"HARD STOP: relation graph source SHA mismatch: {graph_source} != {source_hash}")
    objects = graph.get("scene_graph_objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("relationship graph has no scene_graph_objects")
    names = [str(item.get("instance") or item.get("name") or "") for item in objects if isinstance(item, dict)]
    if not names or any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("relationship graph has missing or duplicate instance names")
    known = set(names)
    for item in objects:
        parent = item.get("parent")
        if parent not in (None, "floor", "parent_unverified", "unknown", "unverified") and parent not in known:
            raise ValueError(f"relationship parent {parent!r} is not in the scene graph")
    import trimesh
    mesh = trimesh.load(str(glb), force="scene", process=False)
    node_names = {str(node) for node in mesh.graph.nodes_geometry}
    missing = sorted(known - node_names)
    if missing:
        raise ValueError(f"relationship instances missing in GLB node graph: {missing}; found={sorted(node_names)}")
    return {
        "relationship_graph": str(graph_path.resolve()), "relationship_graph_sha256": sha256(graph_path),
        "relationship_source_video_sha256": graph_source, "relationship_instances": names,
        "glb_node_names": sorted(node_names), "instance_nodes_match": True,
    }


def verify_simulation_reuse(run_dir: Path, simulation_dir: Path, source_hash: str,
                            video_probe: dict[str, Any], glb_hash: str | None,
                            acceptance: dict[str, Any] | None, audit: dict[str, Any],
                            camera_ids: list[int] | None, camera_index: str) -> tuple[Path, Path | None, dict[str, Any]] | None:
    if not acceptance or accepted_source_sha(acceptance) != source_hash:
        return None
    expected_glb = accepted_glb_sha(acceptance)
    if glb_hash and expected_glb != glb_hash:
        return None

    review = read_json(simulation_dir / "review.json")
    check = read_json(simulation_dir / "check.json")
    native = read_json(simulation_dir / "native_import_provenance.json")
    input_data = (review or {}).get("input") or read_json(simulation_dir / "input.json") or {}
    if not check or not input_data:
        return None
    if review and review.get("source_views") not in ("rendered", "passed", True):
        return None

    old_video = input_data.get("video")
    if old_video and Path(old_video).is_file() and sha256(Path(old_video)) != source_hash:
        return None
    old_mesh = input_data.get("mesh")
    if old_mesh and glb_hash:
        candidate = run_dir / str(old_mesh)
        if candidate.is_file() and sha256(candidate) != glb_hash:
            return None
    if native:
        native_source = native.get("source_video_sha256")
        native_glb = native.get("stage5_glb_sha256") or native.get("raw_mainv3_stage5_sha256")
        if native_source and native_source != source_hash:
            return None
        if glb_hash and native_glb and native_glb != glb_hash:
            return None

    source_data = acceptance.get("source") or {}
    accepted_frames = source_data.get("total_frames")
    total_frames = video_probe.get("frame_count")
    if accepted_frames is not None and int(accepted_frames) != total_frames:
        return None
    if camera_ids and any(frame < 0 or frame >= int(total_frames) for frame in camera_ids):
        return None

    accepted_physics = acceptance.get("mobrt_sapien_physx") or acceptance.get("physics") or {}
    mp4_record = accepted_physics.get("mp4") or {}
    accepted_media = acceptance.get("media") or {}
    mp4_path_value = mp4_record.get("path") or accepted_media.get("physics_mp4")
    if not mp4_path_value:
        return None
    mp4 = Path(str(mp4_path_value))
    if not mp4.is_absolute():
        mp4 = run_dir / mp4

    gif_path_value = accepted_media.get("physics_gif")
    if not gif_path_value:
        gif_path_value = (acceptance.get("artifacts") or {}).get("simulator_gif", {}).get("path")
    gif = Path(str(gif_path_value)) if gif_path_value else simulation_dir / "simulator.gif"
    if gif_path_value and not gif.is_absolute():
        gif = run_dir / gif

    decode_path_value = accepted_media.get("media_decode_json")
    decode = None
    if decode_path_value:
        decode_path = Path(str(decode_path_value))
        if not decode_path.is_absolute():
            decode_path = run_dir / decode_path
        decode = read_json(decode_path)
    expected_mp4_sha = mp4_record.get("sha256")
    expected_gif_sha = (acceptance.get("artifacts") or {}).get("simulator_gif", {}).get("sha256")
    if decode:
        mp4_decode = decode.get("mp4") or {}
        if not expected_mp4_sha:
            expected_mp4_sha = mp4_decode.get("sha256")
        if not expected_gif_sha and gif:
            gif_decode = (decode.get("gifs") or {}).get(gif.name) or {}
            expected_gif_sha = gif_decode.get("sha256")
    if not mp4.is_file() or (expected_mp4_sha and sha256(mp4) != expected_mp4_sha):
        return None
    if gif and (not gif.is_file() or (expected_gif_sha and sha256(gif) != expected_gif_sha)):
        gif = None

    # Legacy accepted runs may store an input.json plus native-import provenance instead
    # of review.json. Require their source-view media evidence before reusing the replay.
    if not review:
        source_evidence = [
            accepted_media.get("source_frame_0_comparison_gif"),
            accepted_media.get("source_camera_cloud_glb_overlay_gif"),
        ]
        if not any(Path(str(path)).is_file() for path in source_evidence if path):
            return None
    check_passed = check.get("passed")
    physics_passed = accepted_physics.get("passed")
    if physics_passed is not None and bool(physics_passed) != bool(check_passed):
        return None

    return mp4.resolve(), gif.resolve() if gif else None, {
        "status": "reused", "source_video_sha256": source_hash,
        "source_frame_count_ffprobe": total_frames,
        "source_frame_count_acceptance": accepted_frames,
        "camera_indices": camera_ids, "camera_index_source": camera_index,
        "camera_count": len(camera_ids) if camera_ids else None,
        "camera_index_semantics": camera_index_semantics(camera_index),
        "camera_count_note": (f"{len(camera_ids)} camera indices are recorded; semantics={camera_index_semantics(camera_index)}; all index values are nonnegative." if camera_ids else
            "No frame-indexed camera list was present; accepted source identity and ffprobe frame count were checked."),
        "source_glb_sha256": glb_hash, "accepted_glb_sha256": expected_glb,
        "relationship_graph_sha256": audit["relationship_graph_sha256"],
        "native_check_passed": check_passed,
        "native_source_review_passed": review.get("automatic_checks_passed") if review else None,
        "native_input_record": str(simulation_dir / ("review.json" if review else "input.json")),
        "native_import_provenance": str(simulation_dir / "native_import_provenance.json") if native else None,
        "mp4": str(mp4.resolve()), "gif": str(gif.resolve()) if gif else None,
    }



def isolated_mobrt_root(run_dir: Path) -> Path:
    destination = run_dir / "cache/sandbox/simulation_generation/MobRT"
    marker = destination / ".render_case_sandbox.json"
    source = MOBRT_SOURCE.resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"MobRT sandbox path is not a directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    if marker.is_file():
        if (read_json(marker) or {}).get("source_root") != str(source):
            raise ValueError(f"MobRT sandbox belongs to another source tree: {destination}")
    else:
        ignored = {".scratch", "logs", "outputs", "output", "results", "runs", "cache", "tmp", "temp"}
        for child in source.iterdir():
            if child.name in ignored or child.name.startswith("."):
                continue
            target = destination / child.name
            if target.exists() or target.is_symlink():
                if target.resolve() != child.resolve():
                    raise ValueError(f"refusing to replace existing MobRT sandbox entry: {target}")
            else:
                target.symlink_to(child.resolve(), target_is_directory=child.is_dir())
        write_json(marker, {"source_root": str(source), "source_script": str(RUN_MOBRT.resolve()),
                            "runtime_writes": "run-local .scratch, tmp and XDG/HF/Torch caches"})
    if not (destination / "src").exists():
        raise FileNotFoundError(f"MobRT sandbox lacks src link: {destination}")
    return destination


def link_source_camera(run_dir: Path, sim_input: Path) -> int:
    """Expose aligned RAS cameras under MobRT's --ras-dir without copying frames."""
    rgb = {p.stem for p in (run_dir / "color").glob("*")
           if p.stem.isdecimal() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    ids = rgb.intersection(p.stem for p in (run_dir / "extrinsics").glob("*.txt"))
    for name in ("intrinsic.txt", "extrinsics", "color"):
        source, target = run_dir / name, sim_input / name
        if target.exists() or target.is_symlink():
            if target.resolve() != source.resolve():
                raise ValueError(f"Conflicting simulation camera input: {target}")
        elif source.exists():
            target.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    return len(ids) if (run_dir / "intrinsic.txt").is_file() else 0


def stage_trace(ras, output):
    """Offline synchronized Z-up previews of verified GLB states, no new solver."""
    import trimesh
    import numpy as np
    ras,output=Path(ras),Path(output)
    sim=output/"stage_snapshots"
    meta=read_json(sim/"snapshots.json")
    check=read_json(output/"check.json")
    if sha256(ras/"final_scene_stage5.glb")!=meta["stage5_sha256"] or sha256(output/"check.json")!=meta["check_sha256"]:
        raise ValueError("Trace provenance mismatch")
    files=[ras/"final_scene_basic.glb",ras/"final_scene_stage5.glb",sim/"stage6_import.glb",sim/"stage6_settled.glb"]
    records={}
    for i,path in enumerate(files):
        if i>1 and meta["files"][path.name]!=sha256(path):
            raise ValueError("Trace GLB changed")
        sc=trimesh.load(path,force="scene",process=False)
        for name in sorted(sc.graph.nodes_geometry):
            if name=="grid_z0":continue
            tf,key=sc.graph.get(name)
            mesh=sc.geometry[key]
            pts=trimesh.transform_points(np.asarray(mesh.vertices),tf)[:,[0,2,1]].copy()
            pts[:,1]*=-1
            box=np.asarray([pts.min(0),pts.max(0)])
            rec=records.setdefault(name,dict(states=[None]*4))
            idx=np.linspace(0,len(pts)-1,min(len(pts),2600),dtype=int)
            rec["states"][i]=dict(box=box.round(5).tolist(),p=np.rint(pts[idx]*10000).astype(int).ravel().tolist())
        del sc
    graph=read_json(ras/"relations_scene_graph.json")
    support=(read_json(output/"visual_support.json") or {}).get("objects",{})
    for row in graph["scene_graph_objects"]:
        name=row["instance"]
        rec=records.setdefault(name,dict(states=[None]*4))
        rec.update(parent=row["parent"],frames=check["objects"].get(name,{}).get("contact_frames"),
                   tilt=check.get("support_motion",{}).get(name,{}).get("peak_tilt_deg"),
                   coverage=support.get(name,{}).get("coverage"))
    trace=dict(nodes=records,passed=check["passed"],sha=meta["stage5_sha256"],paths=[str(p) for p in files])
    write_json(sim/"stage_trace.json",trace)
    return sim/"stage_trace.json"


def export_physics_stages(output, glb, expected_hash):
    """GLB snapshots from the exact visual resources loaded by SAPIEN."""
    import numpy as np
    import trimesh
    import yaml
    from scipy.spatial.transform import Rotation
    output, glb = Path(output).resolve(), Path(glb).resolve()
    src = read_json(output/"input.json")
    if sha256(Path(src["directory"])/src["mesh"]) != expected_hash or sha256(glb)!=expected_hash:
        raise ValueError("Simulation input hash mismatch")
    cfg = yaml.safe_load((output/"instance/scene/scene_cfg.yaml").read_text())
    poses = read_json(output/"check.json")["objects"]
    placement = read_json(output/"placement.json")
    ids = [o["name"] for o in cfg["objects"]]
    if not ids or len(set(ids))!=len(ids) or set(ids)!=set(poses) or set(ids)!=set(placement):
        raise ValueError("Sim actor IDs differ")
    dest = output/"stage_snapshots"
    dest.mkdir(exist_ok=True)
    manifest = dict(stage5_sha256=expected_hash, actors=ids, files={},
                    check_sha256=sha256(output/"check.json"),config_sha256=sha256(output/"instance/scene/scene_cfg.yaml"))
    existing = read_json(dest/"snapshots.json")
    if existing:
        if any(existing.get(k)!=v for k,v in manifest.items() if k!="files"):
            raise ValueError("Snapshot source changed")
        if len(existing["files"])!=2 or any(sha256(dest/k)!=v for k,v in existing["files"].items()):
            raise ValueError("Incomplete snapshots")
        return str(dest)
    y_up = trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])
    for stage in ("import","settled"):
        scene=trimesh.Scene()
        for obj in cfg["objects"]:
            name=obj["name"]
            mesh = trimesh.load(output.parents[2]/obj["resource"]["files"]["visual_mesh"],force="mesh",process=False)
            tf=np.eye(4)
            if stage=="import":
                if np.any(obj["default_orientation"]):
                    raise ValueError("Nonzero import angles require builder rotation convention")
                tf[:3,3]=obj["default_position"]
            else:
                tf[:3,3]=poses[name]["pos"]
                tf[:3,:3]=Rotation.from_quat(np.asarray(poses[name]["quat"])[[1,2,3,0]]).as_matrix()
            tf[:3,:3]*=np.asarray(obj["scale"])
            if not np.isfinite(tf).all():
                raise ValueError("Invalid pose")
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=y_up@tf)
        path=dest/("stage6_"+stage+".glb")
        scene.export(str(path))
        del scene
        check=trimesh.load(path,force="scene",process=False)
        if set(check.graph.nodes_geometry)!=set(ids):
            raise ValueError("GLB readback IDs differ")
        del check
        manifest["files"][path.name]=sha256(path)
    write_json(dest/"snapshots.json",manifest)
    return str(dest)


def run_simulation(run_dir: Path, video: Path, source_hash: str, video_probe: dict[str, Any],
                   glb: Path, glb_hash: str, audit: dict[str, Any],
                   acceptance: dict[str, Any] | None, simulation_dir: Path | None,
                   registry: dict[str, Any], camera_ids: list[int] | None,
                   camera_index: str, case_id: str) -> tuple[Path | None, Path | None, dict[str, Any]]:
    settings = registry["renderers"]["simulation"]
    accepted = accepted_source_sha(acceptance)
    graph_source = audit.get("relationship_source_video_sha256")
    if accepted and accepted != source_hash:
        raise ValueError(f"HARD STOP: accepted source SHA mismatch: {accepted} != {source_hash}")
    if graph_source and graph_source != source_hash:
        raise ValueError(f"HARD STOP: graph source SHA mismatch: {graph_source} != {source_hash}")
    if not accepted and not graph_source:
        raise ValueError("HARD STOP: no same-source SHA in acceptance or relationship graph")
    accepted_mesh = accepted_glb_sha(acceptance)
    if accepted_mesh and accepted_mesh != glb_hash:
        raise ValueError(f"HARD STOP: accepted GLB SHA mismatch: {accepted_mesh} != {glb_hash}")
    if int(video_probe["frame_count"]) < 1:
        raise ValueError("HARD STOP: source video has no counted frames")
    if not RUN_MOBRT.is_file() or not MOBRT_SOURCE.is_dir():
        raise FileNotFoundError("original MobRT launcher or source tree is missing")

    sim_input = run_dir / "view/.cache/simulation_input"
    sim_input.mkdir(parents=True, exist_ok=True)
    matched_views = link_source_camera(run_dir, sim_input)
    if os.getenv("RAS_STATIC_BACKGROUND") == "1" and os.getenv("RAS_ROOM_3DGS") != "1":
        bg = run_dir / "view/static_background.npz"
        if bg.is_file():
            import numpy as np
            with np.load(bg, allow_pickle=False) as data:
                if str(data["alignment_sha256"]) != sha256(run_dir / "coordinate_alignment.json"):
                    raise ValueError("Static background belongs to a different alignment")
            link_media(bg, sim_input / bg.name)
    print(f"Matched RAS camera frames: {matched_views}", flush=True)
    for source, target in ((glb, sim_input / glb.name),
                            (Path(audit["relationship_graph"]), sim_input / "relations_scene_graph.json")):
        if target.exists() or target.is_symlink():
            if target.resolve() != source.resolve():
                target.unlink()
        if not target.exists():
            target.symlink_to(source.resolve())
    sandbox = isolated_mobrt_root(run_dir)
    env = os.environ.copy()
    # New A03 layouts have already been solved against their instance clouds.
    graph = read_json(Path(audit["relationship_graph"])) or {}
    anchored = (glb.name == "final_scene_stage5.glb" and
                bool((graph.get("integrity") or {}).get("instance_fit")))
    policy = os.environ.get("RAS_IMPORT_POSE", "stage5" if anchored else "refit")
    if policy not in ("stage5", "refit"):
        raise ValueError("RAS_IMPORT_POSE must be stage5 or refit")
    env["RAS_IMPORT_POSE"] = policy
    if env.get("RAS_ROOM_3DGS") == "1":
        views = (Path(env["RAS_ROOM_VIEWS"]) if env.get("RAS_ROOM_VIEWS")
                 else run_dir / "view/room-3dgs/views").resolve()
        gs = read_json(views / "manifest.json")
        if not gs or gs["source_sha256"] != source_hash or gs["alignment_sha256"] != sha256(run_dir/"coordinate_alignment.json"):
            raise ValueError("3DGS source or alignment mismatch")
        if gs["intrinsic_sha256"] != sha256(run_dir/"intrinsic.txt") or len(gs["camera_sha256"]) != matched_views:
            raise ValueError("3DGS calibration mismatch")
        for fid, digest in gs["camera_sha256"].items():
            if sha256(run_dir/"extrinsics"/(fid+".txt")) != digest or not (views/(fid+".png")).is_file():
                raise ValueError("3DGS view mismatch: "+fid)
        env["RAS_ROOM_VIEWS"] = str(views)
    graph_meta = read_json(sim_input / "relations_scene_graph.json") or {}
    integrity = graph_meta.get("integrity") or {}
    if integrity.get("floor_fit_checked") or integrity.get("gravity_leveled_supports"):
        env.setdefault("RAS_FLOOR_CLEARANCE", "1")
    env["MOBRT_ROOT"] = str(sandbox)
    env["SCENE_PYTHON"] = str(settings["python"])
    tmp = run_dir / "tmp"
    cache = run_dir / "cache"
    for path in (tmp, cache / "xdg", cache / "hf", cache / "torch"):
        path.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = env["TMP"] = env["TEMP"] = str(tmp)
    env["XDG_CACHE_HOME"] = str(cache / "xdg")
    env["HF_HOME"] = str(cache / "hf")
    env["TORCH_HOME"] = str(cache / "torch")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    command = ["bash", str(RUN_MOBRT), "--video", str(video.resolve()),
               "--ras-dir", str(sim_input.resolve()), "--mesh", glb.name, "--check-support"]
    logs = run_dir / "view/logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"simulation_{safe_id(case_id)}.log"
    start = time.time()
    checks_root = sandbox / ".scratch/scene_checks"
    def attempt(settings_env, logfile):
        prior = set(checks_root.glob("video-*"))
        with logfile.open("w", encoding="utf-8") as log:
            proc = subprocess.run(command, cwd=str(SRC), env=settings_env, stdout=log,
                                  stderr=subprocess.STDOUT)
        # The runner prints its mktemp directory first. Never adopt a concurrent run.
        with logfile.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                path = Path(line.strip())
                if path.name.startswith("video-") and path.parent == checks_root and path not in prior:
                    if path.is_dir():
                        return proc, path
        created = set(checks_root.glob("video-*")) - prior
        return proc, next(iter(created)) if len(created) == 1 else None

    process, output = attempt(env, log_path)
    recovery = None
    if (output is not None and env.get("RAS_PHYSICS_RETRY") == "1" and policy == "refit"
            and env.get("RAS_REFIT_POLICY", "auto") == "auto"):
        first = read_json(output / "check.json") or {}
        rows = first.get("objects") or {}
        failed = [name for name, row in rows.items() if row.get("contact_frames", 120) < 120
                  or row.get("drift_m", 0) >= .001 or row.get("min_z", 0) < -.002]
        tipped = [name for name, row in (first.get("support_motion") or {}).items()
                  if row.get("peak_tilt_deg", 0) > 5.]
        if first.get("passed") is False and failed:
            recovery = {"baseline": str(output), "baseline_log": str(log_path),
                        "failed_objects": failed, "tipped_supports": tipped,
                        "baseline_exit_code": process.returncode, "selected": "baseline"}
            parents = {n: r.get("parent") for n, r in rows.items()}
            graph = read_json(sim_input / "relations_scene_graph.json") or {}
            expected = {node.get("instance") for node in graph.get("scene_graph_objects", [])
                        if isinstance(node, dict)}
            if expected != set(rows):
                recovery.update(reason="review_missing_or_unexpected_instances",
                                missing=sorted(expected - set(rows), key=str),
                                unexpected=sorted(set(rows) - expected))
            elif first.get("fixed_supports") or any(p not in rows and p != "floor" for p in parents.values()):
                recovery["reason"] = "review_fixed_or_unresolved_support"
            elif (output / "refit_retry.json").exists():
                recovery["reason"] = "observed_first_already_used"
            elif not any(parents[n] != "floor" for n in failed):
                recovery["reason"] = "review_floor_geometry"
            else:
                retry_log = log_path.with_suffix(".observed_first.log")
                proc2, out2 = attempt(dict(env, RAS_REFIT_POLICY="observed_first"), retry_log)
                second = (read_json(out2 / "check.json") or {}) if out2 else {}
                review2 = (read_json(out2 / "review.json") or {}) if out2 else {}
                same = parents == {n: r.get("parent") for n, r in (second.get("objects") or {}).items()}
                recovery.update(policy="observed_first", retry_log=str(retry_log),
                                retry_output=str(out2) if out2 else None, retry_exit_code=proc2.returncode,
                                same_objects_and_parents=same, retry_physics=second.get("passed"),
                                retry_source_review=review2.get("automatic_checks_passed"))
                if (same and proc2.returncode == 0 and second.get("passed") is True
                        and review2.get("automatic_checks_passed") is True and not second.get("fixed_supports")
                        and out2 and (out2 / "comparison.mp4").is_file()
                        and not any(r.get("peak_tilt_deg", 0) > 5.
                                    for r in (second.get("support_motion") or {}).values())):
                    process, output, log_path = proc2, out2, retry_log
                    recovery["selected"] = "observed_first"
                else:
                    recovery["reason"] = "review_support_geometry" if tipped else "review_placement_and_collision"
            (Path(recovery["baseline"]) / "physics_recovery.json").write_text(
                json.dumps(recovery, indent=2), encoding="utf-8")
    if output is None:
        return None, None, {
            "status": "failed", "reason": "original MobRT runner produced no scene-check directory",
            "command": command, "import_pose": policy, "exit_code": process.returncode, "log": str(log_path),
            "source_video_sha256": source_hash, "source_frame_count": video_probe["frame_count"],
            "camera_indices": camera_ids, "camera_index_source": camera_index,
            "glb_sha256": glb_hash, "relationship_graph_sha256": audit["relationship_graph_sha256"],
        }
    check = read_json(output / "check.json")
    review = read_json(output / "review.json")
    snapshots = None
    if check and policy=="stage5" and os.getenv("RAS_EXPORT_SIM_GLB","1")=="1":
        try:
            snapshots = export_physics_stages(output, glb, glb_hash)
            ras = Path(glb).resolve().parent
            if (ras / "final_scene_basic.glb").is_file() and (ras / "relations_scene_graph.json").is_file():
                try:
                    stage_trace(ras, output)
                except Exception as exc:
                    print("Stage trace unavailable:", exc, flush=True)
        except Exception as exc:
            snapshots = {"error": str(exc)}
            print("Simulation snapshot export failed:",exc,flush=True)
    mp4 = output / "comparison.mp4"
    gif = next((output / name for name in ("simulator.gif", "preview.gif", "comparison.gif")
                if (output / name).is_file()), None)
    return (mp4.resolve() if mp4.is_file() else None, gif.resolve() if gif else None, {
        "status": "rendered" if check and mp4.is_file() else "failed",
        "command": command, "import_pose": policy, "exit_code": process.returncode, "log": str(log_path),
        "physics_recovery": recovery, "simulation_snapshots": snapshots,
        "output_dir": str(output.resolve()), "elapsed_seconds": round(time.time() - start, 3),
        "source_video_sha256": source_hash, "source_frame_count": video_probe["frame_count"],
        "accepted_source_frame_count": (acceptance.get("source") or {}).get("total_frames") if acceptance else None,
        "camera_indices": camera_ids, "camera_index_source": camera_index,
        "camera_count": len(camera_ids) if camera_ids else None,
        "glb_sha256": glb_hash, "relationship_graph_sha256": audit["relationship_graph_sha256"],
        "native_check_passed": check.get("passed") if check else None,
        "source_view_check_passed": review.get("automatic_checks_passed") if review else None,
        "mp4_sha256": sha256(mp4) if mp4.is_file() else None,
        "gif_sha256": sha256(gif) if gif else None,
        "check_json": str(output / "check.json") if check else None,
        "review_json": str(output / "review.json") if review else None,
    })


def link_media(source: Path, destination: Path) -> Path:
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_file() and sha256(destination) == sha256(source):
            return destination.resolve()
        raise FileExistsError(f"refusing to overwrite view media: {destination}")
    destination.symlink_to(source)
    return destination


def register_case(case_id: str, run_dir: Path, acceptance: dict[str, Any] | None,
                  selected: set[str], media: dict[str, Path | None],
                  mesh_kind: str = "stage5", glb: Path | None = None) -> str:
    path = VIEW / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if cases == []:
        cases = {}
    if not isinstance(cases, dict):
        raise ValueError("cases.json must be an object keyed by case ID")
    key = next((k for k, value in cases.items()
                if Path(value.get("run_dir", "")).resolve() == run_dir.resolve()), case_id)
    if key in cases and Path(cases[key]["run_dir"]).resolve() != run_dir.resolve():
        key = case_id + "_" + hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]
    case = dict(cases.get(key, {}))
    case.setdefault("title", case_id)
    case["run_dir"] = str(run_dir.resolve())
    case.setdefault("status", (acceptance or {}).get("overall_status", "render outputs only; pipeline status pending"))
    case.setdefault("notes", [])
    sources = dict(case.get("media_sources") or {})
    category = {"cloud": "stage2", "mesh": mesh_kind, "simulation": "replay"}
    if "mesh" in selected and glb and media.get("mesh"):
        case.setdefault("mesh_inputs", {})[mesh_kind] = dict(path=str(glb), sha256=sha256(glb))
        if mesh_kind == "stage5":
            case["mesh_path_override"] = str(glb)
    for mode in selected:
        target = category[mode]
        output = media.get(mode)
        if output and output.is_file():
            prior = sources.get(target) or []
            sources[target] = [str(output.resolve())] + [item for item in prior if Path(item).resolve() != output.resolve()]
        else:
            # Only remove the viewer reference; preserve all historical files.
            sources[target] = []
    if "simulation" in selected:
        output = media.get("mp4")
        if output and output.is_file():
            prior = sources.get("mp4") or []
            sources["mp4"] = [str(output.resolve())] + [item for item in prior if Path(item).resolve() != output.resolve()]
        else:
            sources["mp4"] = []
    case["media_sources"] = sources
    cases[key] = case
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    subprocess.run([sys.executable, str(REFRESH)], cwd=str(SRC / "ReplicateAnyScene"), check=True)
    return key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--pointcloud", type=Path)
    parser.add_argument("--glb", type=Path)
    parser.add_argument("--mesh-stage", choices=("stage3", "stage5", "mobrt_layout"),
                        help="Set the comparison slot for a custom GLB filename")
    parser.add_argument("--simulation-dir", type=Path)
    parser.add_argument("--mode", choices=("all", "cloud", "mesh", "simulation"), default="all")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="reuse only matching media; missing modes stay explicit placeholders")
    args = parser.parse_args()
    try:
        case_id = safe_id(args.case_id)
        run_dir = args.run_dir.resolve(strict=True)
        video = args.source_video.resolve(strict=True)
        pointcloud = args.pointcloud.resolve(strict=True) if args.pointcloud else None
        glb = args.glb.resolve(strict=True) if args.glb else None
        simulation_dir = args.simulation_dir.resolve(strict=True) if args.simulation_dir else None
        mesh_kind = args.mesh_stage or {
            "final_scene_basic.glb": "stage3", "final_scene_initial.glb": "stage3",
            "final_scene_mobrt_a03.glb": "mobrt_layout",
        }.get(glb.name if glb else "", "stage5")
        mesh_id = case_id if mesh_kind == "stage5" else f"{case_id}_{mesh_kind}"
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        acceptance, acceptance_path = load_acceptance(run_dir)
        source_hash, video_probe = preflight_source(video, acceptance)
        glb_hash = validate_glb(glb, acceptance) if glb else None
        selected = {"cloud", "mesh", "simulation"} if args.mode == "all" else {args.mode}
        start = time.time()
        previous = read_json(run_dir / "view/render_case.json") or {}
        same_video = previous.get("source_video_sha256") == source_hash
        previous_media = dict(previous.get("media") or {}) if same_video else {}
        previous_paths = previous.get("media_paths") or {} if same_video else {}
        report: dict[str, Any] = {
            "schema_version": 1, "case_id": case_id, "run_dir": str(run_dir),
            "source_video": str(video), "source_video_sha256": source_hash,
            "source_video_probe": video_probe,
            "source_glb_sha256": glb_hash,
            "acceptance_path": str(acceptance_path) if acceptance_path else None,
            "acceptance_source_sha256": accepted_source_sha(acceptance),
            "selected_modes": sorted(set(previous.get("selected_modes", [])) | selected),
            "last_invocation_modes": sorted(selected), "reuse_existing_only": args.reuse_existing,
            "media": previous_media, "status": "completed",
        }
        media: dict[str, Path | None] = {"cloud": None, "mesh": None, "simulation": None, "mp4": None}
        if same_video:
            for mode in ("cloud", "mesh", "simulation", "mp4"):
                value = previous_paths.get(mode)
                path = Path(str(value)) if value else None
                item = previous_media.get(mode) or {}
                valid = path is not None and path.is_file()
                if mode == "cloud" and pointcloud and item.get("source_pointcloud_sha256") != sha256(pointcloud):
                    valid = False
                if mode in ("mesh", "simulation") and item.get("source_glb_sha256", item.get("glb_sha256")) != glb_hash:
                    valid = False
                if valid:
                    media[mode] = path.resolve()
        errors: list[str] = []

        if "cloud" in selected:
            item: dict[str, Any] = {"status": "placeholder"}
            try:
                if pointcloud is None:
                    item["reason"] = "no --pointcloud supplied"
                else:
                    point_hash = sha256(pointcloud)
                    settings = params(registry, "cloud")
                    reused = find_cloud_reuse(run_dir, point_hash, source_hash, settings)
                    if reused:
                        media["cloud"], metadata = reused
                        item = {"status": "reused", "media": str(media["cloud"]),
                                "source_pointcloud": str(pointcloud), "source_pointcloud_sha256": point_hash,
                                "source_video_sha256": source_hash, "parameters": settings,
                                "reused_sidecar": metadata.get("_sidecar_path"),
                                "reused_metadata": metadata.get("outputs", {}).get("orbit_gif")}
                    elif args.reuse_existing:
                        item["reason"] = "no cloud render matched the source, point-cloud hash, and renderer parameters"
                    else:
                        media["cloud"], detail = render_cloud(case_id, run_dir, video, source_hash, pointcloud, point_hash, registry)
                        item = dict(detail, media=str(media["cloud"]))
            except Exception as exc:
                errors.append(f"cloud: {exc}")
                item = {"status": "placeholder", "reason": str(exc), "traceback": traceback.format_exc()}
            report["media"]["cloud"] = item

        if "mesh" in selected:
            item = {"status": "placeholder"}
            try:
                if glb is None:
                    item["reason"] = "no --glb supplied"
                else:
                    settings = params(registry, "mesh")
                    helper = run_dir / "artifacts/render_glb_orbit.py"
                    if not helper.is_file():
                        helper = SRC / registry["renderers"]["mesh"]["fallback_implementation"]
                    renderer_hash = sha256(helper) if helper.is_file() else ""
                    reused = find_mesh_reuse(run_dir, mesh_id, source_hash, glb_hash, renderer_hash, settings)
                    if reused:
                        media["mesh"], prior = reused
                        item = {"status": "reused", "media": str(media["mesh"]),
                                "source_glb": prior.get("source_glb"),
                                "source_glb_sha256": glb_hash, "source_video_sha256": source_hash,
                                "renderer": prior.get("renderer"), "renderer_sha256": prior.get("renderer_sha256"),
                                "output": prior.get("output"), "axis_audit": prior.get("axis_audit"),
                                "parameters": settings, "axis_transform": axis_record()}
                    elif args.reuse_existing:
                        item["reason"] = "no mesh orbit has matching source/GLB hashes, renderer parameters, and the Y-up to Z-up transform"
                    else:
                        media["mesh"], detail = render_mesh(mesh_id, run_dir, video, source_hash, glb, glb_hash, registry)
                        item = dict(detail, media=str(media["mesh"]))
            except Exception as exc:
                errors.append(f"mesh: {exc}")
                item = {"status": "placeholder", "reason": str(exc), "traceback": traceback.format_exc()}
            report["media"]["mesh"] = item

        if "simulation" in selected:
            item = {"status": "placeholder"}
            try:
                if glb is None or glb_hash is None:
                    item["reason"] = "simulation requires the exact --glb input"
                else:
                    graph_path = find_graph(run_dir, simulation_dir)
                    if not graph_path:
                        item["reason"] = "no same-run relation graph; simulation was not launched"
                    else:
                        audit = graph_audit(graph_path, glb, source_hash)
                        camera_ids, camera_index = get_camera_ids(run_dir, acceptance, simulation_dir)
                        if camera_ids and any(i < 0 for i in camera_ids):
                            raise ValueError("HARD STOP: recorded camera index is negative")
                        semantics = camera_index_semantics(camera_index)
                        if semantics == "source_video_frame_ids" and camera_ids and any(i >= int(video_probe["frame_count"]) for i in camera_ids):
                            raise ValueError("HARD STOP: source camera frame ID is outside ffprobe frame count")
                        expected_samples = (acceptance.get("source") or {}).get("stage2_samples") if acceptance else None
                        if semantics == "stage2_sample_indices" and expected_samples is not None and camera_ids and len(camera_ids) != int(expected_samples):
                            raise ValueError(f"HARD STOP: source camera sample count {len(camera_ids)} != Stage2 sample count {expected_samples}")
                        reuse_dir = simulation_dir or run_dir / "artifacts/mobrt_native"
                        reused = verify_simulation_reuse(run_dir, reuse_dir, source_hash, video_probe, glb_hash,
                                                          acceptance, audit, camera_ids, camera_index)
                        if reused:
                            mp4, gif, detail = reused
                            media["mp4"] = link_media(mp4, run_dir / "view/media/simulation" / f"{case_id}_comparison.mp4")
                            if gif:
                                media["simulation"] = link_media(gif, run_dir / "view/media/simulation" / f"{case_id}_simulator.gif")
                            item = dict(detail, status="reused", mp4=str(media["mp4"]),
                                        media=str(media["simulation"]) if media["simulation"] else None,
                                        graph_audit=audit)
                        elif args.reuse_existing:
                            item = {"status": "placeholder",
                                    "reason": "no native replay matches source SHA, GLB SHA, relation graph, and source frame count",
                                    "graph_audit": audit, "source_frame_count": video_probe["frame_count"],
                                    "camera_indices": camera_ids, "camera_index_source": camera_index}
                        else:
                            mp4, gif, detail = run_simulation(run_dir, video, source_hash, video_probe, glb, glb_hash,
                                                              audit, acceptance, simulation_dir, registry,
                                                              camera_ids, camera_index, case_id)
                            if mp4:
                                media["mp4"] = link_media(mp4, run_dir / "view/media/simulation" / f"{case_id}_comparison.mp4")
                            if gif:
                                media["simulation"] = link_media(gif, run_dir / "view/media/simulation" / f"{case_id}_simulator.gif")
                            item = dict(detail, mp4=str(media["mp4"]) if media["mp4"] else None,
                                        media=str(media["simulation"]) if media["simulation"] else None,
                                        graph_audit=audit)
                            if not media["simulation"]:
                                item["gif_placeholder"] = "MobRT produced no simulator GIF; MP4 remains available when present"
            except Exception as exc:
                errors.append(f"simulation: {exc}")
                item = {"status": "placeholder", "reason": str(exc), "traceback": traceback.format_exc()}
            report["media"]["simulation"] = item

        report["elapsed_seconds"] = round(time.time() - start, 3)
        report["errors"] = errors
        if errors:
            report["status"] = "completed_with_mode_errors"
        report["media_paths"] = {key: str(value) if value else None for key, value in media.items()}
        output = run_dir / "view/render_case.json"
        write_json(output, report)
        # Keep a cache miss or a failed probe from erasing a previously published case.
        missing = [m for m in selected if not media.get(m)
                   and not (m == "simulation" and media.get("mp4"))]
        if errors or (args.reuse_existing and missing):
            report["publication"] = "skipped"
            report["missing_modes"] = sorted(missing)
            if not errors:
                report["status"] = "reuse_miss"
            write_json(output, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 1 if errors else 0
        import fcntl
        with (VIEW / ".register.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            case_key = register_case(case_id, run_dir, acceptance, selected, media, mesh_kind, glb)
        report["view_registry_key"] = case_key
        report["view_index"] = str(VIEW / "index.html")
        write_json(output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if errors else 0
    except Exception as exc:
        print(f"render_case hard stop: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
