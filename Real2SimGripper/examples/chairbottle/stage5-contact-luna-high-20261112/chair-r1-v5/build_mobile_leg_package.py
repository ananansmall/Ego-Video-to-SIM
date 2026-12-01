#!/usr/bin/env python3
"""Build a hash-bound, manifest-driven paired R1 package from validated inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import trimesh

EXPECTED_V5_SHA = "adaffe33029a47cd569b6a6e3b03defa15bc1f7666e201e55dfa309a55addb57"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(manifest_path, value):
    path = Path(value)
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def need(data, key):
    if key not in data:
        raise ValueError(f"manifest is missing {key}")
    return data[key]


def validate_gates(path):
    gates = json.loads(path.read_text())
    wood = gates.get("gates", {}).get("wood_drop", {})
    white = gates.get("gates", {}).get("white_drop", {})
    if wood.get("pass") is not True or white.get("pass") is not True:
        raise ValueError("canonical manifest does not confirm both wood and white drop gates")
    for name, record in (("wood", wood), ("white", white)):
        evidence = Path(record.get("evidence", ""))
        if not evidence.is_file() or sha256(evidence) != record.get("evidence_sha256"):
            raise ValueError(f"{name} drop gate evidence is missing or hash-mismatched")
    return gates


def bottle_bottom(vertices, transform):
    return float(np.min(vertices @ transform[2, :3] + transform[2, 3]))


def static_visual_scene(source, dynamic_nodes, output):
    scene = trimesh.load(source, force="scene", process=False)
    dynamic = set(dynamic_nodes)
    found = dynamic & set(scene.graph.nodes_geometry)
    if found != dynamic:
        raise ValueError(f"dynamic nodes mismatch: expected {sorted(dynamic)}, found {sorted(found)}")
    visible = trimesh.Scene()
    y_up_to_z_up = np.eye(4)
    y_up_to_z_up[:3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
    for node in scene.graph.nodes_geometry:
        if node in dynamic:
            continue
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(y_up_to_z_up @ transform)
        visible.add_geometry(mesh, node_name=node, geom_name=f"{node}__visual",
                             transform=np.eye(4))
    visible.export(output)
    return visible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    m = json.loads(manifest_path.read_text())
    gates_path = resolve(manifest_path, need(m, "drop_gate_manifest"))
    gates = validate_gates(gates_path)

    source_manifest_path = resolve(manifest_path, need(m, "source_manifest"))
    source_manifest = json.loads(source_manifest_path.read_text())
    source_video = resolve(manifest_path, need(m, "source_video"))
    if sha256(source_video) != source_manifest["source_sha256"]:
        raise ValueError("source video does not match the RAS source manifest")
    cap = cv2.VideoCapture(str(source_video))
    try:
        video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()

    first, last = map(int, need(m, "source_range"))
    fps = float(need(m, "fps"))
    if not np.isclose(video_fps, fps) or video_frames <= last:
        raise ValueError(f"source video mismatch: frames={video_frames}, fps={video_fps}")
    source_video_sha = sha256(source_video)

    scene_glb = resolve(manifest_path, need(m, "v5_scene_glb"))
    scene_sha = sha256(scene_glb)
    if scene_sha != EXPECTED_V5_SHA:
        raise ValueError(f"unexpected v5 scene hash: {scene_sha}")
    stage_manifest = json.loads(resolve(manifest_path, need(m, "v5_support_hierarchy")).read_text())
    if stage_manifest.get("initial_scene_sha256") != scene_sha:
        raise ValueError("v5 support hierarchy does not match the selected scene")
    windows_path = resolve(manifest_path, need(m, "reviewed_source_windows_json"))
    windows = json.loads(windows_path.read_text())
    if windows.get("verified_mesh_collision") is not False:
        raise ValueError("source windows must remain explicitly timing-only")

    target_path = resolve(manifest_path, need(m, "targets_npz"))
    if sha256(target_path) != need(m, "targets_sha256"):
        raise ValueError("target file hash mismatch")
    with np.load(target_path, allow_pickle=False) as f:
        targets = {k: f[k] for k in f.files}
    frames = np.asarray(targets["src_frames"], dtype=int)
    if not np.array_equal(frames, np.arange(first, last + 1)):
        raise ValueError("target source indices must be contiguous and match source_range")
    if not np.isclose(float(targets["video_fps"]), fps):
        raise ValueError("paired target fps differs from the source video")
    n = len(frames)
    required = ("grip", "grip_states", "T_world_pad", "T_pad_object", "T_world_object",
                "T_world_gripper", "T_gripper_object")
    if any(k not in targets for k in required):
        raise ValueError(f"target file must contain {required}")
    if any(len(targets[k]) != n for k in required):
        raise ValueError("paired target arrays do not match the contiguous source frame count")
    if not np.allclose(targets["T_world_pad"] @ targets["T_pad_object"],
                       targets["T_world_object"], atol=1e-6):
        raise ValueError("pad/object transforms do not reconstruct world object poses")
    if not np.allclose(targets["T_world_gripper"] @ targets["T_gripper_object"],
                       targets["T_world_object"], atol=1e-6):
        raise ValueError("gripper/object transforms do not reconstruct world object poses")

    release_event = windows["events"]["white_chair_release_start"]["source_window_inclusive"]
    release_idx = np.flatnonzero(np.asarray(targets["grip_states"]) >= 5)
    if not len(release_idx):
        raise ValueError("target timeline has no release request")
    release_frame = int(frames[release_idx[0]])
    if not int(release_event[0]) <= release_frame <= int(release_event[1]):
        raise ValueError(f"release request F{release_frame} is outside reviewed white release window")
    seat_frame = int(need(m, "seat_frame_source"))
    if seat_frame >= release_frame or seat_frame < first:
        raise ValueError("seat_frame_source must precede the requested open frame")

    collision_case = resolve(manifest_path, need(m, "case_collision_obj"))
    visual_case = resolve(manifest_path, need(m, "case_visual_obj"))
    material = resolve(manifest_path, need(m, "material_png"))
    material_mtl = resolve(manifest_path, need(m, "material_mtl"))
    wood_mesh = resolve(manifest_path, need(m, "wood_collision_obj"))
    white_mesh = resolve(manifest_path, need(m, "white_collision_obj"))
    desk_mesh = resolve(manifest_path, need(m, "desk_collision_obj"))
    for p in (collision_case, visual_case, material, material_mtl, wood_mesh, white_mesh, desk_mesh):
        if not p.is_file():
            raise FileNotFoundError(p)
    input_hashes = {key: sha256(resolve(manifest_path, m[key])) for key in
                    ("case_collision_obj", "case_visual_obj", "material_png",
                     "material_mtl", "wood_collision_obj", "white_collision_obj", "desk_collision_obj")}
    collision = trimesh.load(collision_case, force="mesh", process=False)
    support_meshes = {
        "table": trimesh.load(wood_mesh, force="mesh", process=False),
        "chair": trimesh.load(white_mesh, force="mesh", process=False),
        "desk": trimesh.load(desk_mesh, force="mesh", process=False),
    }
    support_z = {"table": float(need(m, "wood_support_z_m")),
                 "chair": float(need(m, "white_support_z_m")),
                 "desk": float(need(m, "desk_support_z_m"))}
    supports = {}
    for name, mesh in support_meshes.items():
        bounds = mesh.bounds
        supports[name] = dict(center=[float((bounds[0, 0]+bounds[1, 0])/2),
                                      float((bounds[0, 1]+bounds[1, 1])/2), support_z[name]],
                              half_extents=[float((bounds[1, 0]-bounds[0, 0])/2),
                                            float((bounds[1, 1]-bounds[0, 1])/2)],
                              yaw=0.0)
    vertices = np.asarray(collision.vertices, float)
    initial_gap = (bottle_bottom(vertices, targets["T_world_object"][0])
                   - support_z["table"]) * 1000
    final_gap = (bottle_bottom(vertices, targets["T_world_object"][-1])
                 - support_z["chair"]) * 1000

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pkg = out / "package"
    assets = pkg / "scene_assets"
    assets.mkdir(parents=True)
    np.savez_compressed(pkg / "paired_targets.npz", **targets)
    shutil.copy2(visual_case, pkg / "case_metric.obj")
    shutil.copy2(collision_case, pkg / "case_collision.obj")
    shutil.copy2(material, pkg / "material_0.png")
    shutil.copy2(material_mtl, pkg / "material.mtl")
    shutil.copy2(wood_mesh, assets / "table.obj")
    shutil.copy2(white_mesh, assets / "chair.obj")
    shutil.copy2(desk_mesh, assets / "desk.obj")
    static_glb = assets / "final_scene_world.glb"
    static_visual_scene(scene_glb, stage_manifest["dynamic_instances"], static_glb)

    full_scene_files = {name: sha256(assets / name)
                        for name in ("table.obj", "chair.obj", "desk.obj", "final_scene_world.glb")}
    ras_scene_sha = scene_sha
    geometry = {
        "source_video": source_video.name,
        "source_video_path": str(source_video),
        "source_video_sha256": source_video_sha,
        "source_range": [first, last],
        "instruction": "Carry the bottle from the wooden chair to the white plastic chair.",
        "source_registration": m.get("source_registration",
            "contact-anchored diagnostic; source camera registration not verified"),
        "source_timing_evidence": {
            "file": str(windows_path), "verified_mesh_collision": False,
            "reviewed_source_windows": windows["events"]},
        "supports": supports,
        "contact_refinement": {
            "target_jaw_gap_max_mm": float(need(m, "target_jaw_gap_max_mm")),
            "grasp_window": windows["events"]["wooden_chair_regrasp"]["source_window_inclusive"],
            "stationary_on_table_through_frame": first},
        "initial_case_bottom_above_table_mm": float(initial_gap),
        "final_case_bottom_above_chair_mm": float(final_gap),
        "mobile_release": {
            "support_name": "chair", "seat_frame": seat_frame,
            "open_clearance_m": float(need(m, "open_clearance_m")),
            "scene_asset": str(assets)},
        "full_scene": {
            "source_sha256": source_manifest["source_sha256"],
            "ras_final_glb_sha256": ras_scene_sha,
            "support_nodes": {
                "table": ["wooden chair_0"],
                "chair": ["white plastic chair_0"], "desk": ["table_0"]},
            "dynamic_nodes": stage_manifest["dynamic_instances"],
            "world_from_gltf": np.block([[np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(), "scale": 1.0,
            "mirror_from_source": bool(m.get("mirror_from_source", False)),
            "files": full_scene_files},
        "input_manifest": str(manifest_path),
        "input_hashes": input_hashes,
        "drop_gates": gates,
        "note": "Visual static-scene GLB omits only the dynamic bottle node; all remaining v5 geometry/transforms are preserved. Collision supports and bottle collider are manifest-bound. This is a source-indexed, contact-anchored diagnostic unless registration is separately verified."
    }
    for key in ("torso_pitch_limit_deg", "torso_pitch_tracking_margin_deg", "ik_initial_arm_seed_rad",
                "base_reference_xy_tolerance_m", "base_reference_yaw_tolerance_deg"):
        if key in m:
            geometry[key] = m[key]
    (pkg / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    print(json.dumps({
        "package": str(pkg), "frames": n, "source_range": [first, last], "fps": fps,
        "release_request_source_frame": release_frame,
        "initial_wood_support_gap_mm": initial_gap, "final_white_support_gap_mm": final_gap,
        "scene_sha256": scene_sha, "source_video_sha256": source_video_sha,
        "drop_gates": {"wood": True, "white": True}
    }, indent=2))


if __name__ == "__main__":
    main()
