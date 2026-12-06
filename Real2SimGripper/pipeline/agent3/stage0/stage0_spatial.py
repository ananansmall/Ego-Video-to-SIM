"""Shared Stage 0 metric scale and source-camera contract."""
import hashlib
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory

import numpy as np


def load_source_cameras(path, frames, video_sha256, *, spatial=None, geometry=None):
    """Join same-video OpenCV cameras in the receiving Stage 0 or pair world."""
    spatial = {} if spatial is None else spatial
    world_digest = str(np.asarray(spatial.get("spatial_geometry_sha256", "")).item())
    with np.load(path, allow_pickle=False) as cameras:
        if "video_sha256" not in cameras or str(cameras["video_sha256"].item()) != video_sha256:
            raise ValueError("Source camera track belongs to a different video")
        world = "T_world_camera" in cameras
        poses = np.asarray(cameras["T_world_camera" if world else "T_ras_camera"], dtype=float)
        keys = cameras["source_frames"]
        valid = cameras.get("valid", np.ones(len(keys), bool)).astype(bool)
        camera_digest = str(cameras["spatial_geometry_sha256"].item()) if "spatial_geometry_sha256" in cameras else ""
    if camera_digest and (not world or camera_digest != world_digest):
        raise ValueError("Source cameras belong to a different scaled world")
    if (keys.ndim != 1 or keys.dtype.kind not in "iu" or np.any(np.diff(keys.astype(np.int64)) <= 0)
            or poses.shape != (len(keys), 4, 4) or valid.shape != keys.shape):
        raise ValueError("Source cameras need ordered frame IDs and a 4x4 pose per row")
    if world_digest and world and not camera_digest:
        # The external registration is in the original metric world. The
        # optional Stage 0 similarity scales camera centres, not optical axes.
        recorded = (geometry or {}).get("spatial_normalization", {}).get("scale")
        factor = spatial.get("spatial_scale_factor", recorded)
        if factor is None or not np.isfinite(float(factor)) or float(factor) <= 0:
            raise ValueError("Scaled world requires its original-to-world camera scale")
        if recorded is not None and not np.isclose(float(factor), float(recorded), rtol=1e-9, atol=0.):
            raise ValueError("Camera scale differs between the motion package and its geometry")
        poses[:, :3, 3] *= float(factor)
    rotations = poses[valid, :3, :3]
    if (not np.isfinite(poses[valid]).all() or not np.allclose(poses[valid, 3], [0, 0, 0, 1])
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-3)):
        raise ValueError("Valid camera poses must be right-handed rigid transforms")
    _, dst, src = np.intersect1d(frames, keys[valid], return_indices=True)
    if not len(dst):
        raise ValueError("Source cameras have no valid poses on the requested source-frame axis")
    joined = np.full((len(frames), 4, 4), np.nan)
    joined[dst] = poses[valid][src]
    mask = np.zeros(len(frames), bool)
    mask[dst] = True
    return joined, mask, world


def scale_mesh(path, factor):
    if path.suffix.lower() == ".obj":
        # Preserve UVs, face normals, face indices and the original material links.
        with path.open() as stream:
            lines = stream.readlines()
        for i, line in enumerate(lines):
            fields = line.split()
            if fields and fields[0] == "v":
                lines[i] = " ".join(["v", *[format(float(x) * factor, ".12g")
                                             for x in fields[1:4]], *fields[4:]]) + "\n"
        path.write_text("".join(lines))
    elif path.suffix.lower() == ".glb":
        import trimesh
        scene = trimesh.load(path, force="scene", process=False)
        scene.apply_transform(np.diag([factor, factor, factor, 1.]))
        temporary = path.with_suffix(".scaled.glb")
        scene.export(temporary)
        temporary.replace(path)
    else:
        raise ValueError(f"Unsupported scalable mesh: {path}")


def prepare_scaled_assets(trace, spec, output):
    """Scale a small R1 asset package around the floor and freeze the same motion."""
    if str(trace.get("base_yaw_convention", "")) != "world":
        raise ValueError("Uniform scene scale requires world SE(2) in Stage 0")
    if "spatial_geometry_sha256" in trace:
        raise ValueError("Stage 0 trace was already scaled")
    package = Path(spec["asset_package"])
    geometry = json.loads((package / "geometry.json").read_text())
    if "hand_to_gripper" in spec:
        calibration = spec["hand_to_gripper"]
        if "anchor_support" in spec or "target_support_height_m" in spec:
            raise ValueError("Choose one calibration of the shared scene scale")
        if calibration.get("registered_geometry_sha256") != hashlib.sha256((package/"geometry.json").read_bytes()).hexdigest():
            raise ValueError("Hand calibration must refer to this verified VGGT geometry")
        hand = np.asarray(calibration["hand_contact_span_map"], float)
        pad = np.asarray(calibration["gripper_pad_span_m"], float)
        if (hand.ndim != 1 or hand.shape != pad.shape or len(hand) < 2
                or not np.isfinite(np.r_[hand,pad]).all() or np.any(hand <= 0) or np.any(pad <= 0)):
            raise ValueError("Match at least two measured hand contact spans to functional pad spans")
        maximum = float(calibration["max_usable_pad_span_m"])
        if not np.isfinite(maximum) or maximum <= 0. or np.any(pad > maximum):
            raise ValueError("Calibration exceeds the usable gripper aperture")
        factor = float(np.median(pad/hand))
        residual = np.abs(hand*factor-pad)
        tolerance = float(calibration["max_span_residual_m"])
        if not np.isfinite(tolerance) or tolerance < 0. or np.any(residual > tolerance):
            raise ValueError("Hand and gripper anchors disagree on a single scale")
        report = dict(source_package=str(package), scale=factor, reason=spec["evidence"], floor_z_m=0.,
                      method="same_world_hand_to_gripper", correspondences=len(hand),
                      max_span_residual_m=float(residual.max()))
    else:
        anchor = spec["anchor_support"]
        source = float(geometry["supports"][anchor]["center"][2])
        goal = float(spec["target_support_height_m"])
        if not np.isfinite([source, goal]).all() or min(source, goal) <= 0:
            raise ValueError("Support anchor and target must have positive finite height above z=0")
        factor = goal / source
        report = {"source_package": str(package), "anchor_support": anchor, "from_m": source,
                  "to_m": goal, "scale": factor, "reason": spec["evidence"], "floor_z_m": 0.0}
    if not report["reason"]:
        raise ValueError("Provide the target height measurement or test design")
    for key in ("T_world_pad", "T_world_pad_left", "T_world_object", "head_reference_pose"):
        if key in trace and (key != "head_reference_pose" or bool(trace["head_reference_world"])):
            trace[key] = np.array(trace[key], dtype=float, copy=True)
            trace[key][..., :3, 3] *= factor
    trace["base_se2"] = np.array(trace["base_se2"], dtype=float, copy=True)
    trace["base_se2"][:, :2] *= factor
    assets = set()
    if geometry.get("scene_visual"):
        assets.add(geometry["scene_visual"])
    for support in geometry["supports"].values():
        for key in ("center", "half_extents"):
            support[key] = (np.asarray(support[key], dtype=float) * factor).tolist()
        assets.update(support[key] for key in ("visual_mesh", "collision_mesh") if key in support)
    for obj in geometry["objects"].values():
        assets.update(obj[key] for key in ("mesh", "collision_mesh") if key in obj)
        # Synthetic dynamics at unchanged density. Props without density evidence keep their authored mass.
        if spec.get("preserve_density", False):
            obj["mass_kg"] *= factor**3
    for key in ("support_height_m", "render_target_height_m"):
        if key in geometry:
            geometry[key] *= factor
    geometry["spatial_normalization"] = report
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "assets"
        copytree(package, staged, ignore=ignore_patterns("agile_pair_manifest.json", "execution_seed.npz"))
        for name in assets:
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Normalize a package with relative assets: {name}")
            scaled = staged / rel
            if not np.isclose(factor, 1., rtol=0., atol=1e-12):
                scale_mesh(scaled, factor)
            if "asset_sha256" in geometry:
                geometry["asset_sha256"][name] = hashlib.sha256(scaled.read_bytes()).hexdigest()
        grasp_frame = spec.get("grasp_source_frame")
        if grasp_frame is not None:
            import trimesh
            rows = np.flatnonzero(trace["src_frames"] == int(grasp_frame))
            if len(rows) != 1:
                raise ValueError("Grasp width check requires one observed source frame")
            row = rows[0]
            obj = geometry["objects"][str(trace["object_ids"][row])]
            mesh = trimesh.load(staged / obj.get("collision_mesh", obj["mesh"]), force="mesh", process=False)
            axis = trace["T_world_object"][row, :3, :3].T @ trace["T_world_pad"][row, :3, 1]
            width = float(np.ptp(mesh.vertices @ axis))
            report["grasp_width_check"] = {"source_frame": int(grasp_frame), "projected_width_m": width}
            if "max_opening_m" in spec:
                maximum = float(spec["max_opening_m"])
                report["grasp_width_check"].update(max_opening_m=maximum, within_opening=width <= maximum)
        if output.exists():
            raise FileExistsError(f"Use a fresh spatial output directory: {output}")
        data = (json.dumps(geometry, indent=2) + "\n").encode()
        (staged / "geometry.json").write_bytes(data)
        trace["spatial_geometry_sha256"] = np.array(hashlib.sha256(data).hexdigest())
        trace["spatial_scale_factor"] = np.array(factor)
        staged.rename(output)
    return report


def camera_stance_route(poses, observed, frames, route, pads, head_reference):
    """Place the robot on the observed camera side, retaining its initial horizontal reach.

    Use a fixed camera-to-base offset in the moving yaw frame. This is a kinematic
    candidate; the input pair and its certified physical route are untouched.
    """
    if not np.isfinite(head_reference[:, 0]).all() or not observed[0] or not observed[-1]:
        raise ValueError("Camera-side preview requires coverage of the full route with short gaps")
    xy = np.column_stack([np.interp(frames, frames[observed], poses[observed, axis, 3]) for axis in (0, 1)])
    bearing = pads[0, :2, 3] - xy[0]
    if np.linalg.norm(bearing) <= 1e-6:
        raise ValueError("Initial camera and pad have no horizontal bearing")
    reach = np.linalg.norm(pads[0, :2, 3] - route[0, :2])
    initial = pads[0, :2, 3] - reach * bearing / np.linalg.norm(bearing)
    offset = initial - xy[0]
    angle = head_reference[:, 0] - head_reference[0, 0]
    c, s = np.cos(angle), np.sin(angle)
    candidate = route.copy()
    candidate[:, :2] = xy + np.column_stack((c * offset[0] - s * offset[1],
                                             s * offset[0] + c * offset[1]))
    candidate[:, 2] = route[0, 2] + head_reference[:, 0] - np.arctan2(
        pads[0, 1, 3] - route[0, 1], pads[0, 0, 3] - route[0, 0])
    return candidate


def head_ik_reference(poses, observed, frames, fps, head_pose, shared_world):
    """Use the source optical direction and registered XY displacement; leave head Z to robot FK."""
    pose = np.asarray(poses, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    if pose.shape != (len(frames), 4, 4) or observed.shape != frames.shape:
        raise ValueError("Head observations must align to the frozen source axis")
    vector = pose[:, :3, 2]
    horizontal = np.linalg.norm(vector[:, :2], axis=1)
    rows = np.flatnonzero(observed & (horizontal > 1e-4))
    targets = np.full((len(frames), 5), np.nan)
    if not len(rows):
        return targets
    # R1 ZED optical forward is +Z in the URDF's zed_link frame.
    initial_forward = head_pose[:3, 2]
    yaw = np.unwrap(np.arctan2(vector[rows, 1], vector[rows, 0]))
    if not shared_world:
        yaw += np.arctan2(initial_forward[1], initial_forward[0]) - yaw[0]
    pitch = np.arctan2(vector[rows, 2], horizontal[rows])
    targets[rows, :2] = np.column_stack((yaw, pitch))
    if shared_world:
        targets[rows, 2:4] = head_pose[:2, 3] + pose[rows, :2, 3] - pose[rows[0], :2, 3]
    # Column 4 stays unobserved so IK can lower or raise the robot while tracking the hands.
    # Short gaps produce a continuous IK preference. The original observations
    # and their validity remain unchanged for measurement and rendering.
    for left, right in zip(rows[:-1], rows[1:]):
        if right > left + 1 and (frames[right] - frames[left]) / fps <= .75:
            u = (frames[left+1:right] - frames[left]) / (frames[right] - frames[left])
            targets[left+1:right] = targets[left] + u[:, None] * (targets[right] - targets[left])
    return targets
