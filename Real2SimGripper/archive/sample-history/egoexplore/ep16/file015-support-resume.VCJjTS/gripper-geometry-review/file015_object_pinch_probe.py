"""Test a fixed object-frame R1 pinch against the real finger collision boxes."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def xyz(node):
    return np.fromstring(node.attrib["xyz"], sep=" ")


def finger_geometry(path, pad_forward):
    tree = ET.parse(path)
    rows = []
    for i in (1, 2):
        joint = tree.find(f".//joint[@name='right_gripper_finger_joint{i}']")
        name = joint.find("child").attrib["link"]
        collision, = tree.findall(f".//link[@name='{name}']/collision")
        origin = xyz(joint.find("origin"))
        axis = xyz(joint.find("axis"))
        size = np.fromstring(collision.find("geometry/box").attrib["size"], sep=" ")
        limit = joint.find("limit").attrib
        for item in (joint, collision):
            if np.any(np.fromstring(item.find("origin").get("rpy", "0 0 0"), sep=" ")):
                raise ValueError("Probe expects axis-aligned right finger boxes")
        if np.count_nonzero(axis) != 1 or abs(axis[1]) != 1:
            raise ValueError("Unexpected closing axis")
        box = origin + xyz(collision.find("origin")) - [pad_forward, 0., 0.]
        inner = box.copy()
        inner[1] -= axis[1] * size[1] / 2
        rows.append(dict(origin=origin, move=axis, half=size/2, box=box, inner=inner,
                         lower=float(limit["lower"]), upper=float(limit["upper"])))
    return rows


def contacts(coords, normals, center, fingers, grip=None):
    points = coords-center
    pairs = []
    patches = []
    for side, finger in enumerate(fingers):
        axis = finger["move"][1]
        half = finger["half"]
        in_patch = np.all(np.abs(points[:, [0, 2]] - finger["inner"][[0, 2]]) < half[[0, 2]] - .001, axis=1)
        ids = np.flatnonzero(in_patch)
        if not len(ids):
            return None
        extreme = axis * points[ids, 1]
        best = extreme.max()
        support = ids[extreme >= best - .0015]
        patches.append(support)
        normals_alignment = np.median(axis * normals[support, 1])
        tight = ids[np.argmax(extreme)]
        required = float(best - axis * finger["inner"][1])
        summary = dict(required_joint_m=required, outward_normal_cos=float(normals_alignment),
                       point_m=coords[tight].tolist(), patch_points=int(len(support)))
        if grip is not None:
            summary["signed_gap_mm"] = float((grip[side]-required)*1000)
        pairs.append(summary)
    a, b = patches
    displacement = coords[b][None, :, :] - coords[a][:, None, :]
    directions = displacement / np.maximum(np.linalg.norm(displacement, axis=2, keepdims=True), 1e-9)
    c1 = -np.einsum("ijk,ik->ij", directions, normals[a])
    c2 = np.einsum("ijk,jk->ij", directions, normals[b])
    i, j = np.unravel_index(np.argmax(np.minimum(c1, c2)), c1.shape)
    for row, k, cosine in ((pairs[0], a[i], c1[i, j]), (pairs[1], b[j], c2[i, j])):
        row["strongest_pair_point_m"] = coords[k].tolist()
        row["pair_line_normal_cos"] = float(cosine)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("urdf", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pad-forward", type=float, required=True)
    p.add_argument("--friction", type=float, required=True)
    p.add_argument("--reference", type=Path, help="Optional AGILE-derived pad targets keyed by source frame")
    a = p.parse_args()
    data = json.loads((a.result / "scene_input.json").read_text())
    aligned = a.result / "aligned"
    native = np.load(aligned / "object_poses.npz", allow_pickle=False)
    with np.load(aligned / "camera_data.npz", allow_pickle=False) as camera:
        frames = np.array([data["frames_map"][str(i)] for i in camera["prediction_frame_ids"]], dtype=int)
    with np.load(a.trace, allow_pickle=False) as trace:
        source = trace["src_frames"]
        rows = np.searchsorted(source, frames)
        if np.any(rows == len(source)) or not np.array_equal(source[rows], frames):
            raise ValueError("No matching Stage 0 reference for the exported source frames")
        object_world = trace["T_world_source_camera"][rows] @ native["object_poses_in_cam"]
        pad_world, grip = trace["T_world_pad"][rows], trace["grip"][rows]
    references = {"original_retarget": (pad_world, grip)}
    if a.reference:
        loaded = json.loads(a.reference.read_text())
        rows = {r["source_frame"]: r["targets"]["C_AGILE_MANO_retarget"] for r in loaded["frames"]}
        inputs = [rows[f] for f in frames]
        references["agile_hand_retarget"] = (np.asarray([r["world_pad"] for r in inputs]),
                                             np.asarray([r["grip_m"] for r in inputs]))
    asset = json.loads((aligned / "object_assets.json").read_text())
    mesh = trimesh.load(aligned / asset["variants"]["display"]["mesh"], force="mesh", process=False)
    mesh.apply_scale(float(native["object_scale"]))
    points = np.vstack([mesh.triangles_center, mesh.vertices])
    normals = np.vstack([mesh.face_normals, mesh.vertex_normals])
    fingers = finger_geometry(a.urdf, a.pad_forward)
    closed_gap = float(fingers[1]["inner"][1] - fingers[0]["inner"][1])
    cone = 1. / np.sqrt(1. + a.friction**2)
    report = dict(source_frames=frames.tolist(), closed_collision_gap_mm=closed_gap*1000,
                  nominal_joint_origin_separation_mm=float((fingers[1]["origin"][1]-fingers[0]["origin"][1])*1000),
                  baselines={}, friction_coefficient=a.friction, minimum_normal_cos_for_friction_cone=float(cone),
                  scope="sampled mesh/finger-box geometry; no environment collision, IK, load or force-closure claim")
    for label, (world, jaw) in references.items():
        local = np.linalg.solve(object_world, world)
        estimates = []
        for t, g in zip(local, jaw):
            R = t[:3, :3]
            point_pad = (points - t[:3, 3]) @ R
            c = contacts(point_pad, normals @ R, np.zeros(3), fingers, g)
            face_checks = []
            for f, q in zip(fingers, g):
                relative = np.abs(point_pad - f["inner"] - f["move"]*q)
                xz = relative[:, [0, 2]]
                half = f["half"][[0, 2]]
                lateral = np.maximum(xz - half, 0)
                distance = np.sqrt((lateral**2).sum(1) + relative[:, 1]**2)
                face_checks.append(dict(nearest_surface_to_face_mm=float(distance.min()*1000),
                                        footprint_sample_count=int(np.all(xz <= half, axis=1).sum())))
            estimates.append(dict(grip_joint_mm=(g*1000).tolist(),
                                  collision_box_gap_mm=float(1000*(closed_gap+g.sum())),
                                  geometry_contacts=c, face_checks=face_checks))
        report["baselines"][label] = estimates
    seed = np.linalg.solve(object_world, pad_world)
    center = np.median(seed[:, :3, 3], axis=0)
    orientation = Rotation.from_matrix(seed[:, :3, :3]).mean().as_matrix()
    best = None
    n = 0
    # ponytail: local sampled search around the demonstrated pad direction; it does not cover arbitrary orientations.
    for delta in (0., -.22, .22, -.44, .44):
        R = orientation @ Rotation.from_rotvec([delta, 0, 0]).as_matrix()
        coords, norm = points @ R, normals @ R
        origin = center @ R
        for dx in np.linspace(-.05, .05, 11):
            for dz in np.linspace(-.06, .06, 13):
                probe = origin + [dx, 0, dz]
                preliminary = contacts(coords, norm, probe, fingers)
                if preliminary is None:
                    continue
                lo, hi = [c["required_joint_m"] for c in preliminary]
                probe[1] += (hi-lo)/2
                results = contacts(coords, norm, probe, fingers)
                grip = [c["required_joint_m"] for c in results]
                if any(q < f["lower"] or q > f["upper"] for q, f in zip(grip, fingers)):
                    continue
                if min(c["pair_line_normal_cos"] for c in results) < cone:
                    continue
                P = R @ probe
                score = float(np.linalg.norm(P-center) + .025 * abs(delta))
                n += 1
                if best is None or score < best[0]:
                    best = score, P, R, grip, results
    report["candidate_count"] = n
    if best:
        _, P, R, grip, results = best
        fixed = np.eye(4)
        fixed[:3, 3], fixed[:3, :3] = P, R
        world = object_world @ fixed
        if not np.allclose(np.linalg.solve(object_world, world), fixed, atol=1e-9, rtol=0):
            raise ValueError("Object-relative grasp changes between source anchors")
        report["fixed_grasp"] = dict(T_object_pad=fixed.tolist(), grip_m=grip, contacts=results,
                                     collision_box_gap_mm=float(1000*(closed_gap+sum(grip))),
                                     max_source_translation_delta_mm=float(np.max(np.linalg.norm(seed[:, :3, 3]-P, axis=1))*1000),
                                     world_targets={str(f): x.tolist() for f, x in zip(frames, world)})
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out.with_suffix(".npz"), source_frames=frames, world_object=object_world,
                            object_pad=fixed, world_pad=world, grip=np.broadcast_to(grip, (len(frames),2)))
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
