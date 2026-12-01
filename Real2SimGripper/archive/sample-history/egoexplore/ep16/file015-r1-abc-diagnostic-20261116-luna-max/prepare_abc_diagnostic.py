#!/usr/bin/env python3
"""Build isolated A/B/C/D exact-frame R1 kinematic targets for file-015."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
EP = REPO / "examples/egoexplore/ep16"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "examples/egoexplore/ep5/replay-oven-agile.fill-high"))
from cb_svd_retarget import svd_gripper_pose

FRAMES = (4326, 4338)
STAGE = np.load(EP / "stage0-replay/stage0_trace.npz", allow_pickle=False)
SCENE = json.loads((EP / "file015-support-resume.VCJjTS/native-agile-preserve-seed/optimization/scene_input.json").read_text())
ALIGNED = EP / "file015-support-resume.VCJjTS/native-agile-preserve-seed/optimization/aligned"
AGILE_HAND = np.load(ALIGNED / "optimized_mano_joints.npz", allow_pickle=False)["mano_joints"][:, 0].astype(float)
AGILE_OBJECT = np.load(ALIGNED / "object_poses.npz", allow_pickle=False)
GEOMETRY = np.load(EP / "file015-support-resume.VCJjTS/gripper-geometry-review/geometry_with_friction_cones.npz", allow_pickle=False)
RGB_DIR = EP / "file015-agile-regrasp-diagnostic-20261116-a/seq_native/rgb"

def angle_deg(a, b):
    return float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))

def pose_delta(a, b):
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000.0), angle_deg(a, b)

indices = np.asarray([int(np.flatnonzero(STAGE["src_frames"] == f)[0]) for f in FRAMES])
local = {int(k): int(v) for k, v in SCENE["frames_map"].items()}
if [local[i] for i in range(len(FRAMES))] != list(FRAMES):
    raise ValueError("preserve-seed AGILE frame map is not F4326/F4338")
if not np.array_equal(GEOMETRY["source_frames"], np.asarray(FRAMES)):
    raise ValueError("geometry D targets do not align with exact source frames")
if AGILE_HAND.shape != (2, 21, 3) or AGILE_OBJECT["object_poses_in_cam"].shape != (2, 4, 4):
    raise ValueError("AGILE exports do not have two aligned source frames")

camera_world = STAGE["T_world_source_camera"][indices]
original_pad = STAGE["T_world_pad"][indices].copy()
original_grip = STAGE["grip"][indices].copy()
object_a = STAGE["T_world_object"][indices].copy()
object_b = np.einsum("nij,njk->nik", camera_world, AGILE_OBJECT["object_poses_in_cam"])
# D is the root's measured object-frame pad target; keep the exact B object in all B/C/D traces.
object_d_reference_delta = [
    float(np.linalg.norm(GEOMETRY["world_object"][i, :3, 3] - object_b[i, :3, 3]) * 1000.0)
    for i in range(2)
]
c_pad = np.zeros((2, 4, 4), dtype=np.float64)
c_grip = np.zeros((2, 2), dtype=np.float64)
c_world_joints = np.zeros((2, 21, 3), dtype=np.float64)
for i in range(2):
    Rwc, twc = camera_world[i, :3, :3], camera_world[i, :3, 3]
    c_world_joints[i] = AGILE_HAND[i] @ Rwc.T + twc
    p, R, width = svd_gripper_pose(c_world_joints[i, 0], c_world_joints[i, 4], c_world_joints[i, 8], prefix="right")
    c_pad[i] = np.eye(4)
    c_pad[i, :3, :3], c_pad[i, :3, 3] = R, p
    c_grip[i] = width, width

d_pad = GEOMETRY["world_pad"].astype(np.float64)
d_grip = GEOMETRY["grip"].astype(np.float64)
variants = {
    "A_original_retarget": (original_pad, original_grip, object_a),
    "B_preserve_seed_AGILE_object": (original_pad, original_grip, object_b),
    "C_AGILE_MANO_retarget": (c_pad, c_grip, object_b),
    "D_geometry_contact_target": (d_pad, d_grip, object_b),
}
trace_shared = {
    "src_frames": np.asarray(FRAMES, dtype=np.int64),
    "video_fps": float(STAGE["video_fps"]),
    "playback_fps": float(STAGE["playback_fps"]),
    "base_se2": STAGE["base_se2"][indices],
    "object_visible": STAGE["object_visible"][indices],
    "object_observed": STAGE["object_observed"][indices],
    "hand_observed": STAGE["hand_observed"][indices],
    "object_depth_anchors": np.asarray(FRAMES, dtype=np.int64),
    "T_world_source_camera": camera_world,
}
K = np.asarray(SCENE["camera_K"], dtype=float)
report = {
    "scope": "two-frame kinematic source-aligned diagnostics only; no contact acceptance, support claim, or physics replay",
    "frames": [],
    "transform_convention": {
        "camera_world_source": "frozen stage0_trace.T_world_source_camera; AGILE camera_data.cam_c2w is identity and not a task-world transform",
        "mano_joints": "AGILE optimized_mano_joints already includes MANO transform/scale in native export; applied camera-to-world once, then original cb_svd_retarget.svd_gripper_pose(j0,j4,j8,right)",
        "B_object": "stage0 source camera pose multiplied by native preserve-seed AGILE object_poses_in_cam; object scale was frozen at 1.0",
        "D_object": "same B object used for IK visualization; geometry asset world_object delta from B recorded separately"
    },
    "geometry_D_object_translation_delta_from_B_mm": object_d_reference_delta,
    "variants": list(variants)
}
for i, frame in enumerate(FRAMES):
    row = {"source_frame": frame, "targets": {}, "deltas_from_A": {}}
    for name, (pads, grips, objects) in variants.items():
        T = pads[i]
        cam = camera_world[i]
        pcam = cam[:3, :3].T @ (T[:3, 3] - cam[:3, 3])
        uv = K @ pcam
        uv = (uv[:2] / uv[2]).tolist() if pcam[2] > 0 else [None, None]
        row["targets"][name] = {
            "world_pad": T.tolist(),
            "grip_m": grips[i].tolist(),
            "world_object": objects[i].tolist(),
            "pad_camera_xyz_m": pcam.tolist(),
            "pad_source_uv": uv
        }
        row["deltas_from_A"][name] = {
            "pad_position_mm": 0.0 if name == "A_original_retarget" else pose_delta(original_pad[i], T)[0],
            "pad_rotation_deg": 0.0 if name == "A_original_retarget" else pose_delta(original_pad[i], T)[1],
            "grip_delta_mm": ((grips[i] - original_grip[i]) * 1000.0).tolist(),
            "object_position_mm": pose_delta(object_a[i], objects[i])[0],
            "object_rotation_deg": pose_delta(object_a[i], objects[i])[1]
        }
    row["C_mano_retarget_points_world_m"] = c_world_joints[i, [0, 4, 8]].tolist()
    report["frames"].append(row)

for name, (pads, grips, objects) in variants.items():
    trace = dict(trace_shared)
    trace["T_world_pad"] = pads
    trace["grip"] = grips
    trace["T_world_object"] = objects
    np.savez_compressed(OUT / f"{name}.npz", **trace)

(OUT / "abc_targets.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
# Exact-source RGB overlay of all pad target centers and local +X directions.
colors = {
    "A_original_retarget": (70, 220, 70),
    "B_preserve_seed_AGILE_object": (70, 220, 70),
    "C_AGILE_MANO_retarget": (30, 100, 250),
    "D_geometry_contact_target": (255, 220, 30),
}
panels = []
for i, frame in enumerate(FRAMES):
    image = cv2.imread(str(RGB_DIR / f"{i:06d}.jpg"))
    if image is None:
        raise FileNotFoundError(RGB_DIR / f"{i:06d}.jpg")
    cam = camera_world[i]
    for name, (pads, _, _) in variants.items():
        T = pads[i]
        points_world = np.vstack([T[:3, 3], T[:3, 3] + .06 * T[:3, 0]])
        points_cam = (points_world - cam[:3, 3]) @ cam[:3, :3]
        pix = points_cam @ K.T
        pix = np.rint(pix[:, :2] / pix[:, 2, None]).astype(int)
        color = colors[name]
        cv2.circle(image, tuple(pix[0]), 9, color, -1, cv2.LINE_AA)
        cv2.arrowedLine(image, tuple(pix[0]), tuple(pix[1]), color, 3, cv2.LINE_AA, tipLength=.23)
        label = "A/B" if name.startswith(("A_", "B_")) else ("C" if name.startswith("C_") else "D")
        cv2.putText(image, label, (pix[0, 0] + 10, pix[0, 1] - 10), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
    cv2.putText(image, f"F{frame} projected pad targets (A/B overlap)", (18, 36),
                cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv2.LINE_AA)
    panels.append(cv2.resize(image, (960, 485), interpolation=cv2.INTER_AREA))
cv2.imwrite(str(OUT / "projected_pad_targets.jpg"), np.hstack(panels))
print(json.dumps({
    "out": str(OUT),
    "frames": list(FRAMES),
    "target_json": str(OUT / "abc_targets.json"),
    "projection": str(OUT / "projected_pad_targets.jpg"),
    "C_position_delta_mm": [round(x["deltas_from_A"]["C_AGILE_MANO_retarget"]["pad_position_mm"], 3) for x in report["frames"]],
    "C_rotation_delta_deg": [round(x["deltas_from_A"]["C_AGILE_MANO_retarget"]["pad_rotation_deg"], 3) for x in report["frames"]],
    "D_position_delta_mm": [round(x["deltas_from_A"]["D_geometry_contact_target"]["pad_position_mm"], 3) for x in report["frames"]],
    "D_rotation_delta_deg": [round(x["deltas_from_A"]["D_geometry_contact_target"]["pad_rotation_deg"], 3) for x in report["frames"]],
    "D_geometry_object_mismatch_mm": [round(v, 3) for v in object_d_reference_delta]
}, indent=2))
