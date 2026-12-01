#!/usr/bin/env python3
import hashlib, json, shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN = ROOT / "examples/456483158-mobile-grasp/runs/f75-source-ab-20261117"
BASE = RUN / "baseline/frozen/refined"
OUT = RUN / "candidates"
FIRST, LAST = 64, 90
HOLD_END = 82

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u*u*(3.0-2.0*u)

def envelope(frames, full_frame):
    up = smooth((frames - FIRST) / (full_frame - FIRST))
    down = 1.0 - smooth((frames - HOLD_END) / (LAST - HOLD_END))
    return up * down

def blend_pose(raw, desired, alpha):
    out = np.empty_like(raw)
    for i, a in enumerate(alpha):
        if a <= 0.0:
            out[i] = raw[i]
            continue
        out[i, :3, 3] = raw[i, :3, 3] + a * (desired[i, :3, 3] - raw[i, :3, 3])
        if a >= 1.0:
            out[i, :3, :3] = desired[i, :3, :3]
        else:
            key = Rotation.from_matrix(np.stack((raw[i, :3, :3], desired[i, :3, :3])))
            out[i, :3, :3] = Slerp([0.0, 1.0], key)([a]).as_matrix()[0]
        out[i, 3] = [0.0, 0.0, 0.0, 1.0]
    return out

with np.load(BASE / "paired_targets.npz", allow_pickle=True) as z:
    data = {k: z[k].copy() for k in z.files}
orig = data
frames = data["src_frames"]
if not np.array_equal(frames, np.arange(300)):
    raise SystemExit("Expected source frames 0..299")
raw_pad = data["T_world_pad_retarget"].copy()
raw_grip = data["grip_retarget"].copy()
object_ref = data["T_world_object"].copy()
old_pad = data["T_world_pad"].copy()
old_grip = data["grip"].copy()
old_pad_object = data["T_pad_object"].copy()
old_closed = old_grip[74].copy()
if not np.allclose(old_pad[70] @ old_pad_object[70], object_ref[70], atol=1e-10):
    raise SystemExit("Frozen pair transform identity does not hold at F70")

desired_b = object_ref @ np.linalg.inv(old_pad_object[70])
old_meta = json.loads((BASE / "geometry.json").read_text())
asset_files = ["case_metric.obj", "material.mtl", "material_0.png"]
if (BASE / "case_collision.obj").is_file():
    asset_files.append("case_collision.obj")
asset_hashes = {name: sha(BASE / name) for name in asset_files}
report = {
    "input_pair_sha256": sha(BASE / "paired_targets.npz"),
    "window": [FIRST, LAST],
    "common_return_frame": LAST,
    "hold_through_frame": HOLD_END,
    "contact_visual_bracket": {"plausible_touch": [68, 69], "first_unambiguous_pinch": 70},
    "lift_visual_bracket": {"onset_uncertain_through": 78, "first_confirmed_carried": 82},
    "frozen_physical_object_trajectory_sha256": hashlib.sha256(object_ref.tobytes()).hexdigest(),
    "physical_asset_sha256": asset_hashes,
    "candidates": {}
}

for label, full_frame in (("A_old_local", 66), ("B_source_local", 70)):
    alpha = envelope(frames.astype(float), full_frame)
    desired = old_pad if label == "A_old_local" else desired_b
    local_pad = blend_pose(raw_pad, desired, alpha)
    if label == "A_old_local":
        grip_goal = old_grip
    else:
        grip_goal = np.repeat(old_closed[None, :], len(frames), axis=0)
    local_grip = raw_grip + alpha[:, None] * (grip_goal - raw_grip)

    candidate = {k: v.copy() for k, v in orig.items()}
    candidate["T_world_pad"] = local_pad
    candidate["T_pad_object"] = np.linalg.inv(local_pad) @ object_ref
    candidate["grip"] = local_grip
    candidate["contact_blend"] = alpha
    out = OUT / label / "refined"
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing candidate: {out}")
    shutil.copytree(BASE, out)
    np.savez_compressed(out / "paired_targets.npz", **candidate)
    meta = json.loads((BASE / "geometry.json").read_text())
    local = meta["contact_refinement"]
    meta["historical_contact_refinement"] = dict(local)
    local["grasp_window"] = [FIRST, full_frame]
    local["wrist_aligned_source_frame"] = full_frame
    local["jaw_closed_source_frame"] = 74 if label == "A_old_local" else 70
    local["stationary_on_table_through_frame"] = 78
    local["local_lift_blend_end_frame"] = HOLD_END
    meta["strict_window_ab"] = {
        "candidate": label,
        "allowed_frames_inclusive": [FIRST, LAST],
        "raw_exterior": "T_world_pad and grip exactly match T_world_pad_retarget and grip_retarget outside F64-F90",
        "alpha_rise_complete_frame": full_frame,
        "contact_hold_through_frame": HOLD_END,
        "fade_to_raw_frame": LAST,
        "box_trajectory": "frozen original package T_world_object; free dynamic actor",
        "source_reference": "independent paired_refined is used in corrected Stage0 only; F286-F299 unavailable; F75 raw anchor conflicts with source video support evidence"
    }
    (out / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")

    outside = (frames < FIRST) | (frames > LAST)
    exact_pad = bool(np.array_equal(local_pad[outside], raw_pad[outside]))
    exact_grip = bool(np.array_equal(local_grip[outside], raw_grip[outside]))
    exact_endpoints = bool(np.array_equal(local_pad[[FIRST, LAST]], raw_pad[[FIRST, LAST]])
                           and np.array_equal(local_grip[[FIRST, LAST]], raw_grip[[FIRST, LAST]]))
    identity = bool(np.allclose(local_pad @ candidate["T_pad_object"], object_ref, atol=1e-9))
    if not (exact_pad and exact_grip and exact_endpoints and identity):
        raise SystemExit(f"{label}: exterior or transform assertion failed")
    delta = np.linalg.norm(local_pad[:, :3, 3] - raw_pad[:, :3, 3], axis=1) * 1000
    rot = Rotation.from_matrix(raw_pad[:, :3, :3].transpose(0, 2, 1) @ local_pad[:, :3, :3])
    rot_deg = np.degrees(rot.magnitude())
    assertions = {
        "candidate": label,
        "package_sha256": sha(out / "paired_targets.npz"),
        "T_world_pad_exact_raw_outside_F64_F90": exact_pad,
        "grip_exact_raw_outside_F64_F90": exact_grip,
        "both_endpoints_exact_raw": exact_endpoints,
        "contact_blend_zero_outside_and_at_endpoints": bool(np.all(alpha[outside] == 0) and alpha[FIRST] == 0 and alpha[LAST] == 0),
        "T_world_pad_times_T_pad_object_equals_frozen_T_world_object": identity,
        "object_array_identical_to_frozen_original": bool(np.array_equal(candidate["T_world_object"], object_ref)),
        "physical_assets_identical_to_frozen_original": all(sha(out / n) == h for n, h in asset_hashes.items()),
        "max_pad_translation_delta_mm_inside_window": float(delta[FIRST:LAST+1].max()),
        "max_pad_rotation_delta_deg_inside_window": float(rot_deg[FIRST:LAST+1].max()),
        "grip_mm_F70_F74_F82_F90": (local_grip[[70,74,82,90]] * 1000).tolist(),
        "pad_translation_mm_from_raw_F70_F82_F90": delta[[70,82,90]].tolist()
    }
    (out.parent / "array_assertions.json").write_text(json.dumps(assertions, indent=2) + "\n")
    report["candidates"][label] = assertions

(RUN / "candidate_packages.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
