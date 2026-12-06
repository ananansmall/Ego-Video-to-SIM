"""Build a source-native bilateral full-pose candidate over the frozen cylinder replay."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "outputs/regression/five-intake-20261202/hot3d/stage0-dual-20261203/official_landmarks.npz"
RIGHT_SOURCE = ROOT / "inputs/agent3/hot3d-002078/original/mano_landmarks.npz"
FROZEN = ROOT / "outputs/experiments/observed-hand-object-20261204/retimed-package"
OUT = ROOT / "outputs/experiments/observed-hand-object-20261204/bimanual-native-package"
CONTACT = (15, 30)
PINCH_CONDITION_MIN = 0.15

sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"), str(ROOT / "pipeline/agent3/stage2")]
from large_range_track import mano_gripper_pose
from robotwin_r1_duck_grasp import PAD_FWD
from stage0_trace import sha256, validate_trace


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def hand_frame(points, side):
    wrist = points[:, 5]
    mcp = points[:, [8, 11, 14, 17]]
    palm_center = mcp.mean(axis=1)
    palm_axis = palm_center - wrist
    palm_span = np.linalg.norm(palm_axis, axis=1)
    entry = unit(palm_axis)

    sign = 1. if side == "right" else -1.
    pinch = sign * (points[:, 1] - points[:, 0])
    pinch_projected = pinch - np.sum(pinch * entry, axis=1)[:, None] * entry
    pinch_length = np.linalg.norm(pinch, axis=1)
    pinch_condition = np.divide(np.linalg.norm(pinch_projected, axis=1), pinch_length,
                                out=np.zeros_like(pinch_length), where=pinch_length > 0)

    lateral = points[:, 8] - points[:, 17]
    lateral_projected = lateral - np.sum(lateral * entry, axis=1)[:, None] * entry
    lateral_length = np.linalg.norm(lateral, axis=1)
    lateral_condition = np.divide(np.linalg.norm(lateral_projected, axis=1), lateral_length,
                                  out=np.zeros_like(lateral_length), where=lateral_length > 0)

    closure = np.full_like(entry, np.nan)
    mode = np.full(len(points), "low_confidence", dtype="U24")
    valid = np.isfinite(points).all(axis=(1, 2)) & (palm_span > 1e-8)
    previous = None
    for i in range(len(points)):
        if not valid[i]:
            continue
        pinch_ok = pinch_length[i] > 1e-8 and pinch_condition[i] >= PINCH_CONDITION_MIN
        lateral_ok = lateral_length[i] > 1e-8 and lateral_condition[i] > 1e-8
        if pinch_ok:
            axis = pinch_projected[i] / np.linalg.norm(pinch_projected[i])
            mode[i] = "thumb_index_pinch_axis"
        elif lateral_ok:
            fallback = lateral_projected[i] / np.linalg.norm(lateral_projected[i])
            if previous is not None and np.dot(fallback, previous) < 0:
                fallback = -fallback
            # Fade onto the palm lateral axis as the pinch axis loses leverage.
            blend = np.clip(1. - pinch_condition[i] / PINCH_CONDITION_MIN, 0., 1.)
            pinch_axis = pinch_projected[i] / np.linalg.norm(pinch_projected[i]) if pinch_length[i] else fallback
            axis = (1. - blend) * pinch_axis + blend * fallback
            if np.linalg.norm(axis) <= 1e-8:
                valid[i] = False
                continue
            axis /= np.linalg.norm(axis)
            mode[i] = "palm_roll_fallback"
        else:
            valid[i] = False
            continue
        closure[i] = axis
        previous = axis

    normal = unit(np.cross(entry, closure))
    closure = unit(np.cross(normal, entry))
    frames = np.stack((entry, closure, normal), axis=-1)
    valid &= np.isfinite(frames).all(axis=(1, 2))
    return frames, valid, mode, palm_span, pinch_condition, lateral_condition


def pad_from_landmarks(points, rotations, side):
    pad = np.tile(np.eye(4), (len(points), 1, 1))
    grip = np.full((len(points), 2), np.nan)
    for i, joints in enumerate(points):
        if not np.isfinite(rotations[i]).all():
            pad[i] = np.nan
            continue
        tip_mid = (joints[0] + joints[1]) / 2
        old_pos, old_rot, q = mano_gripper_pose(joints[5], joints[0], joints[1], side=side)
        local_offset = old_rot.T @ (tip_mid - old_pos)
        pad[i, :3, :3] = rotations[i]
        pad[i, :3, 3] = tip_mid - rotations[i] @ local_offset + rotations[i] @ np.array([PAD_FWD, 0., 0.])
        grip[i] = q
    return pad, grip


def stats(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": int(len(v)), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "max": float(np.max(v))}


def axis_angles(source_rot, target_rot, valid):
    out = {}
    for axis, name in enumerate(("entry", "closure", "normal")):
        a = source_rot[valid, :, axis]
        b = target_rot[valid, :, axis]
        degrees = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1., 1.)))
        out[name + "_deg"] = stats(degrees)
    rel = Rotation.from_matrix(source_rot[valid].transpose(0, 2, 1) @ target_rot[valid])
    out["geodesic_deg"] = stats(rel.magnitude() * 180. / np.pi)
    return out


def slerp_between(start, end, t):
    return Slerp([0., 1.], Rotation.from_matrix(np.stack((start, end))))(np.asarray(t)).as_matrix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", type=Path, default=SOURCE)
    parser.add_argument("--right-landmarks", type=Path, default=RIGHT_SOURCE)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    source = args.landmarks.resolve()
    right_source = args.right_landmarks.resolve()
    frozen = args.frozen.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing package: {out}")
    with np.load(source, allow_pickle=False) as z:
        frames = np.asarray(z["src_frames"], dtype=np.int64)
        raw = {side: np.asarray(z["J_" + side], dtype=float) for side in ("right", "left")}
        visible = {side: np.asarray(z["visible_" + side], dtype=bool) for side in ("right", "left")}
    with np.load(right_source, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["src_frames"], frames)
        np.testing.assert_array_equal(z["J"], raw["right"])
    with np.load(frozen / "observed_hand.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["src_frames"], frames)
        world_from_source = np.asarray(z["T_world_from_source"], dtype=float)
        np.testing.assert_allclose(z["joints_world"], raw["right"] @ world_from_source[:3, :3].T + world_from_source[:3, 3],
                                   rtol=0, atol=1e-12)
    with np.load(frozen / "paired_targets.npz", allow_pickle=False) as z:
        original_pair = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(original_pair["src_frames"], frames)
    fps = float(original_pair["video_fps"])
    timestamp_s = (frames - frames[0]) / fps
    world = {side: points @ world_from_source[:3, :3].T + world_from_source[:3, 3]
             for side, points in raw.items()}

    right_frame, right_geom, right_mode, right_palm_span, right_pinch_cond, right_lateral_cond = hand_frame(world["right"], "right")
    left_frame, left_geom, left_mode, left_palm_span, left_pinch_cond, left_lateral_cond = hand_frame(world["left"], "left")
    if not right_geom.all():
        raise ValueError("right official hand has a degenerate palm/closure frame")
    lo, hi = CONTACT
    contact_rows = np.arange(lo, hi + 1)
    mount = Rotation.from_matrix(right_frame[contact_rows].transpose(0, 2, 1)
                                 @ original_pair["T_world_pad"][contact_rows, :3, :3]).mean().as_matrix()
    right_hand_pose, grip_right_observed = pad_from_landmarks(world["right"], right_frame @ mount, "right")
    left_hand_pose, grip_left = pad_from_landmarks(world["left"], left_frame @ mount, "left")
    left_valid = visible["left"] & left_geom
    right_valid = visible["right"] & right_geom
    left_hand_pose[~left_valid] = np.nan
    grip_left[~left_valid] = np.nan
    if not right_valid.all():
        raise ValueError("right source visibility/pose quality is incomplete")

    old_right = np.asarray(original_pair["T_world_pad"], dtype=float).copy()
    right_target = old_right.copy()
    mapped_right_rotation = right_frame @ mount
    right_target[:, :3, :3] = mapped_right_rotation
    right_target[lo:hi + 1] = old_right[lo:hi + 1]
    transition = 5
    before = np.arange(max(0, lo - transition), lo)
    if len(before):
        start = max(0, lo - transition - 1)
        t = (before - start) / (lo - start)
        right_target[before, :3, :3] = slerp_between(mapped_right_rotation[start], old_right[lo, :3, :3], t)
    after = np.arange(hi + 1, min(len(frames), hi + transition + 1))
    if len(after):
        end = min(len(frames) - 1, hi + transition + 1)
        t = (after - hi) / (end - hi)
        right_target[after, :3, :3] = slerp_between(old_right[hi, :3, :3], mapped_right_rotation[end], t)
    np.testing.assert_array_equal(right_target[:, :3, 3], old_right[:, :3, 3])
    np.testing.assert_array_equal(right_target[lo:hi + 1], old_right[lo:hi + 1])

    pair = dict(original_pair)
    pair["T_world_pad"] = right_target
    pair["T_world_pad_right_yaw_only"] = old_right
    pair["T_world_pad_right_from_hand"] = right_hand_pose
    pair["right_pad_valid"] = right_valid
    pair["grip_right_from_hand"] = grip_right_observed
    pair["T_world_pad_left"] = left_hand_pose
    pair["left_pad_valid"] = left_valid
    pair["grip_left"] = grip_left
    pair["hand_observed_left"] = visible["left"]
    pair["hand_filled_left"] = np.zeros(len(frames), dtype=bool)
    pair["hand_missing_left"] = ~visible["left"]
    pair["left_mapping_mode"] = left_mode
    pair["right_mapping_mode"] = right_mode
    pair["source_timestamps_s"] = timestamp_s

    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(frozen, out)
    np.savez_compressed(out / "paired_targets.npz", **pair)
    np.savez_compressed(
        out / "source_bimanual_reference.npz",
        src_frames=frames, source_timestamps_s=timestamp_s,
        J_right_world=world["right"], J_left_world=world["left"],
        visible_right=visible["right"], visible_left=visible["left"],
        T_world_from_source=world_from_source,
        T_world_object_reference=original_pair["T_world_object"],
        T_world_pad_right_from_hand=right_hand_pose,
        T_world_pad_left_from_hand=left_hand_pose,
        right_hand_frame=right_frame @ mount, left_hand_frame=left_frame @ mount,
        right_pad_valid=right_valid, left_pad_valid=left_valid,
        grip_right_from_hand=grip_right_observed, grip_left=grip_left,
        right_palm_span_m=right_palm_span, left_palm_span_m=left_palm_span,
        right_pinch_condition=right_pinch_cond, left_pinch_condition=left_pinch_cond,
        right_palm_lateral_condition=right_lateral_cond, left_palm_lateral_condition=left_lateral_cond,
        right_mapping_mode=right_mode, left_mapping_mode=left_mode,
    )
    trace = validate_trace({
        "src_frames": frames, "video_fps": np.asarray(fps), "playback_fps": np.asarray(fps),
        "base_se2": np.asarray(pair["base_reference_se2"], dtype=float),
        "T_world_pad": right_target, "grip": np.asarray(pair["grip"], dtype=float),
        "T_world_object": np.asarray(pair["T_world_object"], dtype=float),
        "object_visible": np.ones(len(frames), dtype=bool),
        "hand_observed": right_valid, "object_observed": np.zeros(len(frames), dtype=bool),
        "object_ids": np.asarray(pair["object_ids"]),
        "T_world_pad_frozen_pair": old_right,
        "T_world_pad_right_from_hand": right_hand_pose,
        "T_world_pad_left": left_hand_pose,
        "left_pad_valid": left_valid, "grip_left": grip_left,
        "hand_observed_left": visible["left"],
        "hand_filled_left": np.zeros(len(frames), dtype=bool),
        "hand_missing_left": ~visible["left"],
    })
    trace_path = out / "stage0_trace.npz"
    np.savez_compressed(trace_path, **trace)

    right_midpoint = world["right"][:, [0, 1]].mean(axis=1)
    left_midpoint = world["left"][:, [0, 1]].mean(axis=1)
    right_pad_center_error = np.linalg.norm(right_hand_pose[:, :3, 3] - right_midpoint, axis=1) * 1000.
    left_pad_center_error = np.linalg.norm(left_hand_pose[left_valid, :3, 3] - left_midpoint[left_valid], axis=1) * 1000.
    old_contact_angles = Rotation.from_matrix(old_right[lo:hi + 1, :3, :3].transpose(0, 2, 1)
                                             @ mapped_right_rotation[lo:hi + 1]).magnitude() * 180. / np.pi
    right_steps = Rotation.from_matrix(right_target[:-1, :3, :3].transpose(0, 2, 1)
                                       @ right_target[1:, :3, :3]).magnitude() * 180. / np.pi
    left_step_rows = left_valid[1:] & left_valid[:-1]
    left_steps = Rotation.from_matrix(left_hand_pose[:-1, :3, :3][left_step_rows].transpose(0, 2, 1)
                                      @ left_hand_pose[1:, :3, :3][left_step_rows]).magnitude() * 180. / np.pi
    old_obj = np.asarray(original_pair["T_world_object"])
    assert np.array_equal(pair["T_world_object"], old_obj)
    assert np.array_equal(pair["grip"], original_pair["grip"])
    assert np.array_equal(pair["T_world_pad"][:, :3, 3], old_right[:, :3, 3])

    audit = {
        "mapping": {
            "source": display_path(source),
            "right_match": str(right_source.relative_to(ROOT).as_posix()),
            "source_transform": "same T_world_from_source as retimed-package/observed_hand.npz, applied to both official hands",
            "right_position": "frozen retimed-package position/contact corridor retained exactly",
            "right_rotation": "multi-point hand frame on free segments; exact frozen contact pose F15-F30; five-frame SLERP transitions on each side",
            "left_tracking": "independent measured hand pose and pinch aperture; no object hold or object coupling",
            "hand_frame": "entry from wrist 5 to mean index/middle/ring/little MCPs 8/11/14/17; closure from thumb/index tips projected off entry; normal is their cross product",
            "left_roll_fallback": "when projected thumb-index closure ratio falls below 0.15, blend to the index-to-pinky MCP palm lateral axis; choose its sign to continue the prior valid closure axis",
            "absence_semantics": "official source has no explicit absent label and all stored landmarks are finite; visible=false is reported as not_visible/occluded, never as valid tracking; geometrically unusable visible rows are low_confidence",
            "source_time": "source frame IDs are unchanged; timestamps are source_frames / 30 Hz from paired_targets.video_fps",
        },
        "intervals": {"right_contact_preserved_inclusive": [lo, hi],
                      "right_rotation_transition_before": before.tolist(),
                      "right_rotation_transition_after": after.tolist(),
                      "left_not_visible_frames": frames[~visible["left"]].tolist(),
                      "left_low_confidence_frames": frames[visible["left"] & ~left_geom].tolist(),
                      "left_palm_roll_fallback_frames": frames[(left_mode == "palm_roll_fallback") & left_valid].tolist()},
        "input_sha256": {
            "official_landmarks": digest(source), "right_mano_landmarks": digest(right_source),
            "retimed_pair": digest(frozen / "paired_targets.npz"),
            "retimed_observed_hand": digest(frozen / "observed_hand.npz"),
            "retimed_geometry": digest(frozen / "geometry.json"),
            "cylinder_mesh": digest(frozen / "generated_cylinder.obj"),
        },
        "output_sha256": {
            "paired_targets": digest(out / "paired_targets.npz"),
            "source_bimanual_reference": digest(out / "source_bimanual_reference.npz"),
            "stage0_trace": digest(trace_path),
            "execution_seed": digest(out / "execution_seed.npz"),
            "geometry": digest(out / "geometry.json"),
            "cylinder_mesh": digest(out / "generated_cylinder.obj"),
        },
        "checks": {
            "right_official_equals_original_mano": True,
            "right_contact_pose_exact_match": True,
            "right_position_corridor_exact_match": True,
            "right_grip_schedule_exact_match": True,
            "cylinder_pose_track_exact_match": True,
            "left_invalid_rows_are_nan_and_masked": bool(np.all(~np.isfinite(left_hand_pose[~left_valid]))),
            "left_source_visibility_rows": int(np.count_nonzero(visible["left"])),
            "left_valid_rows": int(np.count_nonzero(left_valid)),
            "right_valid_rows": int(np.count_nonzero(right_valid)),
            "right_contact_source_vs_tool_orientation_deg": stats(old_contact_angles),
            "right_final_frame_step_deg": stats(right_steps),
            "left_final_frame_step_deg": stats(left_steps),
            "pad_center_to_official_thumb_index_midpoint_mm": {
                "right": stats(right_pad_center_error[right_valid]),
                "left": stats(left_pad_center_error),
            },
            "observed_jaw_opening_m": {
                "right": stats(grip_right_observed[right_valid, 0]),
                "left": stats(grip_left[left_valid, 0]),
            },
            "right_source_to_tool_axes": axis_angles(right_frame, right_hand_pose[:, :3, :3], right_valid),
            "left_source_to_tool_axes": axis_angles(left_frame, left_hand_pose[:, :3, :3], left_valid),
            "right_final_vs_old_yaw_only_deg": stats(Rotation.from_matrix(old_right[:, :3, :3].transpose(0, 2, 1)
                                                                             @ right_target[:, :3, :3]).magnitude() * 180. / np.pi),
            "left_pinch_condition": stats(left_pinch_cond[left_valid]),
            "left_palm_lateral_condition": stats(left_lateral_cond[left_valid]),
        },
    }
    audit_path = out / "mapping_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    manifest_path = out / "agile_pair_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    pair_hash = digest(out / "paired_targets.npz")
    trace_hash = digest(trace_path)
    manifest["pair_sha256"] = pair_hash
    manifest["stage0_sha256"] = trace_hash
    manifest["source_landmarks_sha256"] = digest(source)
    manifest["source_bimanual_reference_sha256"] = digest(out / "source_bimanual_reference.npz")
    manifest["mapping_audit_sha256"] = digest(audit_path)
    manifest["seed_sha256"] = digest(out / "execution_seed.npz")
    if "execution_handoff" in manifest:
        manifest["execution_handoff"]["pair_sha256"] = pair_hash
        manifest["execution_handoff"]["stage0_sha256"] = trace_hash
        manifest["execution_handoff"]["seed_sha256"] = manifest["seed_sha256"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"package": str(out), "pair_sha256": pair_hash, "stage0_sha256": trace_hash,
                      "left_valid_rows": int(np.count_nonzero(left_valid)),
                      "left_fallback_rows": int(np.count_nonzero((left_mode == "palm_roll_fallback") & left_valid)),
                      "right_position_preserved": True, "object_track_preserved": True}, indent=2))


if __name__ == "__main__":
    main()
