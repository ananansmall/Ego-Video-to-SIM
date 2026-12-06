"""Rebuild a Stage 0 kinematic preview from HOT3D toolkit landmarks in source world metres."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

AGENT3 = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(AGENT3 / "stage0"), str(AGENT3 / "stage2")]
from large_range_track import FINGER_ORIGIN_X, mano_gripper_pose
from stage0_trace import sha256, validate_trace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "landmarks", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ego2sim", type=Path, help="Ego-Video-to-SIM checkout for its analytical SVD gripper mapping")
    a = ap.parse_args()
    parent_svd = None
    parent_source_sha = None
    if a.ego2sim:
        upstream = a.ego2sim.resolve() / "combination/trajectory_optimization"
        parent_source_sha = sha256(upstream / "data_loader.py")
        sys.path.insert(0, str(upstream))
        from data_loader import compute_analytical_gripper_pose
        parent_svd = compute_analytical_gripper_pose
    package = a.frozen / "package"
    with np.load(a.frozen / "stage0_trace.npz", allow_pickle=False) as z:
        trace = dict(z)
    with np.load(package / "retarget_debug.npz", allow_pickle=False) as z:
        fixture = z["fixture"]
    with np.load(package / "paired_targets.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["src_frames"], trace["src_frames"])
        trace["T_world_pad_frozen_pair"] = z["T_world_pad"]
    trace["T_world_pad_frozen_stage0"] = trace["T_world_pad"].copy()
    with np.load(a.landmarks, allow_pickle=False) as z:
        frames = trace["src_frames"]
        np.testing.assert_array_equal(z["src_frames"], frames)
        for side, suffix in (("right", ""), ("left", "_left")):
            joints = z["J_" + side]
            visible = z["visible_" + side]
            if joints.shape != (len(frames), 20, 3) or visible.shape != frames.shape or visible.dtype != bool:
                raise ValueError(f"{side} expects HOT3D 20 named landmarks and a boolean visibility per frame")
            if not np.isfinite(joints).all():
                raise ValueError(f"{side} lacks complete official 3D poses")
            poses = np.tile(np.eye(4), (len(frames), 1, 1))
            grip = np.zeros((len(frames), 2))
            # HOT3D toolkit enumeration orders tips first. Standard 21-point MANO has a different order.
            for i, points in enumerate(joints):
                if parent_svd is None:
                    center, rot, stroke = mano_gripper_pose(points[5], points[0], points[1], side=side)
                else:
                    center, rot, q1, q2 = parent_svd(points[5], points[0], points[1], prefix=side)
                    stroke = (q1, q2)
                poses[i, :3, :3] = rot
                poses[i, :3, 3] = center + rot[:, 0] * FINGER_ORIGIN_X
                grip[i] = stroke
            trace["T_world_pad" + suffix] = np.einsum("ij,njk->nik", fixture, poses)
            trace["grip" + suffix] = grip
            trace["hand_observed" + suffix] = visible
            if side == "left":
                trace["left_pad_valid"] = visible
                trace["hand_filled_left"] = np.zeros(len(frames), bool)
                trace["hand_missing_left"] = ~visible
                trace["T_world_pad_left"][~visible] = np.nan
                trace["grip_left"][~visible] = np.nan
    trace = validate_trace(trace)
    a.out.mkdir(parents=True, exist_ok=False)
    out_trace = a.out / "dual_stage0_trace.npz"
    np.savez_compressed(out_trace, **trace)
    preview = a.out / "package"
    shutil.copytree(package, preview, ignore=shutil.ignore_patterns("agile_pair_manifest.json"))
    baseline = json.loads((package / "agile_pair_manifest.json").read_text())
    # The renderer reads seed, geometry and base route from the frozen package.
    # Only the derived trace supplies hand targets. Publish zero optimized windows.
    (preview / "agile_pair_manifest.json").write_text(json.dumps(dict(
        pair_sha256=baseline["pair_sha256"], source_video_sha256=baseline["source_video_sha256"],
        stage0_sha256=sha256(out_trace), windows=[], kinematic_preview_only=True,
        mapping="ego2sim_weighted_svd" if parent_svd else "r1_gram_schmidt",
        parent_source_sha256=parent_source_sha, source_landmarks_sha256=sha256(a.landmarks)), indent=2) + "\n")


if __name__ == "__main__":
    main()
