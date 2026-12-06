"""Read back the tabletop-7 R1 HDF5 profile against its executed physics trace."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def check_episode(episode, physics_dir):
    verdict = json.loads((physics_dir / "verdict.json").read_text())
    trace_path = physics_dir / "exec_trace.npz"
    digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    with np.load(trace_path, allow_pickle=False) as t, h5py.File(episode, "r") as h:
        if digest != verdict["trace_sha256"] or digest != h.attrs["trace_sha256"]:
            raise ValueError("Trace identity mismatch")
        package = str(t["package_sha256"].item())
        if package != verdict["package_sha256"] or package != h.attrs["package_sha256"]:
            raise ValueError("Package identity mismatch")
        eligible = bool(verdict["training_data_pass"]) and "ik_only_diagnostic" not in verdict
        if bool(h.attrs["training_data_pass"]) != eligible:
            raise ValueError("Episode label disagrees with the exporting verdict")
        n = len(t["source_frames"])
        if not n or h.attrs["source_frame_count"] != n:
            raise ValueError("Invalid source frame count")
        fields = {
            "timeline/source_frame": t["source_frames"], "timeline/command_frame": t["command_frames"],
            "timeline/sim_time_s": np.cumsum(t["physics_substeps"]) * float(t["dt"]),
            "physics/substeps": t["physics_substeps"], "physics/bilateral_substeps": t["bilateral"],
            "physics/contact_impulses": t["contact_impulses"], "physics/chair_vertical_impulse": t["chair_vertical_impulse"],
            "state/right_arm_joint_states": t["q_actual"][:, t["arm_joint_indices"][:6]],
            "action/right_arm_joint_states": t["arm_joint_targets"][:, :6],
            "physics/right_fingers_q": t["q_actual"][:, t["finger_joint_indices"]],
            "action/right_ee_joint_states": t["finger_joint_targets"].mean(1, keepdims=True),
            "state/right_ee_joint_states": t["q_actual"][:, t["finger_joint_indices"]].mean(1, keepdims=True),
            "state/base_se2": t["base_se2"], "action/base_se2": t["base_se2_target"],
        }
        for key, expected in fields.items():
            if len(expected) != n or not np.isfinite(expected).all():
                raise ValueError(f"Invalid trace field for {key}")
            np.testing.assert_array_equal(h[key][...], expected, err_msg=key)
        for key, src in (("state/right_ee_poses", "actual_pad"), ("action/right_ee_poses", "target_pad"),
                         ("object/case_pose", "actual_object")):
            pose = h[key][...]
            if pose.shape != (n, 7) or not np.isfinite(pose).all():
                raise ValueError(f"Invalid poses in {key}")
            np.testing.assert_allclose(pose[:, :3], t[src][:, :3, 3], atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, atol=1e-6)
            rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
            np.testing.assert_allclose(rot, t[src][:, :3, :3], atol=1e-5)
        cameras = sorted(h["vision"])
        if cameras != ["front", "overhead", "robot_fpv", "side"]:
            raise ValueError(f"Unexpected tabletop-7 cameras: {cameras}")
        for name in cameras:
            cam = h["vision"][name]
            if cam["colors"].shape != (n,):
                raise ValueError(f"Frame count mismatch in {name}")
            for key, shapes in (("intrinsic_matrix", [(n, 3, 3)]), ("extrinsics_matrix", [(n, 3, 4), (n, 4, 4)])):
                mat = cam[key][...]
                if mat.shape not in shapes or not np.isfinite(mat).all():
                    raise ValueError(f"Invalid camera calibration: {name}/{key}")
            for i in (0, n - 1):
                img = cv2.imdecode(cam["colors"][i], cv2.IMREAD_COLOR)
                if img is None or img.shape != tuple(cam["shape"][...]):
                    raise ValueError(f"Undecodable or incorrectly sized {name} image at row {i}")
    return dict(profile="tabletop7", frames=n, cameras=cameras, readback_pass=True,
                exporter_training_label=eligible, trace_sha256=digest, package_sha256=package)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("physics_dir", type=Path, help="Directory containing exec_trace.npz and verdict.json")
    args = p.parse_args()
    print(json.dumps(check_episode(args.episode, args.physics_dir), indent=2))
