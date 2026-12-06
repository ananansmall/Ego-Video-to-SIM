"""Check simulated R1 head and wrist extrinsics against independent URDF FK in an episode."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from r1_camera_yaw import find_default_urdf, joint_origin, joint_motion


def check(episode, urdf):
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf).findall("joint")}
    # SAPIEN +X forward, +Y left, +Z up; link optical frame +Z forward.
    optical = np.eye(4)
    optical[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    wrist_roll = np.eye(4)
    wrist_roll[:3, :3] = Rotation.from_euler("x", -10., degrees=True).as_matrix()
    results = {}
    with h5py.File(episode) as h:
        names = h["state/joint_names"].asstr()[:].tolist()
        q = h["state/q_actual"][:]
        base = h["state/base_world_se2"][:]
        frames = h["timeline/execution_frame"][:]
        n = len(frames)
        if not n or q.shape != (n, len(names)) or len(names) != len(set(names)) or base.shape != (n, 3):
            raise ValueError("Invalid episode robot state or frame count")
        for side, link, mount in (("head", "zed_link", optical),
                                  ("wrist", "right_realsense_link", wrist_roll @ optical)):
            chain = []
            while link != "base_link":
                joint = joints[link]
                kind = joint.get("type")
                if kind not in ("fixed", "revolute", "continuous"):
                    raise ValueError(f"Unsupported camera-chain joint {kind}")
                col = None if kind == "fixed" else names.index(joint.get("name"))
                chain.append((joint, np.array(joint_origin(joint)), col))
                link = joint.find("parent").get("link")
            fk = np.tile(np.eye(4), (n, 1, 1))
            fk[:, :3, :3] = Rotation.from_euler("z", base[:, 2]).as_matrix()
            fk[:, :2, 3] = base[:, :2]
            for joint, origin, col in reversed(chain):
                fk = fk @ origin
                if col is not None:
                    fk = fk @ np.array([joint_motion(joint, v) for v in q[:, col]])
            fk = fk @ mount
            observed = h[f"vision/T_world_{side}_sapien"][:]
            if observed.shape != fk.shape or not np.isfinite(observed).all():
                raise ValueError(f"Missing or invalid {side} camera rows")
            np.testing.assert_allclose(observed[:, 3, :], np.tile([0, 0, 0, 1], (n, 1)), atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(observed[:, :3, :3]), 1., atol=1e-5)
            np.testing.assert_allclose(observed[:, :3, :3] @ observed[:, :3, :3].transpose(0,2,1),
                                       np.tile(np.eye(3), (n, 1, 1)), atol=1e-5)
            delta = fk[:, :3, :3].transpose(0, 2, 1) @ observed[:, :3, :3]
            angle = np.degrees(Rotation.from_matrix(delta).magnitude())
            dist = np.linalg.norm(fk[:, :3, 3] - observed[:, :3, 3], axis=1) * 1000.
            results[side] = dict(rows=n, max_position_mm=float(dist.max()),
                                 peak_position_frame=int(frames[dist.argmax()]),
                                 max_rotation_deg=float(angle.max()),
                                 peak_rotation_frame=int(frames[angle.argmax()]),
                                 passed=bool(dist.max() <= .01 and angle.max() <= .001))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--urdf", type=Path, default=find_default_urdf())
    args = parser.parse_args()
    report = check(args.episode, args.urdf)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not all(r["passed"] for r in report.values())))
