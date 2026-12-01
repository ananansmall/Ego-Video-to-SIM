"""Check a registered Stage 2 render against measured physics, on observed source frames."""
import argparse
import json
from pathlib import Path

import numpy as np


def angles(axis):
    return np.degrees(np.arctan2(axis[:, 1:], np.column_stack(
        (axis[:, 0], np.linalg.norm(axis[:, :2], axis=1)))))


def in_frame(optical, intrinsic, size):
    projected = optical @ intrinsic.T
    depth = projected[:, 2]
    return ((depth > 0) & (projected[:, :2] >= 0).all(axis=1)
            & (projected[:, :2] < size * depth[:, None]).all(axis=1))


def check(physics):
    with np.load(physics/"camera_poses.npz", allow_pickle=False) as c, np.load(
            physics/"multicontact_trace.npz", allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace["source_frames"], c["source_frames"])
        valid = c["source_valid"]
        source = c["T_world_source_opencv"][valid]
        if not len(source) or not np.isfinite(source).all():
            raise ValueError("Requires observed camera rows registered in the simulation world")
        head = c["T_world_head_sapien"]
        link = trace["head_measured_pose"]
        if not np.isfinite(link[:len(head)]).all():
            raise ValueError("Missing physical ZED readback")
        np.testing.assert_allclose(head[:, :3, 0], link[:, :3, 2], atol=1e-4, rtol=0)
        np.testing.assert_allclose(head[:, :3, 3], link[:, :3, 3], atol=1e-4, rtol=0)
        head = head[valid]
        delta = angles(head[:, :3, 0]) - angles(source[:, :3, 2])
        errors = np.abs((delta + 180) % 360 - 180)
        obj = trace["actual_object"][valid, :3, 3]
        source_local = np.einsum("nji,nj->ni", source[:, :3, :3], obj-source[:, :3, 3])
        h = np.einsum("nji,nj->ni", head[:, :3, :3], obj-head[:, :3, 3])
        head_local = np.column_stack((-h[:, 1], -h[:, 2], h[:, 0]))
        return dict(observed=int(valid.sum()), yaw_pitch_p95_deg=np.quantile(errors, .95, axis=0).tolist(),
                    object_center_in_head_image=int(in_frame(head_local, c["K_head"], c["head_size_wh"]).sum()),
                    object_center_in_registered_image=int(in_frame(source_local, c["K_source"], c["source_size_wh"]).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physics", type=Path)
    print(json.dumps(check(parser.parse_args().physics), indent=2))
