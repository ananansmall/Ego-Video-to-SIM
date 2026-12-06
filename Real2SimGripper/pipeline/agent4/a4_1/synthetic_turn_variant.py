"""Derive a rear placement offset from a physically successful synthetic parent."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline/agent3/stage0"))
from hand_landmark_retarget import fingertip_grasp_reference


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive(geometry, hand, parent, output, local_mm):
    verdict = json.loads((parent / "result.json").read_text())
    if (
        not verdict["physical_pass"]
        or verdict["hand_sha256"] != sha(hand)
        or verdict["geometry_sha256"] != sha(geometry)
    ):
        raise ValueError("Parent task or input identity failed")
    g = json.loads(geometry.read_text())
    support = g["supports"][verdict["final_support"]]
    offset = np.array(local_mm) / 1000
    if not np.isfinite(offset).all() or not np.any(offset):
        raise ValueError("Supply a finite nonzero support-local displacement")
    yaw = support.get("yaw", 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    with np.load(hand, allow_pickle=False) as data:
        targets = dict(data)
    with np.load(parent / "trace.npz") as tr:
        ix = tr["source_row"]
        q = tr["q_actual"][:, tr["joint_names"].tolist().index("planar_joint_yaw")]
        q = np.unwrap(q)
        if abs(q[-1] - q[0]) < np.deg2rad(175):
            raise ValueError("Parent execution did not complete a turn")
        progress = np.clip((q - q[0]) / (q[-1] - q[0]), 0, 1)
        source, first = np.unique(ix, return_index=True)
        progress = np.interp(
            np.arange(len(targets["T_world_object"])), source, progress[first]
        )
    progress = np.maximum.accumulate(progress)
    progress = (progress - progress[0]) / (progress[-1] - progress[0])
    weight = progress**2 * (3 - 2 * progress)
    positions = targets["T_world_object"][:, :2, 3]
    final_local = R.T @ (positions[-1] - np.array(support["center"][:2])) + offset
    if np.any(np.abs(final_local) >= np.array(support["half_extents"][:2])):
        raise ValueError("Variant object center is outside the designated support")
    pad = (
        fingertip_grasp_reference(targets)[0]
        if "thumb_tip" in targets
        else targets["T_world_pad"]
    )
    relative = np.linalg.solve(targets["T_world_object"], pad)
    displacement = weight[:, None] * (R @ offset)
    targets["T_world_object"][:, :2, 3] += displacement
    if "thumb_tip" in targets:
        for k in ("wrist", "middle_mcp", "thumb_mcp", "thumb_tip", "index_tip"):
            targets[k][:, :2] += displacement
        pad = fingertip_grasp_reference(targets)[0]
    else:
        targets["T_world_pad"][:, :2, 3] += displacement
        pad = targets["T_world_pad"]
    np.testing.assert_allclose(
        np.linalg.solve(targets["T_world_object"], pad), relative, atol=1e-6
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, **targets)
    record = {
        "parent_hand_sha256": sha(hand),
        "parent_trace_sha256": sha(parent / "trace.npz"),
        "geometry_sha256": sha(geometry),
        "hand_sha256": sha(output),
        "support_id": verdict["final_support"],
        "support_local_shift_mm": local_mm,
        "requires_new_physics": True,
    }
    output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("geometry", "hand", "parent", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--shift-mm", type=float, nargs=2, required=True)
    a = p.parse_args()
    derive(a.geometry, a.hand, a.parent, a.output, a.shift_mm)
