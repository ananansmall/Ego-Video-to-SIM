"""Encode the authored hand waypoints as noiseless world-frame right-hand landmarks."""

import argparse
from pathlib import Path

import numpy as np


def encode(authored, out):
    with np.load(authored, allow_pickle=False) as values:
        pose = values["T_world_pad"]
        opening = values["grip_aperture_m"].reshape(-1, 1)
        task = {
            k: values[k]
            for k in ("phase", "base_reference_se2", "T_world_object", "video_fps")
        }
    x, y, center = pose[:, :3, 0], pose[:, :3, 1], pose[:, :3, 3]
    wrist = center - 0.10 * x
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **task,
        wrist=wrist,
        middle_mcp=wrist + 0.065 * x,
        thumb_mcp=wrist + 0.035 * x + 0.025 * y,
        thumb_tip=center + 0.5 * opening * y,
        index_tip=center - 0.5 * opening * y,
        hand_side="right",
        frame="world_xyz_m",
        source="authored_synthetic_hand",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("authored", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    encode(a.authored, a.out)
