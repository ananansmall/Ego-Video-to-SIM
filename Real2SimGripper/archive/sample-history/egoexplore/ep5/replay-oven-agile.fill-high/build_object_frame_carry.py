
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description="Compose a constant R1 grip with an approved flask track.")
    parser.add_argument("object_track", type=Path)
    parser.add_argument("contact_anchor", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    contact = json.loads(args.contact_anchor.read_text())
    if contact.get("contact_gate_pass") is not True:
        raise ValueError("A verified R1 grasp is required to derive the bottle-relative pad transform")
    with np.load(args.object_track, allow_pickle=False) as data:
        frames = data["source_frames"]
        poses = data["T_world_object"]
        quality = data["pose_verified"]
    if not (frames.ndim == 1 and len(frames) > 1 and np.all(np.diff(frames) == 1)
            and poses.shape == (len(frames), 4, 4) and quality.shape == frames.shape and quality.dtype == bool):
        raise ValueError("Object poses must be indexed on a consecutive source-frame interval with verification flags")
    if not quality.all():
        raise ValueError(f"Unverified flask poses at frames {frames[~quality].tolist()}")
    rows = np.flatnonzero(frames == contact["source_frame"])
    if len(rows) != 1:
        raise ValueError("Contact anchor must belong to the flask track")
    anchor = np.asarray(contact["T_world_pad"], dtype=float)
    grip = np.asarray(contact["grip"], dtype=float)
    if anchor.shape != (4, 4) or grip.shape != (2,) or not np.isfinite(grip).all() or (grip < 0).any():
        raise ValueError("Grasp anchor must contain T_world_pad and two finite nonnegative jaw commands")
    rotations = np.concatenate([poses[:, :3, :3], anchor[None, :3, :3]])
    if not (np.isfinite(poses).all() and np.isfinite(anchor).all()
            and np.allclose(poses[:, 3], [0, 0, 0, 1])
            and np.allclose(anchor[3], [0, 0, 0, 1])
            and np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-6)):
        raise ValueError("Flask and pad poses must be finite rigid transforms")
    i = rows[0]
    object_pad = np.linalg.solve(poses[i], anchor)
    pad = poses @ object_pad
    if not np.allclose(pad[i], anchor, rtol=0, atol=1e-9):
        raise ValueError("The flask-local trajectory does not recover its grasp anchor")
    step = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1)
    turn = Rotation.from_matrix(pad[:-1, :3, :3].transpose(0, 2, 1) @ pad[1:, :3, :3]).magnitude()
    np.savez_compressed(args.output, source_frames=frames, T_world_pad=pad, T_object_pad=object_pad,
                        T_world_object=poses, grip=np.broadcast_to(grip, (len(frames), 2)),
                        pad_step_mm=step * 1000, pad_turn_deg=np.rad2deg(turn))
    print(f"Frames {frames[0]}–{frames[-1]}, max pad step {max(step)*1000:.2f} mm / {np.rad2deg(max(turn)):.2f} deg")


if __name__ == "__main__":
    main()
