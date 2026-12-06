"""Write measured control-row poses for the existing mounted-camera renderer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    physics = args.run / "physics"
    policy = json.loads((args.run / "policy.json").read_text())
    first, last = policy["snapshot_source_frames"]
    frames = np.arange(first, last + 1)
    frozen = args.package / "paired_targets.npz"
    frozen_sha = hashlib.sha256(frozen.read_bytes()).hexdigest()
    # The visualization gets a matching frame axis, while replay keeps the full pair hash.
    visual = args.run / "render_package"
    visual.mkdir()
    for asset in args.package.iterdir():
        if asset != frozen:
            (visual / asset.name).symlink_to(asset.resolve())
    pair = visual / frozen.name
    with np.load(frozen, allow_pickle=False) as source:
        indices = np.searchsorted(source["src_frames"], frames)
        np.testing.assert_array_equal(source["src_frames"][indices], frames)
        np.savez_compressed(pair, src_frames=frames, object_ids=source["object_ids"][indices],
                            video_fps=source["video_fps"])
    visual_sha = hashlib.sha256(pair.read_bytes()).hexdigest()
    with np.load(physics / "issued_drive_replay.npz", allow_pickle=False) as trace:
        if str(trace["loaded_pair_sha256"].item()) != frozen_sha:
            raise ValueError("Snapshot was replayed with another physical pair")
        rows = trace["source_row"]
        np.testing.assert_array_equal(np.unique(rows), np.arange(len(frames)))
        ends = np.r_[np.flatnonzero(rows[1:] != rows[:-1]), len(rows) - 1]
        np.savez_compressed(physics / "multicontact_trace.npz",
                            source_frames=frames, q_actual=trace["qpos"][ends],
                            actual_object=trace["object_pose"][ends],
                            loaded_pair_sha256=np.asarray(visual_sha),
                            physics_source_pair_sha256=np.asarray(frozen_sha),
                            playback_fps=len(frames) / (len(rows) * float(trace["physics_timestep_s"])))


if __name__ == "__main__":
    main()
