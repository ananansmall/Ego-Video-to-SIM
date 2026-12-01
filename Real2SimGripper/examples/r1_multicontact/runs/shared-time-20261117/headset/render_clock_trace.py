"""Make a render-only trace sampled at the original fixed playback clock."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

cli = ArgumentParser(description=__doc__)
cli.add_argument("archive", type=Path)
cli.add_argument("measured", type=Path)
cli.add_argument("output", type=Path)
args = cli.parse_args()

with np.load(args.archive, allow_pickle=False) as archive, np.load(args.measured, allow_pickle=False) as samples:
    ticks = np.cumsum(archive["physics_substeps"]) - 1
    frames = archive["source_frames"]
    if len(ticks) != len(frames) or ticks[-1] != len(samples["time_s"])-1:
        raise ValueError("wall-clock duration or row count differs from baseline")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/"multicontact_trace.npz", source_frames=frames,
        source_time_frames=frames.astype(float), sim_time_s=samples["time_s"][ticks],
        q_actual=samples["actual_q"][ticks], actual_object=samples["object_pose"][ticks],
        replay_source_frame=samples["source_frame"][ticks], playback_fps=archive["playback_fps"])
