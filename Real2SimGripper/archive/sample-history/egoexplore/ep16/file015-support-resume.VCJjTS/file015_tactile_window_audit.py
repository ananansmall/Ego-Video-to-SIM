"""Read independently recorded tactile channels for the reviewed source samples."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sensor", type=Path)
    p.add_argument("frames", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    reviewed = json.loads(a.frames.read_text())
    frame_ids = set(map(int, reviewed.values()))
    with np.load(a.sensor, allow_pickle=False) as data:
        channels = {side: data[f"tactile_{side}_L4_contact"] for side in ("L", "R")}
        source = data["video_frame_index"].astype(int)
        rows = []
        for i in np.flatnonzero(np.isin(source, sorted(frame_ids))):
            rows.append(dict(source_frame=int(source[i]),
                             active_taxels={side: int(np.count_nonzero(touch[i])) for side, touch in channels.items()}))
        if {row["source_frame"] for row in rows} != frame_ids:
            raise ValueError("Missing tactile rows on the source-frame timeline")
    report = dict(sensor=a.sensor.as_posix(), note="Tactile activity identifies hand contact only, not a contacted object.",
                  rows=rows)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
