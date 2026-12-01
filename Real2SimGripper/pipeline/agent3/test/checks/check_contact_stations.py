"""Check that the framewise station preview honors its source windows and camera contract."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(directory):
    stations = json.loads((directory / "contact_stations.json").read_text())
    with (directory / "stage0_0_frame_errors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    frames = np.array([int(row["source_frame"]) for row in rows])
    if not len(frames) or np.any(np.diff(frames) <= 0):
        raise ValueError("Expected one ordered replay row per source frame")
    def column(key):
        return np.array([float(row[key]) for row in rows])
    base = np.column_stack([column("base_fk_x_m"), column("base_fk_y_m"), column("base_fk_yaw_rad")])
    inside = column("head_object_center_in_frustum") == 1
    pixels = column("head_object_visible_pixels")
    gap, pad = column("body_proxy_clearance_mm"), column("pad_position_error_mm")
    yaw, pitch = column("head_yaw_error_deg"), column("head_pitch_error_deg")
    observed = column("source_camera_observed") == 1
    def metrics(mask):
        if not mask.any():
            raise ValueError("Empty measurement interval")
        return dict(rows=int(mask.sum()), fk_p95_mm=float(np.percentile(pad[mask], 95)),
                    min_proxy_mm=float(gap[mask].min()), negative_proxy_rows=int((gap[mask]<0).sum()),
                    center_in_frustum=int(inside[mask].sum()), visible_rows=int((pixels[mask]>0).sum()),
                    median_visible_pixels=float(np.median(pixels[mask])))
    result = {"all": metrics(np.ones(len(frames), bool)), "windows": []}
    if observed.any():
        result["observed_camera"] = dict(**metrics(observed),
            yaw_abs_p95_deg=float(np.percentile(abs(yaw[observed]),95)),
            pitch_abs_p95_deg=float(np.percentile(abs(pitch[observed]),95)))
    for station in stations:
        windows = station["ranges"]
        first, last = windows[0][0], windows[-1][1]
        idx = np.flatnonzero((frames >= first) & (frames <= last))
        drift = base[idx]-base[idx[0]]
        if not np.allclose(drift, 0., rtol=0., atol=1e-7):
            raise ValueError(f"Station moved between source frames {first} and {last}")
        for begin, end in windows:
            mask = (frames>=begin) & (frames<=end)
            result["windows"].append(dict(support=station["support"], frames=[begin,end],
                                          max_xy_drift_mm=float(1000*np.linalg.norm(drift[:,:2],axis=1).max()),
                                          **metrics(mask)))
    result["joint_step_max_deg"] = float(column("joint_step_deg").max())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
