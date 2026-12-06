"""Check full-pose bilateral FK on the original and inserted control rows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def metrics(values, limit):
    if not len(values):
        return None
    return {"p95": float(np.percentile(values, 95)), "max": float(np.max(values)),
            "within_limit_rows": int(np.count_nonzero(values <= limit)), "rows": len(values)}


def audit(package, preflight, destination):
    readback = preflight / "stage0_0_pose_readback.npz"
    pair_file = package / "paired_targets.npz"
    with np.load(readback, allow_pickle=False) as solved, np.load(pair_file, allow_pickle=False) as pair:
        if str(solved["pair_sha256"]) != hashlib.sha256(pair_file.read_bytes()).hexdigest():
            raise ValueError("FK readback was computed on another execution pair")
        rows = solved["source_frames"]
        np.testing.assert_array_equal(rows, pair["src_frames"])
        source = pair["original_source_frame"] if "original_source_frame" in pair else rows
        inserted = source != np.rint(source)
        errors = np.full((len(rows), 2, 4), np.nan)
        report = {}
        for side, label in enumerate(("right", "left")):
            target = solved[f"T_world_target_pad_{label}"]
            actual = solved["T_world_fk_pad"][:,side]
            valid = np.isfinite(target).all(axis=(1,2)) if side == 0 else solved["left_target_valid"]
            t, a = target[valid], actual[valid]
            errors[valid,side,0] = 1000*np.linalg.norm(t[:,:3,3]-a[:,:3,3],axis=1)
            errors[valid,side,1] = Rotation.from_matrix(
                np.swapaxes(t[:,:3,:3],1,2) @ a[:,:3,:3]).magnitude()*180/np.pi
            dots = np.einsum("nki,nki->ni",t[:,:3,:2],a[:,:3,:2])
            errors[valid,side,2:] = np.rad2deg(np.arccos(np.clip(dots,-1.,1.)))
            position = metrics(errors[valid,side,0],30.)
            orientation = metrics(errors[valid,side,1],12.)
            report[label] = {
                "valid_original_rows": int(np.count_nonzero(valid & ~inserted)),
                "valid_inserted_rows": int(np.count_nonzero(valid & inserted)),
                "position_mm": position, "rotation_deg": orientation,
                "approach_axis_deg": metrics(errors[valid,side,2],12.),
                "closing_axis_deg": metrics(errors[valid,side,3],12.),
                "pass": bool(position and orientation and position["p95"]<=30. and position["max"]<=60.
                             and orientation["p95"]<=12. and orientation["max"]<=25.),
            }

        with destination.with_suffix(".csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["row","original_source_frame","inserted","right_position_mm",
                             "right_pose_deg","right_approach_deg","right_closing_deg",
                             "left_position_mm","left_pose_deg","left_approach_deg","left_closing_deg"])
            writer.writerows([int(row), float(src), int(added), *err.ravel()]
                             for row,src,added,err in zip(rows,source,inserted,errors))
        report["both_wrist_pose_gates_pass"] = report["left"]["pass"] and report["right"]["pass"]
        report["rows"] = len(rows)
        report["pair_sha256"] = str(solved["pair_sha256"])
        destination.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("package","preflight","destination"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    audit(a.package,a.preflight,a.destination)
