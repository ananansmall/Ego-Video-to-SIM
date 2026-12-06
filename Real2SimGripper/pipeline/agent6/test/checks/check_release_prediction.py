"""Compare a single release station prediction with the matching rendered physical replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from check_task_view import read_episode, validate_visibility


def inspect(run, replay):
    episode = run / "episode/episode.hdf5"
    data = read_episode(episode)
    trace = replay / "multicontact_trace.npz"
    if hashlib.sha256(trace.read_bytes()).hexdigest() != data["trace_sha256"]:
        raise ValueError("Prediction replay differs from recorded episode trace")
    verdict = json.loads((replay / "verdict.json").read_text())
    if verdict["loaded_pair_sha256"] != data["pair_sha256"]:
        raise ValueError("Pair mismatch")
    trial, = verdict["release_station_trials"]
    chosen, = [c for c in trial["candidates"] if c["yaw_delta_rad"] == trial["selected_delta_rad"]]
    planned = np.asarray(chosen["T_world_head_optical"])
    goal = np.asarray(trial["goal_center_world_m"])
    with (run / "head_visibility.csv").open() as source:
        pixels = list(csv.DictReader(source))
    if validate_visibility(pixels, data)["status"] != "matched":
        raise ValueError("Segmentation does not match the episode")
    by_row = {int(p["row"]): p for p in pixels}
    with h5py.File(episode) as h:
        K = h["vision/K_head"][:]
        heads = h["vision/T_world_head_sapien"][:]
        objects = h["object/T_world_object"][:, :3, 3]
    # Columns are OpenCV right/down/forward expressed in SAPIEN forward/left/up.
    axes = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])

    def projection(R, origin, point):
        ray = R.T @ (point - origin)
        if ray[2] <= 0:
            return None
        return ((K @ ray)[:2] / ray[2]).tolist()

    pred = projection(planned[:3, :3], planned[:3, 3], goal)
    rows = []
    for i in np.flatnonzero(data["events"]["authorized_release"]):
        measured = heads[i, :3, :3] @ axes
        origin = heads[i, :3, 3]
        rows.append(dict(frame=int(data["frames"][i]), measured_head_goal_uv=projection(measured, origin, goal),
                         measured_head_object_uv=data["uv"][i].tolist(), center_in_view=bool(data["center_in_view"][i]),
                         visible_pixels=int(by_row[int(data["rows"][i])]["visible_object_pixels"]),
                         head_position_difference_mm=float(1000*np.linalg.norm(origin-planned[:3, 3])),
                         head_angle_difference_deg=float(np.rad2deg(Rotation.from_matrix(measured.T @ planned[:3, :3]).magnitude())),
                         goal_object_difference_mm=float(1000*np.linalg.norm(goal-objects[i]))))
    return dict(trace_sha256=data["trace_sha256"], pair_sha256=data["pair_sha256"],
                image_wh=[data["width"], data["height"]], predicted_head_goal_uv=pred,
                goal_source_frame=trial["goal_source_frame"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Published run with episode and segmentation")
    parser.add_argument("replay", type=Path, help="Same-trace physics directory with instrumented verdict")
    args = parser.parse_args()
    print(json.dumps(inspect(args.run, args.replay), indent=2, allow_nan=False))
