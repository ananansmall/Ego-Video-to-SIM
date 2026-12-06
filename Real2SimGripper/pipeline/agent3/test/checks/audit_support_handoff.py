"""Join captured wrist/bottle poses to independent 250 Hz contact readback."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from pipeline.agent3.stage2.replay_multicontact import _support_seat_surface, resolved_supports
from pipeline.validate_mobile_suite import digest


def audit(package, source, replay, support, output):
    geom_path = package / "geometry.json"
    geometry = json.loads(geom_path.read_text())
    shape = resolved_supports(package, {support: geometry["supports"][support]})[support]
    pair_sha = digest(package / "paired_targets.npz")
    rows = []
    with np.load(source, allow_pickle=False) as t, np.load(replay, allow_pickle=False) as r:
        if (str(r["source_trace_sha256"]) != digest(source)
                or str(r["geometry_sha256"]) != digest(geom_path)
                or str(r["loaded_pair_sha256"]) != pair_sha
                or str(t["loaded_pair_sha256"]) != pair_sha):
            raise ValueError("Contact replay does not refer to the frozen package and capture")
        for original, independently in (("source_row", "source_row"), ("measured_qpos", "qpos"),
                                        ("measured_object_pose", "object_pose"), ("support_impulse_ns", "support_impulse_ns"),
                                        ("finger_impulse_ns", "finger_impulse_ns")):
            np.testing.assert_array_equal(t["issued_drive_" + original], r[independently])
        obj = geometry["objects"][json.loads(source.with_name("verdict.json").read_text())["object_id"]]
        vertices = np.asarray(trimesh.load_mesh(package / obj.get("collision_mesh", obj["mesh"]), process=False).vertices)
        support_id = list(r["support_names"]).index(support)
        palm_id = list(r["gripper_body_names"]).index("right_gripper_link")
        subrows = r["source_row"]
        load = r["support_impulse_ns"][:, support_id]
        jaws = r["finger_impulse_ns"]
        palm = r["gripper_body_impulse_ns"][:, palm_id]
        for i in np.flatnonzero(t["support_ids"] == support):
            window = slice(*np.searchsorted(subrows, [i, i+1]))
            object_pose, wrist = t["actual_object"][i], t["actual_pad"][i]
            world = vertices @ object_pose[:3, :3].T + object_pose[:3, 3]
            height, inside = _support_seat_surface(world, shape)
            relative = np.linalg.solve(wrist, object_pose)
            active = t["live_carry_anchor_rows"][i]
            planned = np.linalg.inv(t["live_carry_object_to_pad"][i]) if active else None
            slip = None if planned is None else 1000 * np.linalg.norm((relative-planned)[:3, 3])
            slip_angle = None if planned is None else np.degrees(Rotation.from_matrix(
                planned[:3, :3].T @ relative[:3, :3]).magnitude())
            speed = np.linalg.norm(t["object_linear_velocity_m_s"][i])
            rows.append(dict(control_row=int(i), source_frame=int(t["source_frames"][i]),
                support_in_footprint=bool(inside), bottom_gap_mm=1000*(float(world[:, 2].min())-height) if inside else None,
                object_tilt_deg=float(np.degrees(np.arccos(np.clip(object_pose[2, 2], -1, 1)))),
                pad_error_mm=1000*float(np.linalg.norm(t["right_task_pad"][i,:3,3]-wrist[:3,3])),
                grip_shift_mm=slip, grip_rotation_deg=slip_angle,
                linear_speed_m_s=float(speed), support_substeps=int(np.count_nonzero(load[window])),
                support_impulse_ns=float(load[window].sum()), palm_substeps=int(np.count_nonzero(palm[window])),
                palm_impulse_ns=float(palm[window].sum()), finger1_impulse_ns=float(jaws[window,0].sum()),
                finger2_impulse_ns=float(jaws[window,1].sum()),
                support_authorized=bool(t["authorized_release"][i]), measured_open=bool(t["measured_opening"][i])))
    if not rows:
        raise ValueError("Selected support has no replay rows")
    with (output/"handoff.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(pair_sha256=pair_sha, source_trace_sha256=digest(source), replay_sha256=digest(replay),
                  support_id=support, rows=len(rows),
                  last_geometry_rows=[v for v in rows if v["bottom_gap_mm"] is not None][-5:],
                  support_rows=sum(v["support_substeps"]>0 for v in rows),
                  palm_rows=sum(v["palm_substeps"]>0 for v in rows),
                  measured_open_rows=sum(v["measured_open"] for v in rows),
                  gap_method="Conservative highest collision triangle over the measured hull's XY bounding box")
    (output/"handoff.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "source", "replay"):
        parser.add_argument(name, type=Path)
    parser.add_argument("support")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.package, args.source, args.replay, args.support, args.output)
