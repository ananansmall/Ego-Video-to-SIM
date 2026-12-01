"""Probe frame-indexed R1 contacts against the tracked bottle hull in SAPIEN."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien

from plan_file015_ik import JOINT_NAMES, csv_names, robot_context
from run_file015_bench import DT, pose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("hull", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--diagnostic-openings", type=Path,
                   help="Keep approach open until the first calibrated anchor, then examine the nominal calibrated aperture")
    args = p.parse_args()
    with np.load(args.plan / "planned_trace.npz", allow_pickle=False) as z:
        t = dict(z)
    with (args.plan / "ik.csv").open() as f:
        rows = list(csv.DictReader(f))
    source = t["src_frames"]
    if not np.array_equal(source, [int(row["source_frame"]) for row in rows]):
        raise ValueError("IK source mismatch")
    scene, robot, _, rg = robot_context(args.repo, args.urdf)
    scene.set_timestep(DT)
    joint = robot.get_active_joints()
    idx = {j.get_name(): i for i, j in enumerate(joint)}
    arm = [idx[k] for k in JOINT_NAMES]
    fingers = [idx[f"right_gripper_finger_joint{i}"] for i in (1, 2)]
    left_arm = [idx[f"left_arm_joint{i}"] for i in range(1, 7)]
    q = robot.get_qpos()
    q[left_arm] = rg.R1_LEFT_START
    opening = t["grip"]
    if args.diagnostic_openings:
        with np.load(args.diagnostic_openings, allow_pickle=False) as calibrated:
            first = int(calibrated["source_frames"][0])
            nominal = calibrated["grip"][0]
        opening = np.where((source < first)[:, None], .045, nominal[None])
        q[[idx[f"left_gripper_finger_joint{i}"] for i in (1, 2)]] = .045
    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_file(str(args.hull))
    bottle = builder.build_kinematic(name="diagnostic_bottle")
    robot_links = {link.get_name() for link in robot.get_links()}
    finger_names = {f"right_gripper_finger_link{i}" for i in (1, 2)}
    entries = []
    for i, f in enumerate(source):
        x, y, yaw = t["base_se2"][i]
        robot.set_root_pose(sapien.Pose(p=[x, y, 0], q=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        q[arm] = [float(rows[i][name]) for name in csv_names()]
        q[fingers] = opening[i]
        robot.set_qpos(q)
        robot.set_qvel(np.zeros_like(q))
        for j, pos in zip(joint, q):
            j.set_drive_target(float(pos))
        bottle.set_pose(pose(t["T_world_object"][i]))
        rg.step_sim(scene, robot, 1)
        for contact in scene.get_contacts():
            names = {body.get_entity().get_name() for body in contact.bodies}
            if "diagnostic_bottle" in names and names & robot_links:
                kind = "pad" if names & finger_names else "non_pad_bottle"
            elif len(names) == 2 and names <= robot_links:
                kind = "self"
            else:
                continue
            separation = min((float(point.separation) for point in contact.points), default=0.)
            impulse = sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
            if separation < -1e-4 or impulse > 1e-7:
                entries.append({"source_frame": int(f), "kind": kind, "links": sorted(names),
                                "max_overlap_mm": max(0., -separation * 1000.),
                                "impulse_Ns": impulse})
    report = {
        "scope": "Independent frames, one 4 ms step with tracked kinematic object; no rack, no free-bottle response.",
        "frame_count": len(source),
        "diagnostic_aperture_override": bool(args.diagnostic_openings),
        "rows": entries,
    }
    for kind in ("pad", "non_pad_bottle", "self"):
        match = [row for row in entries if row["kind"] == kind]
        report[kind] = {"frame_count": len({row["source_frame"] for row in match}),
                        "peak": max(match, key=lambda row: row["max_overlap_mm"], default=None)}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
