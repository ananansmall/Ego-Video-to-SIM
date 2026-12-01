"""Solve the exact target variants with identical per-frame original joint seeds."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--geometry-csv", type=Path, help="Export the D variant's warm-seeded solved joints")
    a = p.parse_args()
    sys.path.insert(0, str(a.stage))
    from stage0_render import _build_scene, base_pose, bp, build_joint_indices, rg, solve_arm

    with (a.stage / "render_v2/stage0_frame_errors.csv").open() as f:
        rows = {int(x["source_frame"]): x for x in csv.DictReader(f)}
    scene, robot = _build_scene()
    right, torso, fingers, left = build_joint_indices(robot)
    active = robot.get_active_joints()
    selected = right + torso
    limits = np.vstack((bp._limits("right"), [active[i].get_limits()[0] for i in torso]))
    limits[6:, 0] = np.maximum(limits[6:, 0], -.25)
    limits[6:, 1] = np.minimum(limits[6:, 1], .25)
    neutral = np.r_[np.asarray(rg.R1_RIGHT_PARK), np.zeros(4)]
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    reports = {}
    for src in sorted(a.run.glob("[ABCD]_*.npz")):
        run = []
        with np.load(src, allow_pickle=False) as d:
            for frame, base, T, grip in zip(d["src_frames"], d["base_se2"], d["T_world_pad"], d["grip"]):
                row = rows[frame]
                warm = np.array([float(row[f"right_arm_joint_{i}_rad"]) for i in range(1, 7)]
                                + [float(row[f"torso_joint_{i}_rad"]) for i in range(1, 5)])
                q[selected], q[fingers] = warm, grip
                robot.set_root_pose(base_pose(*base))
                robot.set_qpos(q)
                solution, pos, rot, chosen = solve_arm(robot, selected, (T[:3,3], T[:3,:3]), warm, neutral, limits)
                run.append(dict(source_frame=int(frame), position_error_mm=1000*pos, orientation_error_deg=float(np.rad2deg(rot)),
                                chosen_seed=chosen, solution_q_rad=solution.tolist(),
                                limit_slack_min_rad=float(np.min(np.minimum(solution-limits[:,0],limits[:,1]-solution)))))
        reports[src.stem] = run
    a.out.write_text(json.dumps(reports, indent=2, allow_nan=False)+"\n")
    if a.geometry_csv:
        columns = ["source_frame", *[f"right_arm_joint_{i}_rad" for i in range(1,7)],
                   *[f"torso_joint_{i}_rad" for i in range(1,5)]]
        geometry = reports["D_geometry_contact_target"]
        with a.geometry_csv.open("w") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows([[row["source_frame"], *row["solution_q_rad"]] for row in geometry])
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
