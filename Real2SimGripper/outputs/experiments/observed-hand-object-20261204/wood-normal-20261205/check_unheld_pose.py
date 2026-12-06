"""Measure seating after removing the gripper from two frozen pose hypotheses."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from pipeline.agent3.stage2.replay_multicontact import (
    add_object, add_supports, resolved_supports, rg, sapien,
)


def audit(package, receipt, observed, output):
    geometry = json.loads((package / "geometry.json").read_text())
    plan = json.loads(receipt.read_text())
    obj, support = plan["object_id"], plan["support_id"]
    with h5py.File(observed) as f:
        loaded = f["object/T_world_object"][-1]
        down = np.asarray(json.loads((observed.parent/"lower.json").read_text())["bottom_normal_in_object"])
    results = {}
    output.mkdir()
    with (output/"free-seat.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["initial_pose", "time_s", "x_m", "y_m", "z_m", "bottom_tilt_deg", "support_impulse_ns"])
        for label, initial in (("authored", np.asarray(plan["world_T_object_seat"])), ("measured_held", loaded)):
            engine = sapien.Engine()
            scene = rg.setup_scene(engine, with_ground=False)
            material = scene.create_physical_material(1., .9, 0.)
            add_supports(scene, resolved_supports(package, {support: geometry["supports"][support]}),
                         material, geometry.get("support_height_m", .045))
            body = add_object(scene, package, obj, geometry["objects"][obj], initial, material)
            dt = scene.get_timestep()
            required = dt * geometry["objects"][obj]["mass_kg"] * 9.81 * geometry["release_support_fraction"]
            samples = []
            for i in range(round(2. / dt)):
                scene.step()
                pose = body.get_pose().to_transformation_matrix()
                xyz = pose[:3, 3]
                tilt = float(np.degrees(np.arccos(np.clip(-(pose[:3, :3] @ down)[2], -1., 1.))))
                impulse = sum(abs(float(pt.impulse[2])) for c in scene.get_contacts()
                              if {a.get_entity().get_name() for a in c.bodies} == {obj, support}
                              for pt in c.points if abs(pt.normal[2]) > .8)
                samples.append([*xyz, tilt, impulse])
                writer.writerow([label, (i+1)*dt, *samples[-1]])
            tail = np.asarray(samples[-round(1./dt):])
            results[label] = dict(initial_xyz_m=initial[:3, 3].tolist(), final_xyz_m=xyz.tolist(),
                                  initial_bottom_tilt_deg=float(np.degrees(np.arccos(np.clip(-(initial[:3, :3] @ down)[2], -1., 1.)))),
                                  final_bottom_tilt_deg=tilt,
                                  max_xy_motion_mm=float(1000*np.max(np.linalg.norm(np.asarray(samples)[:, :2]-initial[:2, 3], axis=1))),
                                  final_second_support_steps=int(np.sum(tail[:, 4] >= required)),
                                  final_second_position_span_mm=float(1000*np.linalg.norm(np.ptp(tail[:, :3], axis=0))))
    (output/"free-seat.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "receipt", "observed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.package, args.receipt, args.observed, args.output)
