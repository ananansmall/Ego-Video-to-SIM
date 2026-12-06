"""Isolate a replay object's original and release supports with paired gravity trials."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.validate_mobile_suite import digest, verify_geometry
from pipeline.agent3.stage2.replay_multicontact import add_object, add_supports, resolved_supports, rg


def trial(package, geometry, obj, support, pose, keep, span):
    scene = rg.setup_scene(sapien.Engine(), with_ground=False)
    material = scene.create_physical_material(1., .9, 0.)
    if keep:
        single = resolved_supports(package, {support: geometry["supports"][support]})
        add_supports(scene, single, material, geometry.get("support_height_m", .045))
    body = add_object(scene, package, obj, geometry["objects"][obj], pose, material)
    positions = [body.get_pose().p.copy()]
    loads = []
    initial_penetration = None
    fraction = geometry.get("release_support_fraction", .5)
    required = geometry["objects"][obj]["mass_kg"] * 9.81 * scene.get_timestep() * fraction
    for step in range(500 if keep else 25):
        scene.step()
        positions.append(body.get_pose().p.copy())
        impulse = 0.
        for contact in scene.get_contacts():
            names = [b.get_entity().get_name() for b in contact.bodies]
            if obj not in names or support not in names:
                continue
            sign = 1 if names[0] == obj else -1
            for point in contact.points:
                impulse += max(0., sign * float(point.impulse[2]))
                if step == 0:
                    initial_penetration = max(initial_penetration or 0., -1000 * float(point.separation))
        loads.append(impulse)
    positions = np.asarray(positions)
    acceleration = 2 * np.polyfit(np.arange(9) * scene.get_timestep(), positions[:9], 2)[0]
    tail_span = np.linalg.norm(np.ptp(positions[-250:], axis=0))
    rot = Rotation.from_quat(body.get_pose().q[[1, 2, 3, 0]])
    angle = (rot.inv() * Rotation.from_matrix(pose[:3, :3])).magnitude()
    settled = min(loads[-250:]) >= required and tail_span <= span
    falling = np.linalg.norm(acceleration - [0, 0, -9.81]) < .05 and positions[-1, 2] < positions[0, 2]
    return dict(steps=len(loads), passed=bool(settled if keep else falling),
                delta_z_mm=1000 * float(positions[-1, 2] - positions[0, 2]),
                xy_displacement_mm=1000 * float(np.linalg.norm((positions[-1] - positions[0])[:2])),
                rotation_change_deg=float(np.degrees(angle)),
                first_step_contact_penetration_mm=initial_penetration,
                gravity_fit_m_s2=acceleration.tolist() if not keep else None,
                final_second_supported_steps=int(np.count_nonzero(np.asarray(loads[-250:]) >= required)) if keep else None,
                final_second_span_mm=1000 * float(tail_span) if keep else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--drop-mm", type=float, default=20., help="vertical offset above the recorded pose")
    args = parser.parse_args()
    if not np.isfinite(args.drop_mm) or args.drop_mm < 0:
        parser.error("--drop-mm must be finite and nonnegative")
    suite = json.loads((ROOT / "configs/mobile/mobile_suite.json").read_text())
    spec = suite["cases"][args.case]
    package = ROOT / spec["package"]
    verify_geometry(package, spec["geometry_assets_sha256"])
    receipt = json.loads((args.evidence / "compose.identity.json").read_text())["inputs"]
    for name, expected in spec["geometry_assets_sha256"].items():
        if receipt["package"]["files"][name]["sha256"] != expected:
            raise ValueError(f"Historical asset mismatch: {name}")
    p = args.evidence / "multicontact_trace.npz"
    for path, expected in [(p, receipt["trace"]["sha256"]),
                           (args.evidence / "verdict.json", receipt["verdict"]["sha256"])]:
        if digest(path) != expected:
            raise ValueError(f"Evidence hash mismatch: {path}")
    for key, file in [("geometry", "geometry.json"), ("pair", "paired_targets.npz")]:
        if digest(package / file) != spec["sha256"][key] or spec["sha256"][key] != receipt["package"]["files"][file]["sha256"]:
            raise ValueError(f"Frozen package mismatch: {file}")
    config = json.loads((ROOT / suite["physics_config"]).read_text())
    span = config.get("verification", {}).get("rest_position_span_mm", 5.) / 1000
    geometry = json.loads((package / "geometry.json").read_text())
    obj = json.loads((args.evidence / "verdict.json").read_text())["object_id"]
    visits = []
    with np.load(p, allow_pickle=False) as t, np.load(package / "paired_targets.npz", allow_pickle=False) as pair:
        if set(pair["object_ids"].astype(str)) != {obj}:
            raise ValueError("Trace object does not match the frozen pair")
        if str(t["loaded_pair_sha256"]) != spec["sha256"]["pair"]:
            raise ValueError("Loaded pair differs from manifest")
        def check(phase, row, support, pose):
            start = pose.copy()
            start[2, 3] += args.drop_mm / 1000
            visits.append(dict(phase=phase, row=int(row), support=str(support), start_matrix=start.tolist(),
                               retained=trial(package, geometry, obj, support, start, True, span),
                               removed=trial(package, geometry, obj, support, start, False, span)))
        check("initial", 0, t["origin_support_ids"][0], pair["T_world_object"][0])
        releases = t["release_event_indices"].astype(int).tolist()
        for auth, stop in zip(releases, releases[1:] + [len(t["source_frames"])]):
            support = t["support_ids"][auth]
            for row in range(auth, stop):
                if t["regrasp_contact"][row] or t["support_ids"][row] != support:
                    break
                if t["measured_opening"][row]:
                    check("measured_open", row, support, t["actual_object"][row])
                    break
            if visits[-1]["phase"] != "measured_open" or visits[-1]["row"] < auth:
                visits.append(dict(phase="missing_open", authorization_row=auth, support=str(support)))
    passed = all(v.get("retained", {}).get("passed") and v["removed"]["passed"] for v in visits)
    result = dict(case=args.case, object_id=obj, trace_sha256=receipt["trace"]["sha256"],
                  pair_sha256=spec["sha256"]["pair"], drop_offset_m=args.drop_mm / 1000, rest_span_m=span,
                  passed=bool(passed), visits=visits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
