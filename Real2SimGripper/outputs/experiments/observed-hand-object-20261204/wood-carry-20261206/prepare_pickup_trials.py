"""Prepare same-pair physical trials of screened first-grasp transforms."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from pipeline.agent3.test.checks.screen_supported_station import screen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "baseline", "config", "prior", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    base = json.loads((args.prior / "early-unload-runtime.json").read_text())
    mesh_path = args.prior / "pregrasp/mesh-grasp-with-headroom.json"
    measured_path = args.prior / "first-pickup-screen.json"
    original = json.loads(mesh_path.read_text())
    geometry = json.loads((args.package / "geometry.json").read_text())
    obj = geometry["objects"][original["object_id"]]
    mesh = trimesh.load_mesh(args.package / obj.get("collision_mesh", obj["mesh"]), process=False)
    pose = np.asarray(original["object_to_pad"], dtype=float)
    height = pose[2, 3]
    section = mesh.section(plane_origin=[0., 0., height], plane_normal=[0., 0., 1.])
    if section is None:
        raise ValueError("No transverse collider section at the registered contact height")
    pose[:2, 3] = section.centroid[:2]
    centered = screen(args.package, args.baseline, args.config, base["support_id"],
                      mesh_grasp=(original["source_grasp_frame"], pose))
    centered_path = args.out / "centered-pickup-offline.json"
    centered_path.write_text(json.dumps(centered, indent=2) + "\n")
    for label, path in (("mesh-pickup", mesh_path), ("measured-pickup", measured_path),
                        ("centered-pickup", centered_path)):
        candidate = json.loads(path.read_text())
        selected = candidate["selected"]
        if not selected or not selected["ik_eligible"]:
            print(label, "rejected before physics")
            continue
        if (selected["world_se2"] != base["nominal_station_world_m_rad"]
                or any(candidate[key] != base[key] for key in (
                    "pair_sha256", "geometry_sha256", "urdf_sha256", "support_id"))
                or candidate["config_sha256"] != base["physics_config_sha256"]):
            raise ValueError("Candidate moves station or changes frozen physics identity")
        pickup = {key: candidate[key] for key in ("object_id", "object_to_pad", "source_grasp_frame", "grasp_source")}
        pickup["screen_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (args.out / (label+".json")).write_text(json.dumps(dict(base, pickup_grasp=pickup), indent=2)+"\n")
        print(label, selected["max_step_deg"], pickup["screen_sha256"])


if __name__ == "__main__":
    main()
