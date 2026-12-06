"""Check a pre-freeze station chain against support envelopes with the shared Stage 0 router."""

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "pipeline/agent3/stage0"))
from station_search import clearance_route


def transform(origin):
    t = np.eye(4)
    if origin is not None:
        t[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return t


def chassis(urdf):
    robot = ET.parse(urdf)
    transforms = {"base_link": np.eye(4)}
    joints = robot.findall("joint")
    for _ in joints:
        for j in joints:
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            if (
                j.get("type") == "fixed"
                and parent in transforms
                and child not in transforms
            ):
                transforms[child] = transforms[parent] @ transform(j.find("origin"))
    points = []
    for link in robot.findall("link"):
        if link.get("name") not in transforms:
            continue
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                raise ValueError("Unsupported R1 chassis collision primitive")
            vertices = trimesh.load(
                urdf.parent / mesh.get("filename"), force="mesh"
            ).vertices
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            t = transforms[link.get("name")] @ transform(collision.find("origin"))
            points.extend((vertices * scale) @ t[:3, :3].T + t[:3, 3])
    xy = np.array(points)[:, :2]
    return xy[ConvexHull(xy).vertices]


def rotate(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def footprint(shape):
    return shape[ConvexHull(shape).vertices]


def axes(poly):
    edge = poly - np.roll(poly, 1, axis=0)
    return (
        np.column_stack([-edge[:, 1], edge[:, 0]])
        / np.linalg.norm(edge, axis=1)[:, None]
    )


def support_envelopes(geometry, root):
    obstacles = []
    for name, data in geometry["supports"].items():
        if "collision_mesh" in data:
            points = np.asarray(
                trimesh.load(root / data["collision_mesh"], force="mesh").vertices
            )
            xy, top = footprint(points[:, :2]), float(points[:, 2].max())
            # Enclose complex mesh silhouettes to keep edge checks inexpensive.
            xy = trimesh.bounds.oriented_bounds_2D(xy)
            inverse = np.linalg.inv(xy[0])
            xy = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * xy[1] / 2) @ inverse[
                :2, :2
            ].T + inverse[:2, 2]
        else:
            center = np.asarray(data["center"])
            xy = (
                np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
                * data["half_extents"][:2]
            ) @ rotate(data.get("yaw", 0)).T + center[:2]
            top = center[2]
        obstacles.append((name, xy, axes(xy), top))
    return obstacles


def inspect(geometry_path, itinerary, out, urdf):
    geometry = json.loads(geometry_path.read_text())
    task = json.loads(itinerary.read_text())
    hull = chassis(urdf)
    obs = support_envelopes(geometry, geometry_path.parent)
    stations = task["stations"]
    radius = float(task["payload_bound_radius_m"])
    if (
        radius <= 0
        or not np.isfinite(radius)
        or len(stations) < 2
        or len(task["carry_local_xyz_m"]) != len(stations) - 1
    ):
        raise ValueError(
            "expected positive bounding sphere and one measured or designed carry offset per leg"
        )
    rows, legs = [], []
    for a, b, payload in zip(stations, stations[1:], task["carry_local_xyz_m"]):
        start, finish = (np.asarray(s["world_se2"], dtype=float) for s in (a, b))
        cargo = np.asarray(payload, dtype=float)

        def gaps(q):
            rotation = rotate(q[2])
            body = hull @ rotation.T + q[:2]
            body_axes = axes(body)
            center = cargo[:2] @ rotation.T + q[:2]
            chassis_gap = cargo_gap = np.inf
            for _, poly, normals, top in obs:
                dirs = np.vstack([normals, body_axes])
                x, y = body @ dirs.T, poly @ dirs.T
                chassis_gap = min(
                    chassis_gap,
                    np.maximum(x.min(0) - y.max(0), y.min(0) - x.max(0)).max(),
                )
                rel = poly @ normals.T - center @ normals.T
                lateral = np.maximum(rel.min(0), -rel.max(0)).max()
                cargo_gap = min(cargo_gap, max(lateral, cargo[2] - top) - radius)
            return float(chassis_gap), float(cargo_gap)

        leg = {
            "from": a["support_id"],
            "to": b["support_id"],
            "start_gaps_m": gaps(start),
            "end_gaps_m": gaps(finish),
        }
        legs.append(leg)
        try:
            if min(*leg["start_gaps_m"], *leg["end_gaps_m"]) < 0.04:
                raise ValueError(
                    "station endpoint fails 40 mm chassis or payload envelope"
                )
            path = clearance_route(start, finish, lambda q: min(gaps(q)))
        except ValueError as error:
            leg.update(passed=False, reason=str(error))
            continue
        leg.update(passed=True, waypoints_world_se2=path.tolist())
        for left, right in zip(path, path[1:]):
            samples = max(
                1,
                int(np.ceil(np.linalg.norm(right[:2] - left[:2]) / 0.02)),
                int(np.ceil(abs(right[2] - left[2]) / np.deg2rad(3))),
            )
            for q in np.linspace(left, right, samples + 1):
                base_gap, payload_gap = gaps(q)
                rows.append(
                    [a["support_id"], b["support_id"], *q, base_gap, payload_gap]
                )
    out.mkdir(parents=True, exist_ok=True)
    (out / "route.json").write_text(
        json.dumps(
            {
                "frame": "world, metres and radians",
                "geometry": geometry_path.name,
                "stations": stations,
                "legs": legs,
                "all_passed": all(leg["passed"] for leg in legs),
                "scope": "R1 rigid chassis hull and fixed carried-object sphere versus extruded support envelopes; continuous arm motion and dynamics require separate verification",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with (out / "route_samples.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            ["from", "to", "x_m", "y_m", "yaw_rad", "base_gap_m", "payload_gap_m"]
        )
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "itinerary", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--urdf",
        type=Path,
        default=ROOT / "third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf",
    )
    args = p.parse_args()
    inspect(args.geometry, args.itinerary, args.out, args.urdf)
