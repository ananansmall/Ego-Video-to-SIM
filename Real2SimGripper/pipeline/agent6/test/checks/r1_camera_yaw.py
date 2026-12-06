#!/usr/bin/env python3
"""Check the R1 URDF zero pose and torso_joint4 yaw sign with stdlib only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

DEFAULT_RELATIVE_URDF = Path("third_party/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")
TEST_JOINT = "torso_joint4"
TEST_DEG = 10.0


def identity():
    return [[float(i == j) for j in range(4)] for i in range(4)]


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def joint_origin(joint):
    origin = joint.find("origin")
    xyz = [0.0] * 3 if origin is None else [float(v) for v in origin.get("xyz", "0 0 0").split()]
    r, p, y = [0.0] * 3 if origin is None else [float(v) for v in origin.get("rpy", "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rotation = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    transform = identity()
    for i in range(3):
        transform[i][:3] = rotation[i]
        transform[i][3] = xyz[i]
    return transform


def joint_motion(joint, angle):
    transform = identity()
    if joint.get("type") not in ("revolute", "continuous") or angle == 0:
        return transform
    axis = [float(v) for v in joint.find("axis").get("xyz").split()]
    norm = math.sqrt(sum(v * v for v in axis))
    x, y, z = [v / norm for v in axis]
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    rotation = [
        [t*x*x+c, t*x*y-s*z, t*x*z+s*y],
        [t*x*y+s*z, t*y*y+c, t*y*z-s*x],
        [t*x*z-s*y, t*y*z+s*x, t*z*z+c],
    ]
    for i in range(3):
        transform[i][:3] = rotation[i]
    return transform


def find_default_urdf():
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        candidate = base / DEFAULT_RELATIVE_URDF
        if candidate.is_file():
            return candidate
    return DEFAULT_RELATIVE_URDF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", nargs="?", type=Path, default=find_default_urdf(),
                        help="URDF path (default: repository R1 URDF)")
    path = parser.parse_args().urdf.resolve()
    root = ET.parse(path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    if TEST_JOINT not in joints:
        raise SystemExit(f"missing {TEST_JOINT!r} in {path}")
    yaw_joint = joints[TEST_JOINT]
    axis = [float(v) for v in yaw_joint.find("axis").get("xyz").split()]
    limit = yaw_joint.find("limit")
    lower, upper = float(limit.get("lower")), float(limit.get("upper"))
    q = math.radians(TEST_DEG)
    if yaw_joint.get("type") != "revolute" or axis != [0.0, 0.0, 1.0]:
        raise SystemExit(f"expected {TEST_JOINT} to be a +Z revolute joint; got {yaw_joint.get('type')} {axis}")
    if not lower <= q <= upper:
        raise SystemExit(f"test angle {q} rad outside joint limits [{lower}, {upper}]")

    by_child = {joint.find("child").get("link"): joint for joint in joints.values()}

    def pose(link, values):
        joint = by_child.get(link)
        if joint is None:
            return identity()
        parent = joint.find("parent").get("link")
        return multiply(multiply(pose(parent, values), joint_origin(joint)),
                        joint_motion(joint, values.get(joint.get("name"), 0.0)))

    def head(values):
        transform = pose("zed_link", values)
        forward = [transform[i][2] for i in range(3)]  # ZED optical forward: +Z in zed_link.
        xyz = [transform[i][3] for i in range(3)]
        yaw = math.degrees(math.atan2(forward[1], forward[0]))
        pitch = math.degrees(math.atan2(forward[2], math.hypot(forward[0], forward[1])))
        return forward, xyz, yaw, pitch

    forward0, xyz0, yaw0, pitch0 = head({})
    forward1, xyz1, yaw1, pitch1 = head({TEST_JOINT: q})
    delta_yaw = (yaw1 - yaw0 + 180.0) % 360.0 - 180.0
    cross = [
        forward0[1]*forward1[2] - forward0[2]*forward1[1],
        forward0[2]*forward1[0] - forward0[0]*forward1[2],
        forward0[0]*forward1[1] - forward0[1]*forward1[0],
    ]
    axis_angle = math.degrees(math.atan2(math.sqrt(sum(v*v for v in cross)),
                                         sum(a*b for a, b in zip(forward0, forward1))))
    if abs(delta_yaw - TEST_DEG) > 1e-6 or abs(pitch1 - pitch0) > 1e-6:
        raise SystemExit(f"unexpected optical-axis response: yaw={delta_yaw}°, pitch={pitch1-pitch0}°")

    result = {
        "status": "PASS",
        "urdf_file": path.name,
        "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "joint": {"name": TEST_JOINT, "type": yaw_joint.get("type"), "axis": axis,
                  "limits_rad": [lower, upper], "test_q_rad": q, "test_q_deg": TEST_DEG},
        "units": {"translation": "m", "joint_angle": "rad", "reported_angles": "deg"},
        "q_zero": {"zed_link_origin_m": [round(v, 6) for v in xyz0],
                   "zed_link_plus_z_axis": [round(v, 9) for v in forward0],
                   "optical_yaw_pitch_deg": [round(yaw0, 6), round(pitch0, 6)]},
        "q_torso_joint4_plus_10deg": {
            "zed_link_origin_m": [round(v, 6) for v in xyz1],
            "zed_link_plus_z_axis": [round(v, 9) for v in forward1],
            "optical_yaw_pitch_deg": [round(yaw1, 6), round(pitch1, 6)],
        },
        "delta": {"optical_yaw_deg": round(delta_yaw, 6),
                  "optical_pitch_deg": round(pitch1 - pitch0, 6),
                  "optical_axis_angle_deg": round(axis_angle, 6)},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
