"""Verify same named R1 drives and pad FK on the MuJoCo and SAPIEN paths."""
import argparse
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


JOINTS = ([f"right_arm_joint{i}" for i in range(1, 7)]
          + [f"torso_joint{i}" for i in range(1, 5)]
          + [f"right_gripper_finger_joint{i}" for i in range(1, 3)])
JOINT_CSV = ([f"right_arm_joint_{i}_rad" for i in range(1, 7)]
             + [f"torso_joint_{i}_rad" for i in range(1, 5)])
BASE = ["base_travel_x", "base_travel_y", "base_travel_yaw"]
LINK = "right_gripper_link"


def load_commands(trace, csv_path):
    with np.load(trace, allow_pickle=False) as d:
        source, base, grip = d["src_frames"], d["base_se2"], d["grip"]
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if not np.array_equal(source, [int(row["source_frame"]) for row in rows]):
        raise ValueError("Source-indexed IK log and target trace do not match")
    return [(int(f), b, [float(row[j]) for j in JOINT_CSV] + g.tolist())
            for f, b, g, row in zip(source, base, grip, rows)]


def make_urdf(source, out):
    tree = ET.parse(source)
    root = tree.getroot()
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", fusestatic="false", discardvisual="true", strippath="false")
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for mesh in link.findall(".//mesh"):
            target = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
            mesh.set("filename", str(target))
    tree.write(out)


def mujoco_models(urdf, out, pad_forward):
    import mujoco

    exported, converted = out / "r1_collision.urdf", out / "r1_collision_fixed.xml"
    make_urdf(urdf, exported)
    fixed = mujoco.MjModel.from_xml_path(str(exported))
    mujoco.mj_saveLastXML(str(converted), fixed)
    tree = ET.parse(converted)
    root = tree.getroot()
    body = root.find(".//body[@name='base_link']")
    if body is None:
        raise ValueError("Imported R1 model lost the base link")
    for name, kind, axis in zip(BASE, ("slide", "slide", "hinge"), ("1 0 0", "0 1 0", "0 0 1")):
        ET.SubElement(body, "joint", name=name, type=kind, axis=axis, limited="false")
    gripper = root.find(f".//body[@name='{LINK}']")
    if gripper is None:
        raise ValueError("Imported R1 model lost the gripper link")
    ET.SubElement(gripper, "site", name="r1_pad", pos=f"{pad_forward} 0 0", size="0.005")
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    for name in BASE + JOINTS:
        ET.SubElement(act, "position", name=name+"_position", joint=name, kp="1")
    output = out / "r1_planar_collision.xml"
    tree.write(output)
    return mujoco.MjModel.from_xml_path(str(output))


def run_mujoco(commands, urdf, out, pad_forward):
    import mujoco

    m = mujoco_models(urdf, out, pad_forward)
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in BASE + JOINTS]
    motors = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j+"_position") for j in BASE + JOINTS]
    if min(ids + motors) < 0 or len(set(ids)) != len(ids):
        raise ValueError("MuJoCo name mapping incomplete")
    addr = m.jnt_qposadr[ids]
    if not np.array_equal(m.actuator_trnid[motors, 0], ids):
        raise ValueError("MuJoCo drive-to-joint mapping differs")
    pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r1_pad")
    finger_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"right_gripper_finger_link{i}") for i in (1,2)]
    report = []
    for f, base, joints in commands:
        mujoco.mj_resetData(m, d)
        d.qpos[addr] = np.r_[base, joints]
        d.ctrl[motors] = np.r_[base, joints]
        mujoco.mj_forward(m, d)
        report.append(dict(source_frame=f, pad_xyz_m=d.site_xpos[pad].copy().tolist(),
                           pad_rotation=d.site_xmat[pad].copy().reshape(3,3).tolist(),
                           finger_origin_xyz_m=d.xpos[finger_bodies].copy().tolist()))
    return dict(engine=f"MuJoCo {mujoco.__version__}", dimensions=dict(nq=m.nq, nv=m.nv, nu=m.nu),
                address_by_name=dict(zip(BASE + JOINTS, addr.tolist())), frames=report)


def run_sapien(commands, stage, pad_forward):
    sys.path.insert(0, str(stage))
    from stage0_render import _build_scene, base_pose, build_joint_indices, rg

    scene, robot = _build_scene()
    names = {joint.get_name(): i for i, joint in enumerate(robot.get_active_joints())}
    ids = [names[joint] for joint in JOINTS]
    _, _, _, left = build_joint_indices(robot)
    q = robot.get_qpos()
    q[left] = rg.R1_LEFT_START
    stationary = {name: float(q[i]) for name, i in names.items() if name not in JOINTS}
    node = robot.find_link_by_name(LINK)
    fingers = [robot.find_link_by_name(f"right_gripper_finger_link{i}") for i in (1,2)]
    report = []
    for f, base, joints in commands:
        robot.set_root_pose(base_pose(*base))
        q[ids] = joints
        robot.set_qpos(q)
        T = node.get_pose().to_transformation_matrix()
        report.append(dict(source_frame=f, pad_xyz_m=(T[:3,3]+pad_forward*T[:3,0]).tolist(),
                           pad_rotation=T[:3,:3].tolist(), finger_origin_xyz_m=[x.get_pose().p.tolist() for x in fingers]))
    return dict(engine="SAPIEN", frames=report, other_joint_positions=stationary)


def compare_engines(mujoco, sapien):
    rows = []
    for mj, sp in zip(mujoco["frames"], sapien["frames"], strict=True):
        if mj["source_frame"] != sp["source_frame"]:
            raise ValueError("FK reports have different source indexes")
        matrices = np.asarray(mj["pad_rotation"]) @ np.asarray(sp["pad_rotation"]).T
        u, _, vt = np.linalg.svd(matrices)
        relative = u @ vt
        delta = np.arccos(np.clip((np.trace(relative)-1.)/2., -1., 1.))
        rows.append(dict(source_frame=mj["source_frame"],
                         pad_difference_mm=float(1000*np.linalg.norm(
                             np.subtract(mj["pad_xyz_m"], sp["pad_xyz_m"]))),
                         pad_orientation_difference_deg=float(np.degrees(delta)),
                         finger_origin_differences_mm=(1000*np.linalg.norm(np.subtract(
                             mj["finger_origin_xyz_m"], sp["finger_origin_xyz_m"]), axis=1)).tolist()))
    return dict(scope="source-indexed FK and actuator addresses; forward evaluation without physics steps", frames=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("mujoco", "sapien"))
    p.add_argument("trace", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--pad-forward", required=True, type=float)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    commands = load_commands(a.trace, a.csv)
    report = (run_mujoco(commands, a.urdf, a.out, a.pad_forward) if a.engine == "mujoco"
              else run_sapien(commands, a.stage, a.pad_forward))
    (a.out / f"fk_{a.engine}.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    paths = [a.out / f"fk_{engine}.json" for engine in ("mujoco", "sapien")]
    if all(path.is_file() for path in paths):
        comparison = compare_engines(*(json.loads(path.read_text()) for path in paths))
        (a.out / "fk_cross_engine.json").write_text(json.dumps(comparison, indent=2)+"\n")


if __name__ == "__main__":
    main()
