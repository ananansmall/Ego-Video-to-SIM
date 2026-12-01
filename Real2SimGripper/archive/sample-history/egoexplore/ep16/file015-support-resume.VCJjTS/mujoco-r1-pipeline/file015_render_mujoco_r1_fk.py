"""Render the imported R1 collision links and source-referenced bottle pose."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from file015_mujoco_r1_fk_probe import BASE, JOINTS, load_commands


def render(renderer, data, camera, center, distance):
    camera.lookat[:] = center
    camera.distance = distance
    renderer.update_scene(data, camera=camera)
    return renderer.render().copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("bottle", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--posture", type=Path, required=True)
    a = p.parse_args()
    root = ET.parse(a.model).getroot()
    asset = root.find("asset")
    world = root.find("worldbody")
    ET.SubElement(asset, "mesh", name="file015_vial", file=str(a.bottle.resolve()))
    ET.SubElement(world, "geom", type="plane", size="10 10 .01", name="preview_grid", rgba=".25 .31 .36 1")
    ET.SubElement(world, "light", pos="-2 2 4", dir=".5 0 -1", diffuse=".9 .9 .9")
    part = ET.SubElement(world, "body", name="file015_reference_vial", mocap="true")
    ET.SubElement(part, "geom", type="mesh", mesh="file015_vial", rgba=".95 .88 .56 1")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    path = a.out.with_suffix(".xml")
    ET.ElementTree(root).write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    stationary = json.loads(a.posture.read_text())["other_joint_positions"]
    for name, value in stationary.items():
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if index >= 0:
            data.qpos[model.jnt_qposadr[index]] = value
    address = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,j)] for j in BASE+JOINTS]
    palm = []
    for name, rgb in (("right_gripper_link", [.28,.47,.84,1]), ("right_gripper_finger_link1",[.96,.55,.23,1]),
                      ("right_gripper_finger_link2",[.24,.81,.62,1])):
        idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        palm.append(idx)
        model.geom_rgba[model.geom_bodyid == idx] = rgb
    mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "file015_reference_vial")]
    with np.load(a.trace, allow_pickle=False) as f:
        bottle = f["T_world_object"]
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.azimuth = 130
    camera.elevation = -22
    panels = []
    report = []
    for (source, base, q), pose in zip(load_commands(a.trace, a.csv), bottle, strict=True):
        data.qpos[address] = np.r_[base,q]
        data.mocap_pos[mocap] = pose[:3,3]
        mujoco.mju_mat2Quat(data.mocap_quat[mocap], pose[:3,:3].copy().reshape(-1))
        mujoco.mj_forward(model, data)
        contacts = []
        for contact in data.contact:
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[j])
                     for j in (contact.geom1, contact.geom2)]
            if "file015_reference_vial" in names:
                contacts.append(dict(body_names=names, normal_gap_mm=1000*float(contact.dist)))
        report.append(dict(source_frame=source, bottle_geom_contacts=contacts))
        whole = render(renderer, data, camera, [base[0], base[1], .8], 3.)
        detail = render(renderer, data, camera, (data.xpos[palm[0]]+pose[:3,3])/2, .52)
        row = np.hstack([whole, detail])
        cv2.rectangle(row, (0,0), (1280,36), (22,25,32), -1)
        cv2.putText(row, f"F{source}  MuJoCo FK inspection | collision geometry | bottle at reference pose",
                    (12,25), cv2.FONT_HERSHEY_SIMPLEX, .64, (235,240,245), 1, cv2.LINE_AA)
        panels.append(row)
    renderer.close()
    cv2.imwrite(str(a.out), cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR))
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
