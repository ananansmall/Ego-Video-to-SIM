#!/usr/bin/env python3
"""MuJoCo counterpart to the isolated file-015 R1 bottle pinch fixture."""
import argparse, hashlib, json, sys
from pathlib import Path
import cv2, imageio.v2 as imageio, mujoco, numpy as np, trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from file015_object_pinch_probe import finger_geometry

DEFAULT_URDF = Path("/cto_studio/linzhengan/3d_ws/Ego-Video-to-SIM/libs/GalaxeaManipSim/galaxea_sim/assets/r1/robot.urdf")
DT, STEPS, MASS, FRICTION, PAD_FORWARD = 0.004, 480, 0.08, 0.5, 0.0369
FORCE_EPS = 1e-6


def vfmt(v):
    return " ".join(f"{float(x):.12g}" for x in np.asarray(v).ravel())


def quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return [q[3], q[0], q[1], q[2]]


def mj_pose(model, data, body_id):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(data.xquat[body_id][[1, 2, 3, 0]]).as_matrix()
    T[:3, 3] = data.xpos[body_id]
    return T


def box_inertia(half, mass=0.05):
    x, y, z = map(float, half)
    return [mass*(y*y+z*z)/3, mass*(x*x+z*z)/3, mass*(x*x+y*y)/3]


def twist_tilt(R, axis):
    q=Rotation.from_matrix(R).as_quat()
    qtw=np.r_[axis*np.dot(q[:3],axis),q[3]]
    n=float(np.linalg.norm(qtw))
    qtw=np.array([0.,0.,0.,1.]) if n<1e-12 else qtw/n
    if qtw[3]<0: qtw=-qtw
    spin=2.*np.arctan2(np.linalg.norm(qtw[:3]),qtw[3])
    swing=(Rotation.from_matrix(R)*Rotation.from_quat(qtw).inv()).magnitude()
    return float(np.degrees(spin)),float(np.degrees(swing))


def make_xml(path, obj_T, pad_T, specs, limits):
    chunks = [
        '<mujoco model="file015_r1_pinch_fixture">',
        '<compiler angle="radian" meshdir="." inertiafromgeom="true" autolimits="true"/>',
        f'<option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="100" tolerance="1e-9" cone="elliptic"/>',
        '<size nconmax="200" njmax="1000"/>',
        '<visual><global offwidth="1024" offheight="768"/><headlight diffuse="0.8 0.8 0.8" ambient="0.28 0.28 0.28"/><map znear="0.005" zfar="10"/></visual>',
        '<default><geom condim="3" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" margin="0.0001"/></default>',
        '<asset><mesh name="bottle_hull" file="bottle_collision_hull.obj"/></asset>',
        '<worldbody><light pos="0.2 -0.4 0.8" dir="-0.2 0.4 -1"/>',
        '<geom name="fixture_bench" type="box" pos="0 0 -0.0225" size="0.3 0.3 0.0225" rgba="0.45 0.5 0.56 1"/>',
        f'<body name="bottle" pos="{vfmt(obj_T[:3,3])}" quat="{vfmt(quat(obj_T[:3,:3]))}"><freejoint name="bottle_free"/><geom name="bottle_geom" type="mesh" mesh="bottle_hull" mass="{MASS}" rgba="0.82 0.84 0.88 1"/></body>',
        '<body name="slide_x"><joint name="gripper_x" type="slide" axis="1 0 0" range="-0.2 0.2" damping="25" armature="0.01"/><inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>',
        '<body name="slide_z"><joint name="gripper_z" type="slide" axis="0 0 1" range="-0.1 0.15" damping="25" armature="0.01"/><inertial pos="0 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>',
        f'<body name="pad_frame" pos="{vfmt(pad_T[:3,3])}" quat="{vfmt(quat(pad_T[:3,:3]))}"><site name="pad_site" size="0.004" rgba="0.9 0.1 0.1 1"/>'
    ]
    colors = ("0.11 0.37 0.70 1", "0.22 0.58 0.36 1")
    for i, s in enumerate(specs):
        lo, hi = map(float, limits[i])
        chunks += [
            f'<body name="finger_{i}_body" pos="{vfmt(s["box"])}">',
            f'<joint name="finger_{i}" type="slide" axis="{vfmt(s["move"])}" range="{lo} {hi}" damping="8" armature="0.001"/>',
            f'<inertial pos="0 0 0" mass="0.05" diaginertia="{vfmt(box_inertia(s["half"]))}"/>',
            f'<geom name="pad_{i}_geom" type="box" size="{vfmt(s["half"])}" rgba="{colors[i]}"/>',
            '</body>'
        ]
    chunks += [
        '</body></body></body></worldbody>',
        '<actuator>',
        '<position name="drive_x" joint="gripper_x" kp="2500" ctrlrange="-0.2 0.2"/>',
        '<position name="drive_z" joint="gripper_z" kp="2500" ctrlrange="-0.1 0.15"/>',
        f'<position name="drive_finger_0" joint="finger_0" kp="1500" ctrlrange="{float(limits[0,0])} {float(limits[0,1])}"/>',
        f'<position name="drive_finger_1" joint="finger_1" kp="1500" ctrlrange="{float(limits[1,0])} {float(limits[1,1])}"/>',
        '</actuator></mujoco>'
    ]
    path.write_text("\n".join(chunks) + "\n")


def idof(model, kind, name):
    x = mujoco.mj_name2id(model, kind, name)
    if x < 0:
        raise ValueError(f"missing MuJoCo element {name}")
    return x


def contacts(model, data):
    forces, points = [0., 0.], [0, 0]
    bench_force = 0.
    geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)]
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {geom_names[c.geom1], geom_names[c.geom2]}
        if "bottle_geom" not in pair:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        fn = abs(float(force[0]))
        if fn <= FORCE_EPS:
            continue
        for j in (0, 1):
            if f"pad_{j}_geom" in pair:
                forces[j] += fn
                points[j] += 1
        if "fixture_bench" in pair:
            bench_force += fn
    return forces, bench_force, points


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometry", type=Path, default=HERE/"geometry_with_friction_cones.npz")
    ap.add_argument("--mesh", type=Path, default=HERE/"bottle_collision_hull.obj")
    ap.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    ap.add_argument("--reference-result", type=Path, default=HERE/"sapien_reference_result.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    with np.load(a.geometry, allow_pickle=False) as g:
        obj_T = g["world_object"][0].copy()
        object_pad = g["object_pad"].copy()
        q_contact = np.asarray(g["grip"][0], float).copy()
    mesh = trimesh.load(a.mesh, force="mesh", process=False)
    eigval,eigvec=np.linalg.eigh(np.cov(mesh.vertices.T))
    long_axis_local=eigvec[:,int(np.argmax(eigval))]
    obj_T[:3,3] = [0., 0., 0.0006-float((mesh.vertices @ obj_T[:3,:3].T)[:,2].min())]
    pad_T = obj_T @ object_pad
    specs = finger_geometry(a.urdf, PAD_FORWARD)
    limits = np.asarray([[s["lower"],s["upper"]] for s in specs], float)
    q_open = np.asarray([s["upper"] for s in specs], float)
    q_hold = np.maximum(q_contact-0.0006, 0.)
    model_path = a.out/"mujoco_model.xml"
    (a.out/"bottle_collision_hull.obj").write_bytes(a.mesh.read_bytes())
    make_xml(model_path,obj_T,pad_T,specs,limits)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model,data)
    joint_names = ("gripper_x","gripper_z","finger_0","finger_1")
    joints = {n:idof(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in joint_names}
    qadr = {n:int(model.jnt_qposadr[joints[n]]) for n in joint_names}
    acts = {n:idof(model,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in ("drive_x","drive_z","drive_finger_0","drive_finger_1")}
    bodies = {n:idof(model,mujoco.mjtObj.mjOBJ_BODY,n) for n in ("bottle","pad_frame","finger_0_body","finger_1_body")}
    data.qpos[qadr["finger_0"]],data.qpos[qadr["finger_1"]] = q_open
    data.ctrl[acts["drive_finger_0"]],data.ctrl[acts["drive_finger_1"]] = q_open
    mujoco.mj_forward(model,data)
    if abs(float(model.body_mass[bodies["bottle"]])-MASS)>1e-8:
        raise ValueError(f"compiled bottle mass is {model.body_mass[bodies['bottle']]}")
    renderer=writer=None
    camera=None
    render_error=None
    samples=[]
    if a.render:
        try:
            renderer=mujoco.Renderer(model,width=768,height=480)
            camera=mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            camera.lookat[:]=[0.06,0.,0.11]
            camera.distance=0.52
            camera.azimuth=145
            camera.elevation=-24
            writer=imageio.get_writer(a.out/"mujoco_transport.mp4",fps=30,codec="libx264",macro_block_size=8)
        except Exception as e:
            render_error=f"{type(e).__name__}: {e}"
            if renderer is not None: renderer.close()
            renderer=writer=None
    records=[]
    rel0=None
    obj_R0=None
    max_root=max_q=max_center=0.
    for step in range(STEPS):
        close=float(np.clip((step-40)/80.,0.,1.))
        qt=q_open*(1.-close)+q_hold*close
        dz=0.065*float(np.clip((step-170)/90.,0.,1.))
        dx=0.12*float(np.clip((step-260)/140.,0.,1.))
        data.ctrl[acts["drive_x"]]=dx
        data.ctrl[acts["drive_z"]]=dz
        data.ctrl[acts["drive_finger_0"]],data.ctrl[acts["drive_finger_1"]]=qt
        if step >= 120:
            # Divide a 3x vertical load margin between the two pads.
            hold_force = 3 * MASS * abs(model.opt.gravity[2]) / (2 * FRICTION)
            for i in range(2):
                joint = joints[f"finger_{i}"]
                data.ctrl[acts[f"drive_finger_{i}"]] = data.qpos[qadr[f"finger_{i}"]]
                data.qfrc_applied[model.jnt_dofadr[joint]] = -hold_force
        mujoco.mj_step(model,data)
        mujoco.mj_forward(model,data)
        bottle_T=mj_pose(model,data,bodies["bottle"])
        pad_actual=mj_pose(model,data,bodies["pad_frame"])
        pad_target=pad_T.copy()
        pad_target[:3,3]+=[dx,0.,dz]
        rel=np.linalg.solve(pad_actual,bottle_T)
        if step==169:
            rel0=rel.copy()
            obj_R0=bottle_T[:3,:3].copy()
        slip=float(np.linalg.norm(rel[:3,3]-rel0[:3,3])) if rel0 is not None else 0.
        if obj_R0 is not None:
            delta_R=obj_R0.T@bottle_T[:3,:3]
            rot=float(np.degrees(Rotation.from_matrix(delta_R).magnitude()))
            spin,tilt=twist_tilt(delta_R,long_axis_local)
        else:
            rot=spin=tilt=0.
        forces,bench,points=contacts(model,data)
        qa=np.asarray([data.qpos[qadr["finger_0"]],data.qpos[qadr["finger_1"]]])
        centers=np.asarray([data.xpos[bodies["finger_0_body"]],data.xpos[bodies["finger_1_body"]]])
        expected=np.asarray([pad_target[:3,3]+pad_target[:3,:3]@(np.asarray(s["box"])+qt[i]*np.asarray(s["move"])) for i,s in enumerate(specs)])
        root_err=float(np.linalg.norm(pad_actual[:3,3]-pad_target[:3,3]))
        qerr=float(np.max(np.abs(qa-qt)))
        cerr=float(np.max(np.linalg.norm(centers-expected,axis=1)))
        max_root,max_q,max_center=max(max_root,root_err),max(max_q,qerr),max(max_center,cerr)
        record={"step":step,"time_s":float(data.time),"phase":"close" if step<170 else "lift" if step<260 else "carry",
          "commanded_pad_translation_m":[dx,0.,dz],"actual_pad_translation_m":(pad_actual[:3,3]-pad_T[:3,3]).tolist(),
          "pad_root_position_error_mm":root_err*1000.,"finger_target_q_m":qt.tolist(),"finger_actual_q_m":qa.tolist(),
          "finger_q_error_mm":((qa-qt)*1000.).tolist(),"finger_centers_world_m":centers.tolist(),
          "finger_center_tracking_error_mm":(np.linalg.norm(centers-expected,axis=1)*1000.).tolist(),
          "bottle_world_pose":bottle_T.tolist(),"bottle_center_m":bottle_T[:3,3].tolist(),
          "pad_contact_normal_force_N":forces,"pad_contact_points":points,"bench_contact_normal_force_N":bench,
          "bilateral_contact":bool(min(forces)>FORCE_EPS),"bench_contact":bool(bench>FORCE_EPS),
          "relative_shift_m":slip,"relative_rotation_deg":rot,"relative_rotation_long_axis_spin_deg":spin,
          "relative_rotation_tilt_deg":tilt}
        records.append(record)
        if writer is not None and (step%8==0 or step in (168,264,448)):
            renderer.update_scene(data,camera=camera)
            rgb=renderer.render()
            cv2.rectangle(rgb,(0,0),(768,36),(28,30,34),-1)
            cv2.putText(rgb,f"MuJoCo R1 pad geometry | {record['phase'].upper()} | t={step*DT:.2f}s",(13,24),cv2.FONT_HERSHEY_SIMPLEX,.59,(240,240,245),1,cv2.LINE_AA)
            writer.append_data(rgb)
            if step in (0,168,264,448): samples.append(rgb.copy())
    if writer is not None: writer.close()
    if renderer is not None: renderer.close()
    active=records[180:440]
    initial,tail=records[169],records[-1]
    motion=(np.asarray(tail["bottle_center_m"])-np.asarray(initial["bottle_center_m"])).tolist()
    max_slip=max(r["relative_shift_m"] for r in records[169:])*1000.
    rotation_rows=records[169:]
    max_rot_row=max(rotation_rows,key=lambda r:r["relative_rotation_deg"])
    max_rot=max(r["relative_rotation_deg"] for r in rotation_rows)
    max_spin=max(r["relative_rotation_long_axis_spin_deg"] for r in rotation_rows)
    max_tilt=max(r["relative_rotation_tilt_deg"] for r in rotation_rows)
    bilateral=sum(r["bilateral_contact"] for r in active)
    padsteps=[sum(r["pad_contact_normal_force_N"][i]>FORCE_EPS for r in active) for i in (0,1)]
    report={"scope":"MuJoCo dynamic free-bottle fixture with actual R1 URDF finger boxes and actuated simplified pad slides; no whole-body R1 dynamics or rack support.",
      "engine":"MuJoCo "+mujoco.__version__,"solver":"Newton / implicitfast / elliptic friction cone / 100 iterations / 1e-9 tolerance",
      "actuation":"position actuators on world x/z pad slides and URDF-axis finger slides; actual body transforms and tracking error recorded",
      "bottle_joint":"freejoint; bottle is not welded to gripper","mass_kg":MASS,"compiled_bottle_mass_kg":float(model.body_mass[bodies["bottle"]]),
      "timestep_s":DT,"gravity_m_s2":[0.,0.,-9.81],"friction_coefficient":FRICTION,"steps":STEPS,
      "commanded_lift_m":0.065,"commanded_carry_m":0.12,"tested_steps_after_lift_begins":len(active),
      "bilateral_contact_steps_after_lift_begins":bilateral,"pad_contact_steps_after_lift_begins":padsteps,
      "bench_contact_steps_after_lift_begins":sum(r["bench_contact"] for r in active),"last_bench_contact":bool(tail["bench_contact"]),
      "actual_final_object_motion_m_from_step169":motion,"maximum_object_to_actual_pad_translation_drift_mm":max_slip,
      "maximum_object_to_actual_pad_rotation_drift_deg":max_rot,
      "rotation_peak_step":max_rot_row["step"],"maximum_long_axis_twist_deg":max_spin,
      "maximum_tilt_swing_deg":max_tilt,"final_relative_rotation_deg":tail["relative_rotation_deg"],
      "final_long_axis_twist_deg":tail["relative_rotation_long_axis_spin_deg"],
      "final_tilt_swing_deg":tail["relative_rotation_tilt_deg"],"bottle_long_axis_local":long_axis_local.tolist(),
      "maximum_pad_root_tracking_error_mm":max_root*1000.,"maximum_finger_joint_tracking_error_mm":max_q*1000.,"maximum_finger_box_center_tracking_error_mm":max_center*1000.,
      "retained_in_fixture_same_reference_criteria":bool(not tail["bench_contact"] and max_slip<=5. and bilateral>=len(active)*0.9),
      "render_status":"written" if writer is not None else ("not_requested" if not a.render else f"unavailable: {render_error}"),
      "render_video":str((a.out/"mujoco_transport.mp4").resolve()) if writer is not None else None,
      "render_contact_sheet":str((a.out/"mujoco_contact_sheet.jpg").resolve()) if writer is not None and len(samples)==4 else None,
      "mjcf_model":str(model_path.resolve()),"geometry_sha256":hashlib.sha256(a.geometry.read_bytes()).hexdigest(),
      "collision_hull_sha256":hashlib.sha256(a.mesh.read_bytes()).hexdigest(),"r1_urdf_sha256":hashlib.sha256(a.urdf.read_bytes()).hexdigest()}
    if a.reference_result.is_file():
        ref=json.loads(a.reference_result.read_text())
        report["sapien_reference"]={"result_path":str(a.reference_result.resolve()),
          "bilateral_steps_after_lift_begins":ref["bilateral_steps_after_lift_begins"],
          "actual_final_motion_m":ref["actual_final_motion_m"],"maximum_relative_translation_mm":ref["maximum_rel_translation_mm"],
          "retained_in_fixture":ref["retained_in_fixture"]}
    if writer is not None and len(samples)==4:
        panel=np.vstack([np.hstack(samples[:2]),np.hstack(samples[2:])])
        cv2.imwrite(str(a.out/"mujoco_contact_sheet.jpg"),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
    (a.out/"trace.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    (a.out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__": main()
