#!/usr/bin/env python3
import csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
RUN=ROOT/"examples/456483158-mobile-grasp/runs/f75-source-ab-20261117/candidates/B_source_local"
OUT=ROOT/"examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117"
OUT.mkdir(parents=True,exist_ok=True)
with np.load(RUN/"refined_replay/exec_trace.npz") as z:
    source=z["source_frames"].copy()
    cmd=z["command_frames"].copy()
    actual_pad=z["actual_pad"].copy()
    target_pad=z["target_pad"].copy()
    actual_obj=z["actual_object"].copy()
    target_obj=z["target_object"].copy()
    impulses=z["contact_impulses"].copy()
    columns=[str(x) for x in z["contact_columns"]]
    bilateral=z["bilateral"].copy()
    substeps=z["physics_substeps"].copy()
    q=z["q_actual"].copy()
    fingers=z["finger_joint_indices"].copy()
    finger_targets=z["finger_joint_targets"].copy()
with open(RUN/"refined_replay/physics_frames.csv") as f:
    physics=list(csv.DictReader(f))
# Relative object transform in the measured pad frame.
relative=np.linalg.inv(actual_pad)@actual_obj
def rel_delta(ref, seq):
    change=np.linalg.inv(ref)@seq
    translation=np.linalg.norm(change[:,:3,3],axis=1)*1000.0
    rotation=np.degrees(Rotation.from_matrix(change[:,:3,:3]).magnitude())
    return translation,rotation
contact_first=int(np.flatnonzero(bilateral>0)[0])
refs={"first_bilateral_F72":relative[contact_first],"first_confirmed_carried_F82":relative[82]}
metrics={}
for name,ref in refs.items():
    tr,rot=rel_delta(ref,relative)
    metrics[name]={}
    for threshold in (2.,5.,10.):
        condition=tr>=threshold
        # First run of three consecutive output rows beyond threshold.
        onset=None
        for i in range(72,136-2):
            if np.all(condition[i:i+3]):
                onset=i
                break
        metrics[name][f"first_3_consecutive_translation_drift_ge_{threshold:g}mm"]=onset
    for threshold in (2.,5.,10.,15.):
        condition=rot>=threshold
        onset=None
        for i in range(72,136-2):
            if np.all(condition[i:i+3]):
                onset=i
                break
        metrics[name][f"first_3_consecutive_rotation_drift_ge_{threshold:g}deg"]=onset
    metrics[name]["max_translation_drift_F90_F134_mm"]=float(tr[90:135].max())
    metrics[name]["max_rotation_drift_F90_F134_deg"]=float(rot[90:135].max())

# Framewise trace from the first contact through initial contact loss.
out=OUT/"b-f90-135-diagnostic.csv"
with open(out,"w",newline="") as f:
    fields=["source_frame","command_frame","bilateral_substeps","left_finger_impulse_Ns",
        "right_finger_impulse_Ns","left_finger_mean_force_N","right_finger_mean_force_N",
        "left_actual_joint_mm","right_actual_joint_mm","actual_total_opening_mm",
        "left_target_joint_mm","right_target_joint_mm","target_total_opening_mm",
        "relative_drift_from_F72_mm","relative_rotation_from_F72_deg",
        "relative_drift_from_F82_mm","relative_rotation_from_F82_deg",
        "actual_pad_vs_target_mm","actual_box_vs_frozen_box_path_mm","box_bottom_z_m",
        "table_impulse_Ns","ground_impulse_Ns"]
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    d72,r72=rel_delta(relative[72],relative)
    d82,r82=rel_delta(relative[82],relative)
    j=q[:,fingers]*1000.0
    jt=finger_targets*1000.0
    for i in range(68,141):
        p=physics[i]
        idx={n:k for k,n in enumerate(columns)}
        left=float(impulses[i,idx["right_gripper_finger_link1"]])
        right=float(impulses[i,idx["right_gripper_finger_link2"]])
        dt=float(substeps[i])*.004
        poserr=float(np.linalg.norm(actual_pad[i,:3,3]-target_pad[i,:3,3])*1000)
        boxerr=float(np.linalg.norm(actual_obj[i,:3,3]-target_obj[i,:3,3])*1000)
        w.writerow({
            "source_frame":int(source[i]),"command_frame":int(cmd[i]),
            "bilateral_substeps":int(bilateral[i]),"left_finger_impulse_Ns":left,
            "right_finger_impulse_Ns":right,"left_finger_mean_force_N":left/dt if dt else 0,
            "right_finger_mean_force_N":right/dt if dt else 0,
            "left_actual_joint_mm":j[i,0],"right_actual_joint_mm":j[i,1],
            "actual_total_opening_mm":float(j[i].sum()),
            "left_target_joint_mm":jt[i,0],"right_target_joint_mm":jt[i,1],
            "target_total_opening_mm":float(jt[i].sum()),
            "relative_drift_from_F72_mm":float(d72[i]),
            "relative_rotation_from_F72_deg":float(r72[i]),
            "relative_drift_from_F82_mm":float(d82[i]),
            "relative_rotation_from_F82_deg":float(r82[i]),
            "actual_pad_vs_target_mm":poserr,
            "actual_box_vs_frozen_box_path_mm":boxerr,
            "box_bottom_z_m":float(p["case_bottom_z_m"]),
            "table_impulse_Ns":float(p["table_impulse_ns"]),
            "ground_impulse_Ns":float(p["ground_impulse_ns"])
        })
summary={
    "run":str(RUN),
    "trace_sha256":"05c36ce04fe03070912acd4c16189d73544d20dda5e51ec7478bfdbc7c4a54f3",
    "physics_dt_s":0.004,
    "nominal_output_fps":30,
    "contact_impulse_to_force_definition":"mean finger force = per-output-row accumulated contact impulse / (physics_substeps * 0.004 seconds)",
    "actual_opening_definition":"q_actual at finger_joint_indices converted from metres to mm; reports per-finger joint travel and their sum, not a mesh-measured aperture",
    "relative_transform_definition":"inv(actual_pad) @ actual_box; drift uses inv(relative_at_reference) @ relative_at_frame",
    "sustained_drift_definition":"first three consecutive output rows meeting the stated translation or rotation threshold",
    "first_bilateral_frame":contact_first,
    "first_lift_with_bilateral_frame":74,
    "first_bilateral_loss_frame":135,
    "relative_transform_thresholds":metrics,
    "fingertip_impulses_F90_F134_total_Ns":[float(impulses[90:135,columns.index("right_gripper_finger_link1")].sum()),float(impulses[90:135,columns.index("right_gripper_finger_link2")].sum())],
    "fingertip_impulses_F135_F149_total_Ns":[float(impulses[135:150,columns.index("right_gripper_finger_link1")].sum()),float(impulses[135:150,columns.index("right_gripper_finger_link2")].sum())],
    "diagnostic_csv":str(out)
}
(OUT/"b-f90-135-diagnostic.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
print("frame sample")
with open(out) as f:
    rows=list(csv.DictReader(f))
for fnum in [72,74,82,90,91,100,110,120,130,131,132,133,134,135]:
    row=next(r for r in rows if int(r["source_frame"])==fnum)
    print(fnum,{k:row[k] for k in ("bilateral_substeps","left_finger_mean_force_N","right_finger_mean_force_N","actual_total_opening_mm","relative_drift_from_F82_mm","relative_rotation_from_F82_deg","actual_box_vs_frozen_box_path_mm","box_bottom_z_m")})
