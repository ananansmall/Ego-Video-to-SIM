import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

root=Path("examples/r1_multicontact/runs/wbc-20261117")
old=Path("examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent")
tar=np.load(old/"source_pair/paired_targets.npz")
new=np.load(root/"ep4_reference3/physics/multicontact_trace.npz")
idx=new["arm_joint_indices"]
# Active planar joints were inserted before the native 20 joints in this scene.
poses=[("old", old/"physics"), ("continuity_w3", root/"ep4_reference3/physics"), ("continuity_w075", root/"ep4_reference075/physics"), ("pchip_ablation", root/"ep4_final/physics"), ("orientation10_ablation", root/"ep4_pose_ori10/physics"), ("continuity_w3_one_third", root/"ep4_one_third/physics"), ("orientation10_one_third", root/"ep4_pose_ori10_one_third/physics")]
mesh=trimesh.load(old/"source_pair/small_flask_support_collider.obj",force="mesh",process=False)
bench_z=next(iter(json.loads((old/"source_pair/geometry.json").read_text())["supports"].values()))["center"][2]
summ={}
for name,p in poses:
 a=np.load(p/"multicontact_trace.npz");t=a["sim_time_s"];dt=np.diff(t); tmid=(t[:-1]+t[1:])*.5
 pe=np.linalg.norm(a["actual_pad"][:,:3,3]-tar["T_world_pad"][:,:3,3],axis=1)*1000
 ang=np.degrees(Rotation.from_matrix(a["actual_pad"][:,:3,:3]@tar["T_world_pad"][:,:3,:3].transpose(0,2,1)).magnitude())
 base=a["base_se2"] if "base_se2" in a else a["q_actual"][:,:3]
 arm=a["q_actual"][:,idx[:6]]
 do=np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1)
 w=Rotation.from_matrix(a["actual_pad"][1:,:3,:3]@a["actual_pad"][:-1,:3,:3].transpose(0,2,1)).as_rotvec()/dt[:,None]
 av=np.diff(w,axis=0)/np.diff(tmid)[:,None]
 qv=np.diff(arm,axis=0)/dt[:,None];qa=np.diff(qv,axis=0)/np.diff(tmid)[:,None];ta=(tmid[1:]+tmid[:-1])*.5
 qj=np.diff(qa,axis=0)/np.diff(ta)[:,None]
 object_z=a["actual_object"][:,2,3]; bench=a["support_impulse_by_name"].sum(axis=0)>1e-5
 bottom=object_z+np.einsum("vj,nj->nv",mesh.vertices,a["actual_object"][:,2,:3]).min(axis=1)
 carried=(a["bilateral_substeps"]>0)&(bottom-bench_z>.008)&~bench
 last=object_z[-1]-object_z[0]
 P=lambda v,q=.95:round(float(np.quantile(v,q)),4)
 d=dict(pad_position_p95_mm=P(pe),pad_angle_p95_deg=P(ang),
        base_travel_m=round(float(do.sum()),4),base_peak_step_mm=P(do*1000,1),
        wrist_angular_accel_p95_deg_s2=P(np.degrees(np.linalg.norm(av,axis=1))),
        right_max_actual_joint_step_deg=P(np.degrees(np.abs(np.diff(arm,axis=0))),1),
        right_joint_jerk_p95_deg_s3=P(np.degrees(np.abs(qj))),
        right_gripper_both_rows=int((a["bilateral_substeps"]>0).sum()),
        carried_rows=int(carried.sum()),max_held_lift_mm=P((bottom[carried]-bench_z)*1000,1) if carried.any() else 0.,
        first_held_frame=int(a["source_frames"][carried][0]) if carried.any() else None,
        final_bottom_above_bench_mm=round(float((bottom[-1]-bench_z)*1000),4),tail_supported_rows=int(bench[-15:].sum()),
        release_events=a["release_event_indices"].tolist())
 if name.startswith("continuity_w3"):
  with (p/"wbc_frames.csv").open("w", newline="") as f:
   out=csv.writer(f)
   out.writerow(["source_frame","sim_time_s","actual_vs_command_position_mm","actual_vs_command_angle_deg","base_x_m","base_y_m","base_yaw_rad","max_right_joint_step_deg","flask_bottom_above_support_mm","simultaneous_finger_steps","support_load","held_clear_of_support","release_authorized"])
   right_step=np.r_[0.,np.abs(np.rad2deg(np.diff(arm,axis=0))).max(axis=1)]
   released=np.isin(np.arange(len(t)),a["release_event_indices"])
   out.writerows(zip(a["source_frames"],t,pe,ang,*base.T,right_step,(bottom-bench_z)*1000,a["bilateral_substeps"],bench,carried,released))
 if "plan_position_error_mm" in a:
  d.update(plan_position_p95_mm=P(a["plan_position_error_mm"]),
           plan_angle_p95_deg=P(a["plan_orientation_error_deg"]),
           joint_follow_p95_deg=P(np.rad2deg(np.max(np.abs(a["q_actual"][:,idx]-a["arm_joint_targets"]),axis=1))))
 summ[name]=d
(root/"ep4_wbc_ab.json").write_text(json.dumps(summ,indent=2)+"\n")
print(json.dumps(summ,indent=2))
