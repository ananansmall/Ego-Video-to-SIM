from pathlib import Path
import csv,json
import numpy as np
run=Path("examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117")
out=run/"candidate_3x_geometry_prefixexact_parent"
phys=out/"physics"
data=np.load(phys/"exec_trace.npz")
base=np.load(run/"candidate_3x_rate_parent/physics/exec_trace.npz")
time=data["source_time_frames"]; dt=float(data["dt"])
steps=data["physics_substeps"]
q=data["q_actual"][:,data["finger_joint_indices"]]
jaw=data["finger_joint_targets"]
chair=data["chair_vertical_impulse"]
before=time<=180
fields=["actual_pad","actual_object","base_se2","q_actual","contact_impulses","bilateral","physics_substeps","finger_joint_targets"]
exact={k:bool(np.array_equal(data[k][before],base[k][before])) for k in fields}
assert all(exact.values()),exact
with (phys/"physics_frames.csv").open() as f:
 rows=list(csv.DictReader(f))
furniture=np.array([int(float(r["robot_furniture_substeps"])) for r in rows])
limit=.5*.08*9.81*dt*steps
bilateral=data["bilateral"]
supports=chair>=limit
valid=supports&(bilateral>0)&(furniture==0)
idx_support=int(np.flatnonzero(supports)[0]); idx_bi=int(np.flatnonzero(bilateral>0)[-1])
chair_only=data["chair_only"]==steps
first_tail=next((k for k in range(len(time)) if chair_only[k:].all()),len(time))
end_s=float(steps[first_tail:].sum()*dt)
stable=(time>=time[first_tail]) if first_tail<len(time) else np.zeros_like(time,dtype=bool)
gate=json.loads((phys/"verdict.json").read_text())
report=dict(source_prefix_start_and_end=[float(time[0]),float(time[before][-1])],same_physical_prefix_fields=exact,
            last_bilateral_f=float(time[idx_bi]),last_bilateral_sim_time_s=float(data["sim_time_s"][idx_bi]),
            first_chair_load_f=float(time[idx_support]),first_chair_load_sim_time_s=float(data["sim_time_s"][idx_support]),
            first_chair_load_ns=float(chair[idx_support]),first_chair_load_gate_ns=float(limit[idx_support]),
            simultaneous_load_and_bilateral_rows=int((supports&(bilateral>0)).sum()),
            valid_release_rows=int(valid.sum()),uninterrupted_chair_only_tail_s=end_s,
            independent_support_tail_final_xy_drift_mm=float(np.linalg.norm(data["actual_object"][stable,:2,3]-data["actual_object"][-1,:2,3],axis=1).max(initial=0)*1e3),
            final_place_xy_error_mm=gate["final_place_xy_error_mm"],measured_open_f=gate["source_time_events"]["measured_open_source_frame"],
            release_authorized_f=gate["source_time_events"]["release_authorized_source_frame"],
            first_contact_to_final_finger_target_sum_mm=[float(jaw[idx_support].sum()*1e3),float(jaw[-1].sum()*1e3)],
            last_bilateral_and_touched_finger_actual_sum_mm=[float(q[idx_bi].sum()*1e3),float(q[idx_support].sum()*1e3)])
with (out/"seat_gate_frames.csv").open("w",newline="") as f:
 writer=csv.writer(f)
 writer.writerow(["original_source_f","replay_frame","sim_time_s","bilateral_substeps","total_substeps","furniture_contact_substeps",
                   "chair_vertical_impulse_ns","support_gate_ns","actual_opening_joint_sum_mm","command_opening_joint_sum_mm","release_gate_frame","chair_only_substeps"])
 for i in np.flatnonzero((time>=220)&(time<=240)):
  writer.writerow([time[i],i,data["sim_time_s"][i],int(bilateral[i]),int(steps[i]),int(furniture[i]),
                   chair[i],limit[i],q[i].sum()*1e3,jaw[i].sum()*1e3,int(valid[i]),data["chair_only"][i]])
(out/"seat_gate_audit.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))

