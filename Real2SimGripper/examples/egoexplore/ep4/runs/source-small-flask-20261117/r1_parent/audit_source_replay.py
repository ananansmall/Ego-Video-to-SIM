"""Write original-frame metrics and real contact/gate evidence for the source flask replay."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
p=Path(sys.argv[1])
out=Path(sys.argv[2])
a=np.load(out/"multicontact_trace.npz")
s=np.load(p/"paired_targets.npz")
manifest=json.loads((p/"source_pair_manifest.json").read_text())
geom=json.loads((p/"geometry.json").read_text())
raw=np.load(p.parents[1]/"tracking/source_right_wrist_ras_metric.npz")
f=a["source_frames"]
assert np.array_equal(f,s["src_frames"])
pose_error=lambda A,B:(np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=1)*1000,
 np.degrees(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude()))
pos,ang=pose_error(a["actual_pad"],s["T_world_pad"])
op,oa=pose_error(a["actual_object"],s["T_world_object"])
frame_to_raw={int(k):i for i,k in enumerate(raw["source_frames"]) if raw["valid"][i] and not raw["filled"][i]}
raw_pos=np.full(len(f),np.nan);raw_deg=raw_pos.copy()
for i,k in enumerate(f):
    j=frame_to_raw.get(int(k))
    if j is not None:
        raw_pos[i],raw_deg[i]=(float(v[0]) for v in pose_error(a["actual_pad"][i:i+1],raw["T_world_pad_retarget"][j:j+1]))
count=a["physics_substeps"]
object_position=a["actual_object"][:,:3,3]
V=trimesh.load(p/"small_flask_support_collider.obj",force="mesh",process=False).vertices
desk=next(iter(geom["supports"].values()))["center"][2]
gap=object_position[:,2]+np.min(np.einsum("vj,nj->nv",V,a["actual_object"][:,2,:3]),axis=1)-desk
loads=a["support_impulse_by_name"][0]
with (out/"per_frame_trace.csv").open("w",newline="") as buf:
    wr=csv.writer(buf)
    wr.writerow(["source_frame","sim_time_s","source_wrist_observed","tgt_pad_position_mm","tgt_pad_angle_deg",
      "raw_source_pad_position_mm","raw_source_pad_angle_deg","ref_object_position_mm","ref_object_angle_deg",
      "object_bottom_gap_mm","bilateral_substeps","total_substeps","bench_load_ns","held_bench_load_ns",
      "bench_only_substeps","authorized_release","measured_opening","withdrawal_clear","robot_bench_substeps"])
    for i,j in enumerate(f):
        wr.writerow([int(j),a["sim_time_s"][i],int(np.isfinite(raw_pos[i])),pos[i],ang[i],
           raw_pos[i],raw_deg[i],op[i],oa[i],gap[i]*1000,a["bilateral_substeps"][i],count[i],
           loads[i],a["held_support_impulse"][i],a["support_only_substeps"][i],
           int(a["authorized_release"][i]),int(a["measured_opening"][i]),int(a["withdrawal_clear"][i]),a["support_collision_substeps"][i]])
bilat_lift=(a["bilateral_substeps"]>0)&(gap>.008)&(loads<1e-5)
v=json.loads((out/"verdict.json").read_text())
v.update(pad_vs_command_p95_mm=float(np.quantile(pos,.95)),pad_vs_command_p95_deg=float(np.quantile(ang,.95)),
     pad_vs_observed_source_p95_mm=float(np.nanquantile(raw_pos,.95)),pad_vs_observed_source_p95_deg=float(np.nanquantile(raw_deg,.95)),
     raw_wrist_obs_rows=int(np.isfinite(raw_pos).sum()),object_vs_inferred_ref_p95_mm=float(np.quantile(op,.95)),
     held_above_bench_rows=int(bilat_lift.sum()),first_held_above_bench_source_f=int(f[bilat_lift][0]) if bilat_lift.any() else None,
     maximum_held_lift_mm=float(np.max(gap[bilat_lift])*1000) if bilat_lift.any() else None,
     final_xy_error_to_observed_release_anchor_mm=float(np.linalg.norm(object_position[-1,:2]-s["T_world_object"][-1,:2,3])*1000),
     independent_bench_tail_all_substeps=bool(np.all(a["support_only_substeps"][-15:]==count[-15:])),source_manifest=manifest)
(out/"physical_source_report.json").write_text(json.dumps(v,indent=2)+"\n")
print(json.dumps(v,indent=2))

