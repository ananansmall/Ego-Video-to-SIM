from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
runs=Path("examples/456483158-mobile-grasp/runs")
out=runs/"b-grasp-slow-carry-20261117"
files={"B":runs/"f75-source-ab-20261117"/"candidates"/"B_source_local"/"refined_replay"/"exec_trace.npz",
       "half":out/"candidate_2x"/"physics"/"exec_trace.npz",
       "third":out/"candidate_3x_rate_parent"/"physics"/"exec_trace.npz"}
B=np.load(files["B"])
def time(z):
 return z["source_time_frames"] if "source_time_frames" in z else z["source_frames"]
def rms_angle(A,B):
 return np.degrees(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose((0,2,1))).magnitude())
def values(z):
 src=time(z)
 mask=(src>=90)&(src<=120)
 T=z["actual_pad"][mask]
 clock=np.cumsum(z["physics_substeps"])*float(z["dt"])
 t=clock[mask]; dt=np.diff(t); tmid=(t[1:]+t[:-1])/2
 v=np.diff(T[:,:3,3],axis=0)/dt[:,None]
 w=Rotation.from_matrix(T[1:,:3,:3]@T[:-1,:3,:3].transpose((0,2,1))).as_rotvec()/dt[:,None]
 p95=lambda v: float(np.quantile(np.linalg.norm(v,axis=1),.95))
 prefix={k:bool(np.array_equal(z[k][:82],B[k][:82],equal_nan=True)) if z[k].dtype.kind in "fc" else bool(np.array_equal(z[k][:82],B[k][:82])) for k in B
         if k not in ("command_frames",) and k in z and B[k].ndim and B[k].shape[0]==len(B["source_frames"]) and z[k].shape[0]==len(src)}
 rel=np.linalg.solve(z["actual_pad"],z["actual_object"])
 L=np.linalg.solve(B["actual_pad"][82],B["actual_object"][82])
 compare_src={}
 for f in [82,124,129,135,180,208,220,299]:
  i=int(np.argmin(abs(src-f)))
  assert abs(src[i]-f)<1e-7
  compare_src[f]=dict(relative_position_drift_mm=float(np.linalg.norm(rel[i,:3,3]-L[:3,3])*1e3),
                     relative_angle_drift_deg=float(rms_angle(rel[i:i+1],L[None])[0]),
                     bilateral_substeps=int(z["bilateral"][i]),
                     physics_substeps=int(z["physics_substeps"][i]),
                     chair_vertical_impulse_ns=float(z["chair_vertical_impulse"][i]))
 carry=(src>=90)&(src<=210)
 drift=np.linalg.norm(rel[carry,:3,3]-L[:3,3],axis=1)*1e3
 yaw_drift=rms_angle(rel[carry],np.repeat(L[None],int(carry.sum()),axis=0))
 carry_slip=dict(n=int(carry.sum()),p95_mm=float(np.quantile(drift,.95)),max_mm=float(np.max(drift)),
                 p95_deg=float(np.quantile(yaw_drift,.95)),max_deg=float(np.max(yaw_drift)),
                 both_fingers_all_substeps_rows=int((z["bilateral"][carry]==z["physics_substeps"][carry]).sum()))
 return dict(carry_F90_F210=carry_slip,rows=int(mask.sum()),duration_s=float(t[-1]-t[0]),linear_speed_p95_m_s=p95(v),
   linear_acceleration_p95_m_s2=p95(np.diff(v,axis=0)/np.diff(tmid)[:,None]),
   angular_speed_p95_deg_s=float(np.degrees(p95(w))),
   angular_acceleration_p95_deg_s2=float(np.degrees(p95(np.diff(w,axis=0)/np.diff(tmid)[:,None]))),
   prefix_fields_exact=prefix,compare_source_frames=compare_src)
results={label:values(np.load(p)) for label,p in files.items()}
def exact_pad(label):
 p=files[label].parents[1]/"package"/"paired_targets.npz"
 with np.load(p) as z:
  st=z["source_time_frames"]; rows=np.searchsorted(st,np.arange(300.))
  assert np.allclose(st[rows],np.arange(300.))
  return z["T_world_pad"][rows]
half=exact_pad("half"); third=exact_pad("third")
results["half_vs_third_same_source_command_max_abs"]=float(np.max(np.abs(half-third)))
assert results["half_vs_third_same_source_command_max_abs"]<1e-8
assert all(results["half"]["prefix_fields_exact"].values())
assert all(results["third"]["prefix_fields_exact"].values())
results["source_F90_120_motion_scope"]="Derivatives of measured pad path in world coordinates using actual physics time between output rows. These are not 250 Hz acceleration samples."
results["scope"]="B differs from fixed-hold commanded path; half and third use equal exact-source pair targets and each recomputes full-body IK on its own timeline."
(out/"rate_comparison.json").write_text(json.dumps(results,indent=2)+"\n")
for label in ("B","half","third"):
  a=results[label];print(label,{k:round(v,4) for k,v in a.items() if isinstance(v,(int,float))},a["compare_source_frames"][208])
print("target common-frame equality",results["half_vs_third_same_source_command_max_abs"])

