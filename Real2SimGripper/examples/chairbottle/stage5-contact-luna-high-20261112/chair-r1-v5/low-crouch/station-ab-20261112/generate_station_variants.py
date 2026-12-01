import json,hashlib
from pathlib import Path
import numpy as np
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch")
base=root/"mobile-plan-paircorr3/package/paired_targets.npz"
manifest0=root/"mobile_leg_manifest_paircorr3.json"
outroot=root/"station-ab-20261112";outroot.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def smooth(u):
 u=np.clip(np.asarray(u,float),0,1);return u*u*u*(10+u*(-15+6*u))
def pulse(frames,start,full,hold_end,end):
 w=np.zeros(len(frames))
 a=(frames>=start)&(frames<=full);w[a]=smooth((frames[a]-start)/(full-start))
 b=(frames>full)&(frames<=hold_end);w[b]=1.
 c=(frames>hold_end)&(frames<=end);w[c]=1.-smooth((frames[c]-hold_end)/(end-hold_end))
 return w
variants={
 "A_localx_plus":{"approach_xy_m":[.015,0.],"seat_xy_m":[.015,0.],"yaw_deg":3.},
 "B_localx_minus":{"approach_xy_m":[-.015,0.],"seat_xy_m":[-.015,0.],"yaw_deg":-3.},
 "C_cross_axis":{"approach_xy_m":[0.,.015],"seat_xy_m":[-.015,0.],"yaw_deg":3.},
}
with np.load(base,allow_pickle=False) as z:original={k:z[k].copy() for k in z.files}
frames=original["src_frames"]; route0=original["base_reference_se2"]
m0=json.loads(manifest0.read_text())
summary={"baseline_target_sha256":sha(base),"baseline_package_sha256":json.loads((root/"mobile-plan-paircorr3/ik/ik_metrics.json").read_text())["package_sha256"],"variants":{}}
for name,cfg in variants.items():
 data={k:v.copy() for k,v in original.items()};route=data["base_reference_se2"]
 wa=pulse(frames,216,222,228,255);ws=pulse(frames,535,560,576,591)
 theta=np.pi/2+route0[:,2]
 ca,sa=np.cos(theta),np.sin(theta)
 for w,offset in ((wa,np.asarray(cfg["approach_xy_m"],float)),(ws,np.asarray(cfg["seat_xy_m"],float))):
  dx=ca*offset[0]-sa*offset[1];dy=sa*offset[0]+ca*offset[1]
  route[:,:2]+=w[:,None]*np.c_[dx,dy]
  route[:,2]+=w*np.deg2rad(cfg["yaw_deg"])
 steps=np.abs(np.diff(route[:,:2],axis=0));max_axis=float(steps.max())
 if max_axis>0.025/np.sqrt(2)+1e-9:raise ValueError(f"{name}: route step {max_axis:.6f} exceeds 17.68 mm/frame")
 vdir=outroot/name;vdir.mkdir(exist_ok=True)
 npz=vdir/"paired_targets.npz";np.savez_compressed(npz,**data)
 for k in original:
  if k=="base_reference_se2":continue
  if not np.array_equal(data[k],original[k]):raise ValueError(f"{name}: unexpected target change {k}")
 manifest=dict(m0);manifest["targets_npz"]=str(npz);manifest["targets_sha256"]=sha(npz)
 (vdir/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
 record={"station_offsets":cfg,"target_sha256":sha(npz),"max_base_reference_axis_step_mm":1000*max_axis,
  "max_xy_offset_m":float(np.linalg.norm(np.c_[route[:,0]-route0[:,0],route[:,1]-route0[:,1]],axis=1).max()),
  "max_yaw_offset_deg":float(np.degrees(np.max(np.abs(route[:,2]-route0[:,2])))),
  "unchanged_target_arrays":[k for k in original if k!="base_reference_se2"],
  "plan_command":f"bash examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/run_v5_mobile_leg.sh prepare {vdir}/manifest.json {vdir}/run"}
 (vdir/"variant.json").write_text(json.dumps(record,indent=2)+"\n")
 summary["variants"][name]=record
print(json.dumps(summary,indent=2))
(outroot/"variant_index.json").write_text(json.dumps(summary,indent=2)+"\n")

