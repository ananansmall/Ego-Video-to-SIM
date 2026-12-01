from pathlib import Path
import numpy as np
import trimesh
import json
r=Path(__file__).resolve().parent
p=np.load(r/"package-world-base-v2/paired_targets.npz")
m=json.loads((r/"package-world-base-v2/geometry.json").read_text())
h=m["supports"]["chair"]["center"][2]
V=trimesh.load(r/"package-world-base-v2/scene_assets/case_metric.obj",force="mesh").vertices
for suffix in ("physics-world-base-v2/contact_probe", "physics-world-base-v2"):
 a=np.load(r/suffix/"multicontact_trace.npz")
 w=a["support_impulse_by_name"][0] if str(a["support_names"][0])=="chair" else a["support_impulse_by_name"][1]
 z=a["actual_object"][:,2,3]+np.einsum("vj,nj->nv",V,a["actual_object"][:,2,:3]).min(1)-h
 ix=np.flatnonzero(w>1e-5)
 print(suffix,"chair load rows", list(zip(a["source_frames"][ix[:30]].tolist(),w[ix[:30]].round(3).tolist())))
 for k in np.r_[69,75,80,100,140,190,np.arange(215,260,2),275,299]:
  print(k,p["support_ids"][k],int(p["grip_states"][k]),p["grip"][k,0].round(3),round(z[k]*1000,1),
        a["actual_object"][k,:2,3].round(3),a["bilateral_substeps"][k],round(w[k],4),a["support_collision_substeps"][k])
