from pathlib import Path
import numpy as np
import trimesh
r=Path(__file__).resolve().parent
p=np.load(r/"package/paired_targets.npz")
vertices=trimesh.load(r/"package/case_collision.obj",force="mesh").vertices
for run in ("replay/contact_probe","replay"):
 a=np.load(r/run/"multicontact_trace.npz")
 print(run, "support names",a["support_names"], "first contact",a["source_frames"][a["bilateral"]][0])
 for s,loads in zip(a["support_names"],a["support_impulse_by_name"]):
  ix=np.flatnonzero(loads>1e-5)
  print(s,len(ix),a["source_frames"][ix[[0,-1]]] if len(ix) else None, round(float(loads.max()),4))
 z=a["actual_object"][:,2,3]+np.einsum("vj,nj->nv",vertices,a["actual_object"][:,2,:3]).min(1)
 zr=p["T_world_object"][:,2,3]+np.einsum("vj,nj->nv",vertices,p["T_world_object"][:,2,:3]).min(1)
 for k in range(344,len(z)):
  print(int(a["source_frames"][k]),p["support_ids"][k],int(a["bilateral_substeps"][k]),p["grip"][k].round(3), int(p["grip_states"][k]),
    z[k].round(3),zr[k].round(3), a["actual_object"][k,:2,3].round(3).tolist(),a["commanded_pad"][k,:3,3].round(3).tolist(),
    a["base_se2"][k].round(3).tolist())
