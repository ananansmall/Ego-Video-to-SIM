from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import sys
r=Path(__file__).resolve().parent
d=r/(sys.argv[1] if len(sys.argv)>1 else "physics")
a=np.load(d/"contact_probe/multicontact_trace.npz")
b=np.load(d/"multicontact_trace.npz")
f=b["source_frames"]
for key in ["base_se2", "base_se2_target", "arm_joint_targets", "executed_grip", "held_support_impulse"]:
 diff=np.linalg.norm(a[key]-b[key],axis=1) if a[key].ndim>1 else np.abs(a[key]-b[key])
 ii=np.argmax(diff)
 jj=np.flatnonzero(diff>1e-8)
 print(key, "largest delta", diff[ii], "at",f[ii], "first significant",f[jj[0]] if len(jj) else "-")
for name in ["commanded_pad","actual_pad","actual_object"]:
 p = np.linalg.norm(a[name][:,:3,3]-b[name][:,:3,3],axis=1)
 z = np.rad2deg(R.from_matrix(a[name][:,:3,:3]@b[name][:,:3,:3].transpose(0,2,1)).magnitude())
 print(name, "max",p.max(),z.max(),"first", f[np.flatnonzero((p>1e-7)|(z>1e-5))[0]] if ((p>1e-7)|(z>1e-5)).any() else None)
 if name in ("commanded_pad","actual_object"):
  print([(int(f[k]), round(p[k]*1000,2), round(z[k],2)) for k in list(range(13,24))+list(range(284,310))])
