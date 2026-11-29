import numpy as np, sys, trimesh
from scipy.spatial.transform import Rotation
from pathlib import Path
p=Path(sys.argv[1])
mesh=trimesh.load(p/'refined/case_metric.obj',force='mesh',process=False).convex_hull
T,P=mesh.compute_stable_poses(sigma=0,n_samples=1,threshold=.015)
with np.load(p/'refined_replay/exec_trace.npz') as t:
    for i in [73,92,96,100,112,120,130,142]:
        a=t['actual_object'][i]
        print('F',i,a[:3,3].round(5),Rotation.from_matrix(a[:3,:3]).as_euler('xyz',degrees=True).round(1))
    actual=t['actual_object'][92,:3,:3]
for A,p in zip(T,P):
    n=A[2,:3]
    print(round(p,3),n.round(3),round(np.degrees(np.arccos(np.clip(n@actual[2],-1,1))),1),round(np.degrees(np.arccos(np.clip(n[2],-1,1))),1))
