import numpy as np
from scipy.spatial.transform import Rotation as R
from pathlib import Path
r=Path(__file__).resolve().parent
current=np.load(r/"verified-route-corridor/physics/multicontact_trace.npz")
p=np.load(r/"package/paired_targets.npz")
b=np.load(Path("examples/456483158-mobile-grasp/scene_agile/regression-456.3DnRGB/refined_replay/exec_trace.npz"))
for i in (0,10,40,56,60,65,69,70,75,80,100,150,230,250):
 old=b["actual_pad"][i]; new=current["actual_pad"][i]; cmd=b["target_pad"][i]
 nominal=p["T_world_pad"][i]
 print(i,"target delta",round(np.linalg.norm(cmd[:3,3]-nominal[:3,3])*1000,2),
       "actual delta",round(np.linalg.norm(old[:3,3]-new[:3,3])*1000,2),
       "pad axis",round(np.rad2deg(R.from_matrix(old[:3,:3]@new[:3,:3].T).magnitude()),2),
       "base old-new", (b["base_se2"][i]-current["base_se2"][i]-[.2,-.42,np.pi/2]).round(3),
       "grip cmd old/new", b["finger_joint_targets"][i].round(3),current["executed_grip"][i].round(3),
       "old contacts", b["contact_impulses"][i,:2].round(4))
