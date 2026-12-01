import numpy as np
from scipy.spatial.transform import Rotation as R
from pathlib import Path
r=Path(__file__).resolve().parent
a=np.load(r/"physics/contact_probe/multicontact_trace.npz")
p=np.load(r/"package/paired_targets.npz")
old=Path("examples/456483158-mobile-grasp/scene_agile/regression-456.3DnRGB")
j=np.load(old/"refined_ik/ik_plan.npz")
b=np.load(old/"refined_replay/exec_trace.npz")
for name,d in [("old plan",j),("old exec",b),("pair",p)]:
 print(name, [(k,d[k].shape) for k in d.files])
for i in [0,40,60,65,69,70,75,80,85,100,230,250]:
 print("F",i,"actual",np.round(a["actual_pad"][i,:3,3],3),"goal",np.round(p["T_world_pad"][i,:3,3],3),
         "obj",a["actual_object"][i,:3,3].round(3),"base plan",a["base_se2_target"][i].round(3),
         "base ref",np.round(p["base_reference_se2"][i]-[.20,-.42,0],3),"grip",a["executed_grip"][i].round(4),
         "plan err",a["plan_position_error_mm"][i].round(1),a["plan_orientation_error_deg"][i].round(1))
