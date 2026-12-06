import json,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pipeline.agent3.stage2.large_range_track import torso_pitch_coordinates, torso_pitch_project
from pipeline.agent3.test.checks.plan_release_station import PAD_FORWARD, world_from_base
from pipeline.shared.robot_config import urdf_path

root=Path(sys.argv[1])
p=json.loads((root/'grasp-with-headroom.json').read_text())
base=world_from_base(p['selected']['world_se2'])
with h5py.File(root/'supported-unload/lower.hdf5') as h:
 names=h['joint_names'].asstr()[:]; actual=h['state/q_actual'][-1]; o=h['object/T_world_object'][-1]
m=pin.buildModelFromUrdf(urdf_path('r1'));d=m.createData()
names_q=list(m.names)[1:]; q0=actual[[list(names).index(n) for n in names_q]]
ids=[i for i,n in enumerate(names_q) if n.startswith('right_arm_joint')]+[names_q.index(f'torso_joint{i}') for i in range(1,5)]
fid=m.getFrameId('right_gripper_link')
pitch=np.radians(p['torso_limits_deg'])
lo,hi=m.lowerPositionLimit[ids].copy(),m.upperPositionLimit[ids].copy();origlo,orighi=lo.copy(),hi.copy()
lo[6:9],hi[6:9]=0,1
def fk(q):
 pin.framesForwardKinematics(m,d,q); h=base@d.oMf[fid].homogeneous
 h[:3,3]+=h[:3,0]*PAD_FORWARD
 return h
holding=np.linalg.solve(o,fk(q0))
upright=np.array(p['world_T_object_seat'])
upright[:2,3]=o[:2,3]
target=upright@holding
q=q0.copy()
def residual(v):
 q[ids]=v
 q[ids[6:9]]=torso_pitch_coordinates(v[6:9],origlo[6:9],orighi[6:9],pitch)
 achieved=fk(q)
 return np.r_[42*(achieved[:3,3]-target[:3,3]),2*Rotation.from_matrix(target[:3,:3].T@achieved[:3,:3]).as_rotvec()]
out=[]
for seed in [q0]+[np.asarray(c['waypoints'][-1]['q_rad']) for c in p['candidates'][:4] if c["ik_eligible"]]:
 v=seed[ids].copy()
 v[6:9]=torso_pitch_coordinates(torso_pitch_project(v[6:9],pitch),origlo[6:9],orighi[6:9],pitch,encode=True)
 sol=least_squares(residual,np.clip(v,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=250)
 e=residual(sol.x)
 out.append(dict(error_mm=1000*np.linalg.norm(e[:3])/42,error_deg=np.degrees(np.linalg.norm(e[3:]))/2,
                 margin_deg=np.degrees(np.min(np.r_[q[ids]-origlo,orighi-q[ids]])),
                 torso_deg=np.degrees(np.cumsum(q[ids[6:9]]*[1,1,-1])).tolist()))
print(json.dumps(dict(method='fixed-station endpoint screening of the actual loaded grasp; no dynamics',seeds=out),indent=2))
