import json,numpy as np,trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation
r=Path('examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik');d=r/'pose_station'
t=np.load(d/'physics/exec_trace.npz');g=json.loads((d/'package/geometry.json').read_text());mesh=trimesh.load(d/'package/case_metric.obj',force='mesh',process=False);v=mesh.vertices;cz=g['supports']['chair']['center'][2]
for f in [213,220,225,228,230,230.333]:
 i=int(np.argmin(abs(t['source_time_frames']-f))); O=t['actual_object'][i]; bottom=np.min(v@O[:3,:3].T[:,2] if False else (v@O[:3,:3].T+O[:3,3])[:,2]); P=t['actual_pad'][i]; C=t['target_pad'][i]; delta=np.linalg.inv(C)@P; q=t['q_actual'][i,t['finger_joint_indices']]; half=np.array([.030,.005,.020]); clearance=(P[2,3]-cz-np.abs(P[2,:3])@half-abs(P[2,1])*(float(np.mean(q))+.003453))*1000
 print(f,'row',i,'actual_bottom_gap_mm',(bottom-cz)*1000,'pad_residual_world_mm',(P[:3,3]-C[:3,3])*1000,'pad_residual_local_mm',delta[:3,3]*1000,'pad_residual_angle_deg',np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude()),'closed_q_mm',q*1000,'analytic_finger_clearance_mm',clearance,'chair_load',t['chair_vertical_impulse'][i],'bilateral',t['bilateral'][i])
