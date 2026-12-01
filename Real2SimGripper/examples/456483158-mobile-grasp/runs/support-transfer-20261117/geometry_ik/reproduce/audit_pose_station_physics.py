import json,numpy as np,trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation
root=Path('examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik'); base=root/'baseline'; cand=root/'pose_station'
for name in ['baseline','pose_station']:
 d=root/name; v=json.loads((d/'physics/verdict.json').read_text()); print('\n',name,json.dumps({k:v.get(k) for k in ['source_first','source_last','physical_time_s','bilateral_contact_frames','first_bilateral_source_frame','first_lift_with_bilateral_source_frame','first_chair_contact_source_frame','reference_release_source_frame','chair_contact_before_release','release_authorized_source_frame','measured_open_source_frame','continuous_chair_only_after_release_s','chair_only_final_s','final_place_xy_error_mm','final_15_frame_drift_mm','robot_furniture_contact_frames','ground_contact_frames','ik_position_p95_mm','ik_orientation_p95_deg','executed_pad_position_p95_mm','measured_descent_corrections']},indent=2))
with np.load(base/'physics/exec_trace.npz') as b,np.load(cand/'physics/exec_trace.npz') as c,np.load(base/'package/paired_targets.npz') as p:
 print('keys',c.files)
 print('contact_columns',c['contact_columns'])
 mesh=trimesh.load(base/'package/case_metric.obj',force='mesh',process=False); verts=np.asarray(mesh.vertices); chair=json.loads((base/'package/geometry.json').read_text())['supports']['chair']; cz=chair['center'][2]
 for n,t in [('baseline',b),('pose_station',c)]:
  tm=t['source_time_frames']; idx=np.flatnonzero((tm>=205)&(tm<=235));
  gaps=np.array([(verts@T[:3,:3].T+T[:3,3])[:,2].min()-cz for T in t['actual_object']]);
  paderr=np.linalg.norm(t['actual_pad'][:,:3,3]-t['target_pad'][:,:3,3],axis=1)*1000
  ang=np.degrees(Rotation.from_matrix(t['actual_pad'][:,:3,:3].transpose(0,2,1)@t['target_pad'][:,:3,:3]).magnitude())
  # relative transforms at frame 82 and late
  j0=np.argmin(abs(tm-82)); lock=np.linalg.inv(t['actual_pad'][j0])@t['actual_object'][j0]; rel=np.linalg.inv(t['actual_pad'])@t['actual_object']; dp=np.linalg.norm(rel[:,:3,3]-lock[:3,3],axis=1)*1000; dr=np.degrees(Rotation.from_matrix(lock[:3,:3].T@rel[:,:3,:3]).magnitude())
  print('\n',n,'late window n',len(idx),'chair gap min/max mm',gaps[idx].min()*1000,gaps[idx].max()*1000,'pad pos p95/max mm',np.quantile(paderr[idx],.95),paderr[idx].max(),'pad ori p95/max',np.quantile(ang[idx],.95),ang[idx].max(),'pair drift p95/max mm',np.quantile(dp[idx],.95),dp[idx].max(),'angle',np.quantile(dr[idx],.95),dr[idx].max(),'bilateral total',int(np.sum(t['bilateral']>0)),'support load rows',int(np.sum(t['chair_vertical_impulse']>0)))
  for f in [180,190,200,210,213,215,220,225,228,230,232,235]:
   i=int(np.argmin(abs(tm-f)));print(f,'row',i,'gap',round(gaps[i]*1000,2),'bilat',int(t['bilateral'][i]),'load',round(float(t['chair_vertical_impulse'][i]),5),'paderr',round(paderr[i],2),round(ang[i],1),'pair drift',round(dp[i],2),round(dr[i],1),'base',np.round(t['base_se2'][i],3),'targetbase',np.round(t['base_se2_target'][i],3))
