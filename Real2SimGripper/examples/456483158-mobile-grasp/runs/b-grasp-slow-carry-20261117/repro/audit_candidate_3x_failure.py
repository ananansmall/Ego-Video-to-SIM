import csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
EX=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp'); P=EX/'runs/b-grasp-slow-carry-20261117/candidate_3x_geometry_v2_prefixsafe/physics'; B=EX/'runs/f75-source-ab-20261117/candidates/B_source_local/refined_replay/exec_trace.npz'
with np.load(B) as z: lock=np.linalg.inv(z['actual_pad'][82])@z['actual_object'][82]
with np.load(P/'exec_trace.npz') as z:d={k:z[k].copy() for k in z.files}
t=d['source_time_frames']; rel=np.linalg.inv(d['actual_pad'])@d['actual_object']; trans=np.linalg.norm(rel[:,:3,3]-lock[:3,3],axis=1)*1000
rot=np.degrees(Rotation.from_matrix(lock[:3,:3].T@rel[:,:3,:3]).magnitude())
objpos=np.linalg.norm(d['actual_object'][:,:3,3]-d['target_object'][:,:3,3],axis=1)*1000
objang=np.degrees(Rotation.from_matrix(np.swapaxes(d['target_object'][:,:3,:3],1,2)@d['actual_object'][:,:3,:3]).magnitude())
sub=d['physics_substeps']; cols=[str(x) for x in d['contact_columns']]; forces=d['contact_impulses']/np.maximum(sub[:,None]*.004,1e-9); bil=d['bilateral']>0
start=int(np.flatnonzero(bil)[0]); loss=None
for i in range(start+1,len(bil)-2):
 if not np.any(bil[i:i+3]): loss=i; break
thresholds={}
for label,a,th in [('rel_translation_2mm',trans,2),('rel_translation_5mm',trans,5),('rel_rotation_2deg',rot,2),('rel_rotation_5deg',rot,5),('object_track_10mm',objpos,10),('object_track_25mm',objpos,25)]:
 found=None
 for i in range(82,len(a)-2):
  if np.all(a[i:i+3]>=th): found=i;break
 thresholds[label]=None if found is None else {'row':int(found),'source_time_frame':float(t[found]),'value':float(a[found])}
rows=list(csv.DictReader(open(P/'physics_frames.csv'))); idxs=d['finger_joint_indices'];aperture=np.sum(d['q_actual'][:,idxs],axis=1)*1000;samples=[]
for f in [72,74,82,85,90,95,100,105,110,115,120,125,130,140,150,160,170,180]:
 i=int(np.argmin(abs(t-f))); samples.append({'row':i,'source_time_frame':float(t[i]),'bilateral':int(d['bilateral'][i]),'relative_translation_drift_mm':float(trans[i]),'relative_rotation_drift_deg':float(rot[i]),'object_vs_target_mm':float(objpos[i]),'object_vs_target_deg':float(objang[i]),'finger_q_sum_mm':float(aperture[i]),'finger_forces_N':{c:float(forces[i,j]) for j,c in enumerate(cols)},'case_bottom_z_m':float(rows[i]['case_bottom_z_m']),'chair_impulse_ns':float(rows[i]['chair_impulse_ns']),'robot_furniture_substeps':int(rows[i]['robot_furniture_substeps'])})
summary={'trace_sha256':json.load(open(P/'verdict.json'))['trace_sha256'],'frames':len(t),'physics_substeps':int(sub.sum()),'physical_time_s':float(sub.sum()/250),'lock_source':'B physical actual T_pad_box at original source F82','first_bilateral':{'row':start,'source_time_frame':float(t[start])},'first_sustained_bilateral_loss_3rows':None if loss is None else {'row':loss,'source_time_frame':float(t[loss])},'thresholds':thresholds,'max_relative_translation_drift_mm':float(trans.max()),'max_relative_rotation_drift_deg':float(rot.max()),'max_object_tracking_error_mm':float(objpos.max()),'sample_rows':samples}
(P/'trace_failure_audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
