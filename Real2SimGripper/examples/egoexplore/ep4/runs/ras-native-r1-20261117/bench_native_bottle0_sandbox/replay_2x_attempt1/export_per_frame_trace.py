from pathlib import Path
import csv
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
package=here.parent
with np.load(package/'paired_targets.npz',allow_pickle=False) as z: t={k:z[k] for k in z.files}
with np.load(here/'multicontact_trace.npz',allow_pickle=False) as z: d={k:z[k] for k in z.files}
actual_pad=d['actual_pad']; target_pad=t['T_world_pad']
pad_err=np.linalg.norm(actual_pad[:,:3,3]-target_pad[:,:3,3],axis=1)
pad_R=actual_pad[:,:3,:3].transpose(0,2,1)@target_pad[:,:3,:3]
pad_ori=np.rad2deg(Rotation.from_matrix(pad_R).magnitude())
actual_obj=d['actual_object']; target_obj=t['T_world_object']
obj_err=np.linalg.norm(actual_obj[:,:3,3]-target_obj[:,:3,3],axis=1)
fields=['replay_row','source_frame','source_time_s','sim_time_s','physics_substeps','pad_target_error_m','pad_target_orientation_error_deg','object_target_error_m','pair_translation_error_m','object_x_ras','object_y_ras','object_z_ras','target_object_x_ras','target_object_y_ras','target_object_z_ras','pad_x_ras','pad_y_ras','pad_z_ras','target_pad_x_ras','target_pad_y_ras','target_pad_z_ras','bilateral_finger_contact','authorized_release','withdrawal_clear','grip_q1','grip_q2']
fields += [f'support_impulse_{str(n)}_Ns' for n in d['support_names']]
with (here/'per_frame_trace.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i in range(len(d['source_frames'])):
  r={'replay_row':i,'source_frame':int(d['source_frames'][i]),'source_time_s':(int(d['source_frames'][i])-int(t['src_frames'][0]))/float(t['video_fps'][0]),'sim_time_s':float(d['sim_time_s'][i]),'physics_substeps':int(d['physics_substeps'][i]),'pad_target_error_m':float(pad_err[i]),'pad_target_orientation_error_deg':float(pad_ori[i]),'object_target_error_m':float(obj_err[i]),'pair_translation_error_m':float(d['pair_position_error'][i]),'object_x_ras':float(actual_obj[i,0,3]),'object_y_ras':float(actual_obj[i,1,3]),'object_z_ras':float(actual_obj[i,2,3]),'target_object_x_ras':float(target_obj[i,0,3]),'target_object_y_ras':float(target_obj[i,1,3]),'target_object_z_ras':float(target_obj[i,2,3]),'pad_x_ras':float(actual_pad[i,0,3]),'pad_y_ras':float(actual_pad[i,1,3]),'pad_z_ras':float(actual_pad[i,2,3]),'target_pad_x_ras':float(target_pad[i,0,3]),'target_pad_y_ras':float(target_pad[i,1,3]),'target_pad_z_ras':float(target_pad[i,2,3]),'bilateral_finger_contact':int(d['bilateral'][i]),'authorized_release':int(d['authorized_release'][i]),'withdrawal_clear':int(d['withdrawal_clear'][i]),'grip_q1':float(d['executed_grip'][i,0]),'grip_q2':float(d['executed_grip'][i,1])}
  for j,name in enumerate(d['support_names']):r[f'support_impulse_{str(name)}_Ns']=float(d['support_impulse_by_name'][j,i])
  w.writerow(r)
print(here/'per_frame_trace.csv')
