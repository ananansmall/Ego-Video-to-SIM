import csv,json
from pathlib import Path
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
r=Path('examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected')
t=np.load(r/'physics/exec_trace.npz');g=json.loads((r/'package/geometry.json').read_text());m=trimesh.load(r/'package/case_metric.obj',force='mesh',process=False);v=np.asarray(m.vertices);cz=float(g['supports']['chair']['center'][2]);n=len(t['source_frames']);
bottom=np.array([np.min((v@O[:3,:3].T+O[:3,3])[:,2]) for O in t['actual_object']]);gap=(bottom-cz)*1000
padpos=np.linalg.norm(t['actual_pad'][:,:3,3]-t['target_pad'][:,:3,3],axis=1)*1000
padang=np.degrees(Rotation.from_matrix(t['actual_pad'][:,:3,:3].transpose(0,2,1)@t['target_pad'][:,:3,:3]).magnitude())
lock_i=int(np.argmin(abs(t['source_time_frames']-82.))); lock=np.linalg.inv(t['actual_pad'][lock_i])@t['actual_object'][lock_i]; actual_rel=np.linalg.inv(t['actual_pad'])@t['actual_object']; target_rel=np.linalg.inv(t['target_pad'])@t['target_object']; drift=np.linalg.norm(actual_rel[:,:3,3]-lock[:3,3],axis=1)*1000; pairerr=np.linalg.norm(actual_rel[:,:3,3]-target_rel[:,:3,3],axis=1)*1000
phys=[]
with (r/'physics/physics_frames.csv').open() as f:
 for row in csv.DictReader(f): phys.append(row)
furniture=np.array([int(float(x['robot_furniture_substeps'])) for x in phys]);
assert len(furniture)==n
held=t['chair_held_load_impulse']; threshold=t['chair_load_threshold']; gate_row=(held>=threshold)&(furniture==0); gate_window=np.array([bool(i>=3 and np.all(gate_row[i-3:i])) for i in range(n)])
cols=list(map(str,t['contact_columns']))
out=r/'report/contact_ledger.csv';out.parent.mkdir(exist_ok=True)
select=(t['source_time_frames']>=200)&(t['source_time_frames']<=240)
with out.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['replay_row','command_row','source_time_frame_exact','sim_time_s_end_row','physics_substeps','bilateral_substeps','chair_only_substeps','finger1_impulse_ns','finger2_impulse_ns','chair_vertical_impulse_ns','chair_held_load_impulse_ns','chair_load_threshold_ns','robot_furniture_substeps','case_bottom_gap_mm','pad_fk_position_error_mm','pad_fk_orientation_error_deg','held_pair_translation_drift_from_F82_mm','target_pair_translation_error_mm','support_load_gate_current_row','three_row_support_gate_ready'])
 for i in np.flatnonzero(select):
  ci={k:float(t['contact_impulses'][i,j]) for j,k in enumerate(cols)}
  w.writerow([int(t['source_frames'][i]),int(t['command_frames'][i]),f'{t["source_time_frames"][i]:.9f}',f'{t["sim_time_s"][i]:.6f}',int(t['physics_substeps'][i]),int(t['bilateral'][i]),int(t['chair_only'][i]),f'{ci[cols[0]]:.9g}',f'{ci[cols[1]]:.9g}',f'{t["chair_vertical_impulse"][i]:.9g}',f'{held[i]:.9g}',f'{threshold[i]:.9g}',int(furniture[i]),f'{gap[i]:.6f}',f'{padpos[i]:.6f}',f'{padang[i]:.6f}',f'{drift[i]:.6f}',f'{pairerr[i]:.6f}',int(gate_row[i]),int(gate_window[i])])
summary={'source_time_range':[200.,240.],'rows':int(select.sum()),'bilateral_rows':int(np.sum(t['bilateral'][select]>0)),'chair_vertical_load_rows':int(np.sum(t['chair_vertical_impulse'][select]>0)),'simultaneous_held_load_rows':int(np.sum(held[select]>0)),'robot_furniture_substeps':int(furniture[select].sum()),'all_rows_support_gate_ready':bool(np.all(gate_row[select])),'release_authorized_source_time':json.loads((r/'physics/verdict.json').read_text()).get('source_time_events',{}).get('release_authorized_source_frame'),'bottom_gap_mm_at_F230':float(gap[int(np.argmin(abs(t['source_time_frames']-230.)))]),'actual_pad_position_error_mm_at_F230':float(padpos[int(np.argmin(abs(t['source_time_frames']-230.)))]),'actual_pad_orientation_error_deg_at_F230':float(padang[int(np.argmin(abs(t['source_time_frames']-230.)))]),'held_pair_translation_drift_mm_at_F230':float(drift[int(np.argmin(abs(t['source_time_frames']-230.)))]),'ledger_csv':str(out)}
(r/'report/contact_ledger_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
