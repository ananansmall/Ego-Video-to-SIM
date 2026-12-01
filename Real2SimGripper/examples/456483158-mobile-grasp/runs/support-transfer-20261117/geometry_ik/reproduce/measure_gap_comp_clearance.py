import json,numpy as np
from pathlib import Path
r=Path('examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected'); t=np.load(r/'physics/exec_trace.npz'); g=json.loads((r/'package/geometry.json').read_text()); z=g['supports']['chair']['center'][2]
for f in [225,228,230,230.333,232,235]:
 i=int(np.argmin(abs(t['source_time_frames']-f)));P=t['actual_pad'][i];q=t['q_actual'][i,t['finger_joint_indices']];gap=float(t['physics_frames.csv'] if False else 0); clearance=(P[2,3]-z-np.abs(P[2,:3])@np.array([.03,.005,.02])-abs(P[2,1])*(float(np.mean(q))+.003453))*1000
 print(f,'padz',P[2,3],'fingerq',q*1000,'analytic_clearance_mm',clearance,'chair_impulse',t['chair_vertical_impulse'][i],'furniture_substeps row from csv?')
