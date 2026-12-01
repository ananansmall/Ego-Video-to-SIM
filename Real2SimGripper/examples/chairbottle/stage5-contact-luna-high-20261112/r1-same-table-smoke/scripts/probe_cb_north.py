import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper'); attempt=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke'
sys.path.insert(0,str(repo/'examples/456483158-mobile-grasp/scene_agile'))
import replay_paired_scene as rp
def one_table_scene(supports,planar_base=False,scene_meshes=None):
 scene,robot=rp._build_scene(planar_base=planar_base); material=scene.create_physical_material(1.,.9,0.)
 b=scene.create_actor_builder(); b.add_nonconvex_collision_from_file(str(attempt/'pkg/scene_assets/table.obj'),material=material); b.build_static(name='chair'); return scene,robot,material
rp.build_scene=one_table_scene
solve=rp.lrt.solve_wbc_track
def strong(*a,**kw):
 kw.update(w_pos=42.,w_ori=4.,w_posture=.15,w_limit=.5)
 return solve(*a,**kw)
rp.lrt.solve_wbc_track=strong
pkg=attempt/'pkg/paired_targets.npz'
with np.load(pkg) as f:data={k:f[k] for k in f.files}
obj=data['T_world_object'].copy(); top=Rotation.from_euler('z',90,degrees=True).as_matrix()@Rotation.from_euler('y',90,degrees=True).as_matrix()
rows=[]
for dz in (0.,.010,.020):
 d={k:v.copy() for k,v in data.items()}; d['T_world_pad'][:,:3,:3]=top; d['T_world_gripper'][:,:3,:3]=top
 d['T_world_pad'][:,2,3]+=dz; d['T_world_gripper'][:,2,3]+=dz
 d['T_pad_object']=np.linalg.inv(d['T_world_pad'])@obj; d['T_gripper_object']=d['T_pad_object'].copy(); np.savez_compressed(pkg,**d)
 tag=f'north_topdown_dz{dz:.3f}'; out=attempt/'contact-probes-north'/tag
 rp.replay(argparse.Namespace(package=attempt/'pkg',output=out,base_lead=.35,source_window=(20,20),base_station=(1.50,.55,270.),plan_only=True,plan=None,render_trace=None,render=False))
 m=json.loads((out/'ik_metrics.json').read_text()); row=dict(candidate=tag,base_station=[1.50,.55,270.],position_p95_mm=m['position_p95_mm'],orientation_p95_deg=m['orientation_p95_deg'],min_joint_margin_deg=m['min_joint_margin_deg']);rows.append(row);print(json.dumps(row),flush=True)
np.savez_compressed(pkg,**data)
(attempt/'contact-probes-north').mkdir(exist_ok=True);(attempt/'contact-probes-north'/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
