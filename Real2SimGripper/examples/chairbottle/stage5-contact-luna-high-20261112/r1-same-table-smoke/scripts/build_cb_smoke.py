from pathlib import Path
import json, hashlib
import numpy as np
import trimesh
from PIL import Image
root=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
base=root/'examples/chairbottle/stage5-contact-luna-high-20261112/shared-static-v4'
out=root/'examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke'
pkg=out/'pkg'; assets=pkg/'scene_assets'; pkg.mkdir(parents=True,exist_ok=True); assets.mkdir(exist_ok=True)
s=trimesh.load(base/'final_scene_stage5_shared_F000.glb',force='scene',process=False)
def get(node):
 t,g=s.graph[node]; mesh=s.geometry[g].copy().apply_transform(t)
 G=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
 mesh.apply_transform(np.block([[G,np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]]))
 return mesh
table=get('table_0'); bottle=get('plastic bottle_0')
table.export(assets/'table.obj'); table.export(assets/'chair.obj')
center=bottle.bounds.mean(0); bottle.apply_translation(-center); bottle.export(pkg/'case_metric.obj')
Image.new('RGB',(4,4),(180,80,30)).save(pkg/'material_0.png')
(pkg/'material.mtl').write_text('newmtl default\nKd 0.70 0.31 0.12\n')
# The second named support is the same exact tabletop collision mesh and is used only to exercise the existing release gate for a same-table smoke.
lo,hi=table.bounds; support=dict(center=[*((lo[:2]+hi[:2])/2),float(hi[2])],half_extents=((hi-lo)[:2]/2).tolist(),yaw=0.)
# R1 pad orientation and offset follow the existing chairbottle preparation path.
from scipy.spatial.transform import Rotation
R=Rotation.from_euler('z',np.pi/2).as_matrix(); pick=center+R@np.array([-.005,0,.035]); dest=center+np.array([.070,0,0]); lift=.08
N=100; fr=np.arange(N); p=np.zeros((N,3))
def smooth(a,b,u):
 u=np.clip(u,0,1); u=u*u*u*(10+u*(-15+6*u)); return a[None]+u[:,None]*(b-a)[None]
way=[(0,10,pick+np.array([0,0,.09]),pick+np.array([0,0,.09])),(10,22,pick+np.array([0,0,.09]),pick),(22,34,pick,pick),(34,46,pick,pick+np.array([0,0,lift])),(46,64,pick+np.array([0,0,lift]),pick+np.array([0,0,lift])+np.array([.070,0,0])),(64,76,pick+np.array([0,0,lift])+np.array([.070,0,0]),dest+R@np.array([-.005,0,.035])),(76,100,dest+R@np.array([-.005,0,.035]),dest+R@np.array([-.005,0,.035]))]
for a,b,x,y in way:p[a:b]=smooth(x,y,np.linspace(0,1,b-a,endpoint=False))
ori=np.repeat(R[None],N,axis=0); target=np.repeat(np.eye(4)[None],N,axis=0); target[:,:3,:3]=ori; target[:,:3,3]=p
obj=np.repeat(np.eye(4)[None],N,axis=0); obj[:,:3,3]=center
# source static, carry target, then free release. Physics moves the body; this reference is validation only.
obj[46:76,:3,3]=center+np.array([.055,0,lift]); obj[76:,:3,3]=center+np.array([.070,0,0])
pair=np.linalg.inv(target)@obj
closed=.025; opened=.045; grip=np.full((N,2),opened); grip[10:22]=np.linspace(opened,closed,12)[:,None]; grip[22:76]=closed; grip[76:]=opened
states=np.zeros(N,int); states[:10]=1; states[10:22]=2; states[22:76]=3; states[76:]=5
np.savez_compressed(pkg/'paired_targets.npz',src_frames=fr,video_fps=30.,grip=grip,grip_states=states,T_world_pad=target,T_pad_object=pair,T_world_object=obj,T_world_gripper=target,T_gripper_object=pair)
meta=dict(source_video='chairbottle-stage5-v4-same-table-smoke', instruction='R1 same-table pick, lift, short transfer, supported release.',supports={'table':support,'chair':support},contact_refinement={'target_jaw_gap_max_mm':4.},initial_case_bottom_above_table_mm=float((center[2]-bottle.bounds[:,2].min() if False else 0.)),final_case_bottom_above_chair_mm=0.,mobile_release=None,stage5_source=str(base/'final_scene_stage5_shared_F000.glb'),stage5_sha256=hashlib.sha256((base/'final_scene_stage5_shared_F000.glb').read_bytes()).hexdigest(),note='Isolated smoke package. table.obj and chair.obj are copies of the exact v4 table mesh; only one physical collider will be instantiated by an isolated replay wrapper, named chair for the final support gate. Native robot floor z=0 from R1 setup_scene. No camera/metric registration implied.')
(pkg/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({'pkg':str(pkg),'scene':str(base/'final_scene_stage5_shared_F000.glb'),'table_bounds':table.bounds.tolist(),'bottle_initial_center':center.tolist(),'bottle_bounds_local':bottle.bounds.tolist(),'pick_pad':pick.tolist(),'dest_delta_m':[.070,0,0]},indent=2))
