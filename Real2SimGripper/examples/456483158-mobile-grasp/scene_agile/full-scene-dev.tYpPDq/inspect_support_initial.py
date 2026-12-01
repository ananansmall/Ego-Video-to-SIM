from pathlib import Path
import numpy as np
import json
import sys
import trimesh
from prepare_full_scene import alignment,w2c_to_c2w,support_height

root, ras=map(Path,sys.argv[1:])
frozen=root/'finish-full.qHL9Je/refined'
meta=json.loads((frozen/'geometry.json').read_text())
W=np.array(meta['scene_rotation'])
with np.load(root/'ras_raw.npz') as data:
    frames=data['source_frames']; R,C=w2c_to_c2w(data['w2c'])
ext=np.array([np.loadtxt(ras/'extrinsics'/f'{i}.txt') for i in range(len(frames))])
T,report=alignment(ext,frames,W@R,meta['scene_scale']*(C@W.T)+meta['scene_translation'])
g=trimesh.load(ras/'final_scene_initial.glb',force='scene',process=False)
with np.load(frozen/'paired_targets.npz') as data:
    case=data['T_world_object'][[0,-1],:3,3]
for j, name in enumerate(('table','chair')):
    pose,key=g.graph[f'{name}_0']
    mesh=g.geometry[key].copy().apply_transform(T@pose)
    print(name, 'bounds',mesh.bounds, 'extent',mesh.extents, 'verts',len(mesh.vertices),'faces',len(mesh.faces))
    n=meta['supports'][name]
    for x,y in ((0.,0.),(.015,0.),(-.015,0.),(0.,.015),(0.,-.015),(.025,.025),(-.025,-.025)):
        xy=case[j,:2]+[x,y]
        try:
            print(x,y,support_height(mesh,xy,n['center'][2]))
        except ValueError as e:
            print(x,y,str(e))
