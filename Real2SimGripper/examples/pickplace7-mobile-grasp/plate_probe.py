import numpy as np, trimesh, json
from pathlib import Path
from prepare_full_scene import support_height
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/pickplace7-mobile-grasp/full-run.ICBqRA')
m=trimesh.load(p/'scene_assets/chair.obj',force='mesh',process=False)
g=json.loads((p/'refined/geometry.json').read_text())
print('bounds',m.bounds,'axis extent',m.extents)
xy=np.asarray(g['supports']['chair']['center'][:2])
for dx in (-.045,-.025,0.,.025,.045):
    row=[]
    for dy in (-.045,-.025,0.,.025,.045):
        try:
            row.append(round(support_height(m,xy+[dx,dy])*1000,1))
        except ValueError:
            row.append(None)
    print(dx,row)
top=m.face_normals[:,2]>.70
print('normal',np.average(m.face_normals[top],axis=0,weights=m.area_faces[top]))
