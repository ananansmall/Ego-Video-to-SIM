import json, pickle, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
ras=root/'ras_mainv3_7_complete'
geometry=json.loads((root/'full-run.ICBqRA/refined/geometry.json').read_text())
R=np.array(geometry['full_scene']['world_from_gltf'])
R[:3,:3]=R[:3,:3]@np.array([[1,0,0],[0,0,1],[0,-1,0]])
with (ras/'_pre_dedup_masks.pkl').open('rb') as f:
    cache=pickle.load(f)
for k,v in cache['all_masks'].items():
    print(k,[len(x) for x in v])
for item in cache['all_masks']['blue plate'][0]:
    f=item['frame_id']
    pts=cache['world_points'][f][item['mask']][::12]
    X=pts@R[:3,:3].T+R[:3,3]
    print(f, np.quantile(X,[.02,.10,.50,.90,.98],axis=0).round(4).tolist())
