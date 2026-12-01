from pathlib import Path
import json, pickle, sys
import numpy as np
from mainv3 import cross_category_deduplicate, get_optimal_view_frame_id
old=Path(sys.argv[1])
out=Path(sys.argv[2])
with (old/'_pre_dedup_masks.pkl').open('rb') as f:
 cache=pickle.load(f)
conf=np.load(out/'world_points_conf.npy',allow_pickle=False)
masks=cross_category_deduplicate(cache['all_masks'],cache['world_points'],conf,
                                   images_dict=cache['images_dict'],clip_model=None,clip_processor=None)
categories=json.loads((old/'scene_file-003_stage1.json').read_text())
masks={c:v for c,v in masks.items() if c in categories}
vis={c:{str(i):sorted(int(m['frame_id']) for m in instance) for i,instance in enumerate(v)}
     for c,v in masks.items()}
expected=json.loads((old/'optimal_frames/instance_visibility.json').read_text())
assert vis==expected, 'visibility not an exact match'
opt={}
for c, instances in masks.items():
 opt[c]=[]
 for i,v in enumerate(instances):
    frame,_,_=get_optimal_view_frame_id(cache['world_points'],v,world_points_conf=conf)
    assert (old/'optimal_frames'/f'{c}_inst{i}_frame{frame}.jpg').is_file(), (c,i,frame)
    opt[c].append(int(frame))
assert sum(map(len,opt.values()))==57
with (out/'deduplicated_masks.pkl.tmp').open('wb') as f:
 pickle.dump(masks,f,protocol=5)
(out/'deduplicated_masks.pkl.tmp').replace(out/'deduplicated_masks.pkl')
(out/'all_optimal_frame_ids.json.tmp').write_text(json.dumps(opt,indent=2)+'\n')
(out/'all_optimal_frame_ids.json.tmp').replace(out/'all_optimal_frame_ids.json')
print('Exact 57 instance visibility lists and optimal frames verified',flush=True)
