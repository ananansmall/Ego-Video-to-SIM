from pathlib import Path
import json
import pickle
import sys
import numpy as np

work, stage2 = map(Path, sys.argv[1:3])
meta = json.loads((work/'finish-full.qHL9Je/refined/geometry.json').read_text())
room = json.loads((stage2/'coordinate_alignment.json').read_text())
R, t = np.array(room['R']), np.array(room['t'])
W, offset = np.array(meta['scene_rotation']), np.array(meta['scene_translation'])
with (stage2/'_pre_dedup_masks.pkl').open('rb') as f:
    raw = pickle.load(f)
with np.load(work/'ras_raw.npz') as data:
    confidence = data['confidence']
for category, instances in raw['all_masks'].items():
    for i, masks in enumerate(instances):
        count = np.zeros(2)
        nearby = np.zeros(2)
        total = 0
        for item in masks:
            frame = item['frame_id']
            mask = item['mask'] & (confidence[frame]>1.05)
            p = raw['world_points'][frame][mask][::4]
            world = meta['scene_scale']*((p-t)@R@W.T)+offset
            total += len(world)
            for j, name in enumerate(('table','chair')):
                st = meta['supports'][name]
                center = np.array(st['center'])
                a = st['yaw']
                M=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                local=(world[:,:2]-center[:2])@M
                xy=(np.abs(local)<np.asarray(st['half_extents'])+.025).all(axis=1)
                nearby[j]+=xy.sum()
                count[j]+=(xy & (abs(world[:,2]-center[2])<.018)).sum()
        print(category,i,len(masks),total,'surface hits (table chair)',count.astype(int),
              'fraction',np.round(count/max(total,1),3), 'fraction of projected',np.round(count/np.maximum(nearby,1),3))
