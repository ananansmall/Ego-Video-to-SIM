from pathlib import Path
import json
import numpy as np
import sys
from prepare_full_scene import alignment, w2c_to_c2w

o, ras = map(Path,sys.argv[1:])
with np.load(o/'ras_raw.npz') as f:
    frames=f['source_frames']
    R,C=w2c_to_c2w(f['w2c'])
meta=json.loads((o/'finish-full.qHL9Je/refined/geometry.json').read_text())
W=np.array(meta['scene_rotation'])
ext=np.array([np.loadtxt(ras/'extrinsics'/f'{k}.txt') for k in range(len(frames))])
T,report=alignment(ext,frames,W@R,meta['scene_scale']*(C@W.T)+meta['scene_translation'])
print(json.dumps(report,indent=2))
