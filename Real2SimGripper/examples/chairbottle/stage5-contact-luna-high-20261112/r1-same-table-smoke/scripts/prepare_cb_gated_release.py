import json
from pathlib import Path
import numpy as np

repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
attempt=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke'
pkg=attempt/'pkg'; path=pkg/'paired_targets.npz'
with np.load(path) as f:data={k:f[k] for k in f.files}
# Hold the closed jaw at the seat through frame 89; the existing mobile-release
# branch may only open once three consecutive frames show bilateral support load.
data['grip'][76:]=data['grip'][30]
data['grip_states'][85:]=5
# Add 35 frames of post-release settling while keeping the command at the destination.
old=len(data['src_frames']); new=125
for key,val in list(data.items()):
 if key=='src_frames': data[key]=np.arange(new,dtype=val.dtype)
 elif isinstance(val,np.ndarray) and val.ndim and val.shape[0]==old:
  data[key]=np.concatenate([val,np.repeat(val[-1:,...],new-old,axis=0)],axis=0)
data['grip'][76:86]=data['grip'][30]
data['grip'][86:]=.045
data['grip_states'][85:]=5
np.savez_compressed(path,**data)
g=json.loads((pkg/'geometry.json').read_text())
g['mobile_release']={'support_name':'chair','seat_frame':76,'open_clearance_m':.004,'scene_asset':str(pkg/'scene_assets')}
g['note']+=' Release retries only after support load; gripper remains closed at planned release F76 and opens in its nominal trajectory from F86; 35-frame settling tail.'
(pkg/'geometry.json').write_text(json.dumps(g,indent=2)+'\n')
print(json.dumps({'frames':new,'planned_release':int(np.flatnonzero(data['grip_states']>=5)[0]),'jaw_q_at_release':data['grip'][85].tolist(),'seat_frame':76},indent=2))
