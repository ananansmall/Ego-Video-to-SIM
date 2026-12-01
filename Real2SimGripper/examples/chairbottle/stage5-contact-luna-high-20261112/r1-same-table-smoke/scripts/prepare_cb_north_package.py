import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
attempt=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke'
pkg=attempt/'pkg'; path=pkg/'paired_targets.npz'
with np.load(path) as f:data={k:f[k] for k in f.files}
obj=data['T_world_object'].copy()
# Top-down pad, centered on the measured upper-bottle cross-section at z=+55mm.
R=Rotation.from_euler('z',90,degrees=True).as_matrix()@Rotation.from_euler('y',90,degrees=True).as_matrix()
data['T_world_pad'][:,:3,:3]=R; data['T_world_gripper'][:,:3,:3]=R
data['T_world_pad'][:,0,3]-=.00666; data['T_world_gripper'][:,0,3]-=.00666
data['T_world_pad'][:,1,3]-=.0010; data['T_world_gripper'][:,1,3]-=.0010
data['T_world_pad'][:,2,3]+=.020; data['T_world_gripper'][:,2,3]+=.020
data['T_pad_object']=np.linalg.inv(data['T_world_pad'])@obj; data['T_gripper_object']=data['T_pad_object'].copy()
# Bottle upper-strip width along jaw axis X is 27.65mm; q follows the R1 17mm + 2.22q jaw-gap relation with 1.5mm squeeze.
q_closed=(.02765-.0015-.017)/2.22
N=len(data['src_frames']); opened=.045
grip=np.full((N,2),opened); grip[10:22]=np.linspace(opened,q_closed,12)[:,None]; grip[22:76]=q_closed; grip[76:]=opened
data['grip']=grip
np.savez_compressed(path,**data)
geometry=json.loads((pkg/'geometry.json').read_text())
geometry['supports']['table']['center'][2]=.41861
geometry['supports']['chair']['center'][2]=.41861
geometry['initial_case_bottom_above_table_mm']=.92
geometry['final_case_bottom_above_chair_mm']=.92
geometry['note']='Isolated R1 same-table smoke using v4 GLB meshes converted with verified GLB-up-axis inverse. One physical exact table collider is instantiated and named chair only for legacy final-support accounting. Table support metadata uses observed local plane z=.41861m; native R1 floor remains z=0. Upper-strip top-down grasp pose uses measured 27.65mm jaw-axis width at +55mm bottle-relative z and q=(width-1.5mm-17mm)/2.22. No camera registration or mobile transfer claim.'
(pkg/'geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
print(json.dumps({'q_closed_m':q_closed,'grip_q_open':opened,'target_pad_F20':data['T_world_pad'][20,:3,3].tolist(),'object_center_F20':obj[20,:3,3].tolist(),'support_z_m':.41861},indent=2))
