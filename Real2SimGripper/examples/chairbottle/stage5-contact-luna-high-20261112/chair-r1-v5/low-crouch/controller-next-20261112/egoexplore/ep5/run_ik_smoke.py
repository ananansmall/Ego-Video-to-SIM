from pathlib import Path
import sys,numpy as np,json
repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
out=Path(__file__).resolve().parent
src=out/'ef3r_right_targets.npz'
with np.load(src,allow_pickle=True) as z:
    data={k:(z[k][:90].copy() if z[k].ndim and len(z[k])==276 else z[k].copy()) for k in z.files}
targets=out/'targets_prefix90.npz';np.savez_compressed(targets,**data)
sys.path.insert(0,str(repo/'scripts/compat'))
import cb_large_range_sim as cb
cb.LR_RESULTS_DIR=str(out/'ik_results');cb.LR_DEMO_DIR=str(out/'demo')
cb.main(stride=1,ik_only=True,wbc=True,use_yaw=True,smooth=False,targets=str(targets),name='ego_ep5_mocap_prefix90')
