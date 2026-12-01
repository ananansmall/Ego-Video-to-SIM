from pathlib import Path
import shutil, sys, json
import numpy as np
repo=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
out=repo/'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/pot'
src=repo/'dataset/pot_carry/robot/targets.npz'
obj=Path('/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pot_carry/object_instance.npz')
with np.load(src,allow_pickle=False) as z:
    arrays={k:(z[k][:270].copy() if z[k].ndim and len(z[k])==397 else z[k].copy()) for k in z.files}
target=out/'targets_prefix270.npz'
np.savez_compressed(target,**arrays)
objcopy=out/'object_instance.npz';shutil.copy2(obj,objcopy)
sys.path.insert(0,str(repo/'scripts/compat'))
import cb_large_range_sim as cb
cb.LR_RESULTS_DIR=str(out/'results');cb.LR_DEMO_DIR=str(out/'demo')
(out/'run_config.json').write_text(json.dumps({'source_targets':str(src),'source_object':str(obj),'frames':270,'baseline_config':json.load(open(repo/'results/large_range/pot_carry_large_range.json'))['config'],'run_kwargs':{'stride':1,'wbc':True,'w_base':3.0,'base_range':1.0,'use_yaw':True,'smooth':False,'re_resolve':False,'w_cont':3.0,'w_bcont':5.0,'base_smooth':9,'post_win':11,'object_physics':True,'phys_only':True}},indent=2)+'\n')
cb.main(stride=1,wbc=True,w_base=3.0,base_range=1.0,use_yaw=True,smooth=False,re_resolve=False,w_cont=3.0,w_bcont=5.0,base_smooth=9,post_win=11,object_npz=str(objcopy),object_physics=False,targets=str(target),name='pot_carry_follow_prefix270',phys_only=True)
