import sys
from pathlib import Path
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
out=root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112/wrist-side-offset-rerun"
sys.path.insert(0,str(root/"scripts/compat"));sys.path.insert(0,str(out))
import cb_large_range_sim_wrist as cb
cb.LR_RESULTS_DIR=str(out/"results");cb.LR_DEMO_DIR=str(out/"demo")
cb.main(stride=1,ik_only=False,wbc=True,use_yaw=True,smooth=False,targets=str(root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/targets_full276.npz"),name="ego_ep5_registered_camera_fit",object_npz=str(root/"examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112/registered_inputs/object_instance_registered.npz"),object_physics=True,grip_mode="states",clock_mode="source",legacy_physics=False)

