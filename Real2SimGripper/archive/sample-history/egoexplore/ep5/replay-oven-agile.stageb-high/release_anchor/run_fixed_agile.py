from pathlib import Path
import json
import sys

import numpy as np

root=Path(__file__).resolve().parent
agile=Path('/cto_studio/linzhengan/mano_ws/AGILE')
sys.path.insert(0,str(agile))
from optimization.config.config import Config
from optimization.pipelines.trainer import Runner

class FixedObjectRunner(Runner):
    def align_object_to_hand(self, frame_id, object_R, object_t):
        pass

values=json.loads((agile/'configs/ho3d.json').read_text())
values.update(data_dir=str(root/'seq'),mano_model_path=str(agile/'data/MANO'),result_dir=str(root/'opt_result'),
              start_frame=0,hold_mode=True,hold_mode_interval=1,optimize_object_scale=False,initial_object_scale=1.,
              object_rot_lr=0.,object_trans_lr=0.,object_pose_from_last_frame=False,recover_object_pose_from_mask=False,
              object_max_iter_first_frame=4,object_max_iter_per_frame=4,hand_max_iter_per_frame=60,
              object_feature_loss=False,hand_contact_loss=False,object_contact_loss=False,ho_relpose_loss=False,
              hand_2d_joints_loss=True,hand_mask_loss=True,visualize_optimization=False)
runner=FixedObjectRunner(Config(**values))
runner.train()
p=np.load(root/'opt_result/aligned/object_poses.npz')
before=np.loadtxt(root/'seq/object_pose/ob_in_cam/000000.txt')
after=p['object_poses_in_cam'][0]
assert np.max(np.abs(before-after))<2e-5,(before,after)
print('F584 fixed seated pose verified',float(np.max(np.abs(before-after))))
