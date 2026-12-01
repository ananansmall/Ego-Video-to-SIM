from pathlib import Path
import cb_large_range_sim as cb
out=str(Path.cwd())
cb.LR_RESULTS_DIR=cb.LR_DEMO_DIR=out
cb.main(targets='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chest_kettle/ef3r_right_targets.npz', name='chest_kettle', object_npz='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chest_kettle/object_instance.npz',
        scene_cloud='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chest_kettle/pointcloud/scene_cloud.npz', object_physics=True, w_ori=1.0,
        grip_mode='data', base_interp=True, clock_mode='source')
