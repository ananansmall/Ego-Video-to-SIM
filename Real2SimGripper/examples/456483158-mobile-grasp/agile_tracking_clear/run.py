from pathlib import Path
import cb_large_range_sim as cb
out=str(Path.cwd())
cb.LR_RESULTS_DIR=cb.LR_DEMO_DIR=out
cb.main(targets='/cto_studio/linzhengan/mano_ws/AGILE/output/456483158/agile_right_targets_286.npz', name='agile_tracking_clear', object_npz='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158/object_instance_agile.npz',
        scene_cloud='/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/pickplace_456483158/pointcloud/scene_cloud.npz', object_physics=False, w_ori=1.0,
        grip_mode='data', base_interp=True, clock_mode='source', cloud_follow_only=True)
