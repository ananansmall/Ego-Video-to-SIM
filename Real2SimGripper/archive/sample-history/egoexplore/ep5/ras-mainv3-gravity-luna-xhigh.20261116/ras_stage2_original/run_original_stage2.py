import json
from pathlib import Path
import numpy as np
import mainv3
video = "/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4"
out = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep5/ras-mainv3-gravity-luna-xhigh.20261116/ras_stage2_original")
prediction, masks, wall_masks, floor_masks = mainv3.run_stage2(
    video, str(out), {}, max_frames=40, vggt_model_type="vggt_omega",
    vlm_checkpoint="/cto_studio/linzhengan/3d_ws/models/Qwen3.8-27B",
)
np.savez(out / "source_frame_ids.npz", source_frames=prediction["source_frames"])
summary = {
    "entrypoint": "mainv3.run_stage2",
    "object_inventory": [],
    "source_video": video,
    "source_frames": prediction["source_frames"].tolist(),
    "world_points_shape": list(prediction["world_points"].shape),
    "color_shape": list(prediction["colors"].shape),
    "wall_mask_count": len(wall_masks),
    "floor_mask_count": len(floor_masks),
    "object_mask_categories": list(masks),
    "stage2_only": True,
}
(out / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
