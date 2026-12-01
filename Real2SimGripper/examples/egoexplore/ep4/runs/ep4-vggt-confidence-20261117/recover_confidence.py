from pathlib import Path
import json, pickle, sys
import numpy as np
import torch
from mainv3 import (load_vggt_omega_model, vggt_omega_predict, align_vggt_predictions,
                    unload_model, load_sam3_image_model, segment_wall_and_floor)
from src.vggt_omega_predict import load_vggt_omega_frames
old = Path(sys.argv[1])
out = Path(sys.argv[2])
launcher = json.loads((old/'launch.json').read_text())
align = json.loads((old/'ras/coordinate_alignment.json').read_text())
source = launcher['input_video']
frames = load_vggt_omega_frames(source, int(align['n_frames'])).to('cuda')
model=load_vggt_omega_model().to('cuda')
pred=vggt_omega_predict(frames, model)
model=unload_model(model)
del frames
torch.cuda.empty_cache()
aligned=align_vggt_predictions(pred,np.asarray(align['R']),np.asarray(align['t']))
with (old/'ras/_pre_dedup_masks.pkl').open('rb') as stream:
    cache=pickle.load(stream)
old_rgb=np.stack([cache['images_dict'][i] for i in range(len(aligned['colors']))])
assert np.array_equal(old_rgb,aligned['colors']), 'source frame RGB differs'
delta=np.abs(aligned['world_points'][::2,::8,::8] - cache['world_points'][::2,::8,::8])
finite=np.isfinite(delta)
p95=float(np.quantile(delta[finite],.95))
assert p95 < .01, ('coordinate mismatch p95',p95)
meta={'source_video':source,'frames':len(aligned['colors']),'exact_source_pixels':True,
      'aligned_point_component_p95_difference_m':p95,
      'confidence_shape':list(aligned['world_points_conf'].shape),
      'old_run':str(old)}
del cache, old_rgb, delta
with (out/'vggt_stage2_metadata.npz.tmp').open('wb') as stream:
    np.savez_compressed(stream, world_points_conf=aligned['world_points_conf'],
                        extrinsics=aligned['extrinsics'], intrinsic=aligned['intrinsic'],
                        depths=aligned['depths'])
(out/'vggt_stage2_metadata.npz.tmp').replace(out/'vggt_stage2_metadata.npz')
(out/'vggt_identity.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta,flush=True)
mask_model=load_sam3_image_model()
wall_masks,floor_masks=segment_wall_and_floor(aligned['colors'],mask_model)
with (out/'wall_floor_masks.pkl.tmp').open('wb') as stream:
    pickle.dump({'wall_masks':wall_masks,'floor_masks':floor_masks},stream,protocol=5)
(out/'wall_floor_masks.pkl.tmp').replace(out/'wall_floor_masks.pkl')
print('Reconstructed structural segmentation masks',len(wall_masks),len(floor_masks),flush=True)
