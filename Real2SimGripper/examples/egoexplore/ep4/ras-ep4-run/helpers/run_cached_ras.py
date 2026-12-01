from argparse import Namespace
from pathlib import Path
import hashlib
import json
import os
import sys

import trimesh

import mainv3 as ras


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    source, out = map(Path, sys.argv[1:])
    import numpy as np
    with np.load(os.environ['RAS_FROZEN_MAP']) as data:
        frames = data['source_frames'].tolist()
    categories = {'table': 'supported by floor', 'chair': 'supported by floor',
                  'small black case': 'held by hand'}
    out.mkdir(parents=True, exist_ok=True)
    stage1 = out/f'scene_{source.stem}_stage1.json'
    stage1.write_text(json.dumps({'source': str(source), 'categories_and_relations': categories,
                                 'provenance': 'manual labels from the same source video'}, indent=2)+'\n')
    ras.run_stage1 = lambda *_a, **_k: (str(stage1), categories)
    generated_cache = out/'all_instances_stage3_generated.pkl'
    original_generator = ras.generate_3d_asset_in_subprocess
    def cached_generator(*args, **kwargs):
        cache_path = os.environ.get('RAS_GENERATED_CACHE')
        if cache_path and Path(cache_path).is_file():
            import pickle
            with open(cache_path, 'rb') as stream:
                return pickle.load(stream)
        result = original_generator(*args, **kwargs)
        import pickle
        with generated_cache.open('wb') as stream:
            pickle.dump(result, stream, protocol=5)
        return result
    ras.generate_3d_asset_in_subprocess = cached_generator
    resume = os.environ.get('RAS_STAGE2_CACHE')
    if resume:
        import pickle
        import shutil
        from cached_map import load_cached

        stage2 = Path(resume)
        # Read only the cache this controlled RAS run created from this source.
        with (stage2/'_pre_dedup_masks.pkl').open('rb') as stream:
            cache = pickle.load(stream)
        selected = {'table': [cache['all_masks']['table'][0]],
                    'chair': [cache['all_masks']['chair'][0]],
                    'small black case': cache['all_masks']['small black case']}
        for name in ('color', 'depth', 'extrinsics'):
            if not (out/name).exists():
                (out/name).symlink_to(stage2/name, target_is_directory=True)
        for name in ('coordinate_alignment.json', 'intrinsic.txt', 'point_cloud.ply'):
            if not (out/name).exists():
                (out/name).symlink_to(stage2/name)
        # Keep only the two verified furniture instances in the dedup cache
        # read by RAS's subsequent point-cloud rescale routine.
        with (out/'_pre_dedup_masks.pkl').open('wb') as stream:
            pickle.dump(dict(cache, all_masks=selected), stream, protocol=5)
        predictions = load_cached()
        room = json.loads((stage2/'coordinate_alignment.json').read_text())
        predictions = ras.align_vggt_predictions(predictions, np.array(room['R']), np.array(room['t']))
        if not np.allclose(cache['world_points'], predictions['world_points'], equal_nan=True):
            raise ValueError('Restored map differs from saved segmentation map')
        print(f'Resuming Stage3 from {stage2}; selected table 0 and chair 0', flush=True)
        ras.run_stage2 = lambda *_a, **_k: (predictions, selected, [], [])
    ras.main(Namespace(input_video=str(source), output_path=str(out), max_frames=32, max_frames_stage1=10,
                       vggt_model='vggt_omega', vlm_checkpoint=os.environ['RAS_VLM_DIR'],
                       enable_stage4=False, enable_stage5=False, enable_stage6=False,
                       enable_physics_validation=False, physics_sim_steps=300))
    glb = out/'final_scene.glb'
    gltf = trimesh.load(glb, force='scene', process=False)
    nodes = list(gltf.graph.nodes_geometry)
    supports = {k: [n for n in nodes if n.startswith(k + '_')] for k in ('table', 'chair')}
    if not supports['table']:
        raise ValueError(f'Table required, GLB nodes: {nodes}')
    supports['chair'] = supports['chair'] or []
    manifest = dict(source_sha256=sha(source), final_scene_sha256=sha(glb), extrinsic_source_frames=frames,
                    support_nodes=supports, dynamic_nodes=[n for n in nodes if n.startswith('small black case_')],
                    stage1='manual category prompts from the source')
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
