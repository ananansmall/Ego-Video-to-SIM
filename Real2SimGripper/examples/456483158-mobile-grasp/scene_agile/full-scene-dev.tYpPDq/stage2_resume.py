from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
needle = '    ras.main(Namespace('
pos = source.index(needle)
hook = '''    resume = os.environ.get('RAS_STAGE2_CACHE')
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
'''
source = source[:pos] + hook + source[pos:]
path.write_text(source)
