#!/usr/bin/env python3
"""Run AGILE optimization on one prepared sequence (any dataset).

Mirrors optimization/run_ho3d.py but for non-HO3D scenes: base
configs/ho3d.json values with the caller's data/mano/result paths.
"""
import json
import os
import sys
from pathlib import Path

PROJECT = Path(os.environ['AGILE_ROOT']).resolve()
CALLER = Path(os.environ.get('AGILE_CALLER_DIR', Path.cwd()))
sys.path.insert(0, str(PROJECT))

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=Path, help='preserved optimization preset')
parser.add_argument('--data-dir', required=True, type=lambda value: str((CALLER / value).resolve()))
parser.add_argument('--result-dir', required=True, type=lambda value: str((CALLER / value).resolve()))
parser.add_argument('--mano-path', default=os.environ.get('HO3D_MANO_ROOT', str(PROJECT / 'data/MANO')))
parser.add_argument('--start-frame', type=int, default=10,
                    help='contact anchor frame index (0-based) used to initialise object tracking')
parser.add_argument('--hold-interval', type=int, default=None,
                    help='only optimise every Nth frame (hold_mode_interval); 1 uses all frames')
parser.add_argument('--raster-size', type=int, default=None, help='rasterization_image_size')
parser.add_argument('--faces-per-pixel', type=int, default=None, help='rasterization_faces_per_pixel')
parser.add_argument('--freeze-object-scale', action='store_true',
                    help='keep the FoundationPose object scale (optimize_object_scale=false); '
                         'prevents the scale drifting away from a good FP initialisation')
parser.add_argument('--object-depth-loss', action='store_true',
                    help='enable object_depth_loss so the object cannot drift in depth')
parser.add_argument('--object-scale-soft-anchor', type=float, default=None, metavar='LAMBDA',
                    help='let the object scale be optimised but pull it back to initial_object_scale '
                         'with an L2 penalty of weight LAMBDA (e.g. 1.0 for ~+-10%%)')
parser.add_argument('--dry-run', action='store_true')
args = parser.parse_args()

preset = CALLER / args.config if args.config else PROJECT / 'configs/ho3d.json'
values = json.loads(preset.read_text())
overrides = dict(
    data_dir=args.data_dir,
    mano_model_path=str((CALLER / args.mano_path).resolve()),
    result_dir=args.result_dir,
    start_frame=args.start_frame,
)
if args.hold_interval is not None:
    overrides['hold_mode'] = True
    overrides['hold_mode_interval'] = args.hold_interval
if args.raster_size is not None:
    overrides['rasterization_image_size'] = args.raster_size
if args.faces_per_pixel is not None:
    overrides['rasterization_faces_per_pixel'] = args.faces_per_pixel
    overrides['rasterization_max_faces_per_bin'] = 40 * args.faces_per_pixel
if args.freeze_object_scale:
    overrides['optimize_object_scale'] = False
    overrides['initial_object_scale'] = 1.0
if args.object_depth_loss:
    overrides['object_depth_loss'] = True
if args.object_scale_soft_anchor is not None:
    overrides['optimize_object_scale'] = True
    overrides['object_scale_reg_loss'] = True
    overrides['object_scale_reg_lambda'] = args.object_scale_soft_anchor
    overrides['initial_object_scale'] = 1.0
values.update(**overrides)

if __name__ == '__main__':
    import sys
    if args.dry_run or '--dry-run' in sys.argv:
        print(json.dumps(values, indent=2))
        sys.exit(0)
    from optimization.config.config import Config
    from optimization.pipelines.trainer import Runner

    Runner(Config(**values)).train()
