#!/usr/bin/env python3
"""Run one exact-source-frame AGILE HOI refinement with object z-buffer contact enabled."""
import json
import os
import sys
from pathlib import Path

import torch

AGILE = Path('/cto_studio/linzhengan/mano_ws/AGILE')
sys.path.insert(0, str(AGILE))
from optimization.config.config import Config
from optimization.pipelines.trainer import Runner

root = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
run_dir = root / 'examples/egoexplore/ep5/hoi-contact-source-audit.7d3nkz/agile_f467_contact'
values = json.loads((AGILE / 'configs/ho3d.json').read_text())
values.update(
    data_dir=str(run_dir / 'seq'),
    result_dir=str(run_dir / 'opt_result'),
    mano_model_path=str(AGILE / 'data/MANO'),
    start_frame=0,
    end_frame=-1,
    hold_mode=True,
    hold_mode_interval=1,
    optimize_object_scale=False,
    initial_object_scale=1.0,
    object_contact_loss=True,
    hand_contact_loss=False,
)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
print(json.dumps({
    'data_dir': values['data_dir'],
    'result_dir': values['result_dir'],
    'source_frame': 467,
    'hand_side': 'right',
    'object_contact_loss': values['object_contact_loss'],
    'hand_contact_loss': values['hand_contact_loss'],
    'contact_iterations': [values['contact_from_iter'], values['contact_until_iter']],
    'object_mask_loss': values['object_mask_loss'],
    'ho_relpose_loss': values['ho_relpose_loss'],
    'first_frame_ho_relpose_active': False,
    'object_scale_frozen': not values['optimize_object_scale'],
    'memory_fraction': 0.25,
    'gpu_visible': torch.cuda.is_available(),
}, indent=2), flush=True)
Runner(Config(**values)).train()
