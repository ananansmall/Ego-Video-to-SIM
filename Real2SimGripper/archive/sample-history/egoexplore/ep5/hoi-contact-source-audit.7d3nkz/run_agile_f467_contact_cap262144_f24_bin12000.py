#!/usr/bin/env python3
"""Run one exact-source F467 AGILE refinement with bounded pixels and complete face bins."""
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
    result_dir=str(run_dir / 'opt_result_cap262144_f24_bin12000_gpu6'),
    mano_model_path=str(AGILE / 'data/MANO'),
    start_frame=0,
    end_frame=-1,
    hold_mode=True,
    hold_mode_interval=1,
    optimize_object_scale=False,
    initial_object_scale=1.0,
    object_contact_loss=True,
    hand_contact_loss=False,
    rasterization_image_size=384,
    rasterization_faces_per_pixel=24,
    rasterization_max_faces_per_bin=12000,
)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.22, 0)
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
    'rasterization_image_size': values['rasterization_image_size'],
    'rasterization_faces_per_pixel': values['rasterization_faces_per_pixel'],
    'rasterization_max_faces_per_bin': values['rasterization_max_faces_per_bin'],
    'render_max_pixels': int(os.environ.get('AGILE_RENDER_MAX_PIX', '0') or 0),
    'dino_model_path': os.environ.get('DINO_MODEL_PATH'),
    'mano_model_path': values['mano_model_path'],
    'hf_hub_offline': os.environ.get('HF_HUB_OFFLINE'),
    'transformers_offline': os.environ.get('TRANSFORMERS_OFFLINE'),
    'memory_fraction': 0.22,
    'gpu_visible': torch.cuda.is_available(),
}, indent=2), flush=True)

runner = Runner(Config(**values))
# AGILE's post-object hand-alignment stage creates a scale optimizer even when
# optimize_object_scale=False; freeze the requested fixed metric scale there too.
runner.optimized_obj_scale.requires_grad_(False)
print(json.dumps({
    'fixed_object_scale_requires_grad': runner.optimized_obj_scale.requires_grad,
    'fixed_object_scale_initial_value': runner.optimized_obj_scale.detach().cpu().tolist(),
}), flush=True)

original_render = runner.scene_renderer.render
logged_shapes = set()

def audited_render(cameras, image_height, image_width, include_objects=None, *args, **kwargs):
    key = (int(image_height), int(image_width), tuple(include_objects or ()))
    if key not in logged_shapes:
        logged_shapes.add(key)
        print(json.dumps({
            'actual_scene_renderer_height': int(image_height),
            'actual_scene_renderer_width': int(image_width),
            'faces_per_pixel': runner.scene_renderer.cfg.rasterization_faces_per_pixel,
            'max_faces_per_bin': runner.scene_renderer.cfg.rasterization_max_faces_per_bin,
            'included_objects': list(include_objects or ()),
            'render_max_pixels_env': os.environ.get('AGILE_RENDER_MAX_PIX', '0'),
        }), flush=True)
    return original_render(cameras, image_height, image_width, include_objects, *args, **kwargs)

runner.scene_renderer.render = audited_render
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats(0)
try:
    runner.train()
finally:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize(0)
            print(json.dumps({
                'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(0),
                'cuda_current_allocated_bytes': torch.cuda.memory_allocated(0),
                'cuda_current_reserved_bytes': torch.cuda.memory_reserved(0),
            }), flush=True)
        except Exception as exc:
            print('CUDA_MEMORY_TELEMETRY_ERROR', repr(exc), flush=True)
