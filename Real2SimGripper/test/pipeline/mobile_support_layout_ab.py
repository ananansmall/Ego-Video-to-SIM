#!/usr/bin/env python3
"""Run a local SAPIEN support-placement A/B from frozen mobile-suite evidence."""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien
import trimesh


def asset(package, name):
    path = Path(name)
    return path if path.is_absolute() else package / path


def placement_metrics(raw):
    return {
        'passed': raw['passed'],
        'bearing_substeps_last_250': raw['final_second_supported_steps'],
        'delta_z_mm': raw['delta_z_mm'],
        'xy_drift_mm': raw['xy_displacement_mm'],
        'rotation_change_deg': raw['rotation_change_deg'],
        'first_step_contact_penetration_mm': raw['first_step_contact_penetration_mm'],
        'final_second_span_mm': raw['final_second_span_mm'],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', required=True, type=Path, help='Real2SimGripper checkout')
    ap.add_argument('--evidence', required=True, type=Path, help='episode evidence directory')
    ap.add_argument('--out', required=True, type=Path, help='new output directory')
    ap.add_argument('--case', default='456')
    args = ap.parse_args()
    repo, evidence, outdir = args.repo.resolve(), args.evidence.resolve(), args.out.resolve()
    sys.path.insert(0, str(repo))
    from pipeline.validate_mobile_suite import digest, verify_geometry
    from pipeline.agent1.test.checks.check_object_support import trial
    from pipeline.agent3.stage2.replay_multicontact import rg

    suite = json.loads((repo / 'configs/mobile/mobile_suite.json').read_text())
    spec = suite['cases'][args.case]
    package = (repo / spec['package']).resolve()
    verify_geometry(package, spec['geometry_assets_sha256'])
    receipt_path = evidence / 'compose.identity.json'
    trace_path = evidence / 'multicontact_trace.npz'
    verdict_path = evidence / 'verdict.json'
    receipt = json.loads(receipt_path.read_text())['inputs']
    for path, expected in ((trace_path, receipt['trace']['sha256']),
                           (verdict_path, receipt['verdict']['sha256'])):
        if digest(path) != expected:
            raise ValueError(f'evidence hash mismatch: {path}')
    for name, expected in spec['geometry_assets_sha256'].items():
        if receipt['package']['files'][name]['sha256'] != expected:
            raise ValueError(f'historical asset mismatch: {name}')
    for key, filename in (('geometry', 'geometry.json'), ('pair', 'paired_targets.npz')):
        if digest(package / filename) != spec['sha256'][key] or spec['sha256'][key] != receipt['package']['files'][filename]['sha256']:
            raise ValueError(f'frozen package mismatch: {filename}')

    geometry = json.loads((package / 'geometry.json').read_text())
    config = json.loads((repo / suite['physics_config']).read_text())
    span = config.get('verification', {}).get('rest_position_span_mm', 5.) / 1000
    verdict = json.loads(verdict_path.read_text())
    obj = verdict['object_id']
    with np.load(trace_path, allow_pickle=False) as trace, np.load(package / 'paired_targets.npz', allow_pickle=False) as pair:
        if set(pair['object_ids'].astype(str)) != {obj}:
            raise ValueError('trace object differs from frozen pair')
        if str(trace['loaded_pair_sha256']) != spec['sha256']['pair']:
            raise ValueError('loaded pair differs from manifest')
        auth = int(trace['release_event_indices'][0])
        opened = next(i for i in range(auth, len(trace['source_frames'])) if trace['measured_opening'][i])
        support = str(trace['support_ids'][opened])
        if not geometry['supports'][support].get('collision_mesh'):
            raise ValueError(f'{support} requires a world-space collision mesh for this test')
        pose = trace['actual_object'][opened].copy()
        source_frame = int(trace['source_frames'][opened])
        pair_pose = pair['T_world_object'][0].copy()

    outdir.mkdir(parents=True, exist_ok=False)
    support_mesh_path = asset(package, geometry['supports'][support]['collision_mesh'])
    object_mesh_path = asset(package, geometry['objects'][obj]['collision_mesh'])
    support_mesh = trimesh.load(str(support_mesh_path), force='mesh', process=False)
    object_mesh = trimesh.load(str(object_mesh_path), force='mesh', process=False)
    obj_corners = trimesh.bounds.corners(object_mesh.bounds)
    world_corners = (pose[:3, :3] @ obj_corners.T).T + pose[:3, 3]
    obj_x = [float(world_corners[:, 0].min()), float(world_corners[:, 0].max())]
    obj_y = [float(world_corners[:, 1].min()), float(world_corners[:, 1].max())]
    support_bounds = support_mesh.bounds.copy()
    # Move the mesh far enough to clear the measured footprint, including chair edges.
    needed_m = max(0., support_bounds[1, 0] - obj_x[0] + .005)
    shift_m = -math.ceil(needed_m * 100) / 100
    translation = np.array([shift_m, 0., 0.])
    mesh_b = support_mesh.copy()
    mesh_b.apply_translation(translation)
    shifted_mesh_path = outdir / 'support_shifted.obj'
    mesh_b.export(shifted_mesh_path)
    geo_b = copy.deepcopy(geometry)
    geo_b['supports'][support]['collision_mesh'] = str(shifted_mesh_path)
    geo_b['supports'][support]['visual_mesh'] = str(shifted_mesh_path)
    pose_c = pose.copy()
    pose_c[:3, 3] += translation

    A = trial(package, geometry, obj, support, pose, True, span)
    B = trial(package, geo_b, obj, support, pose, True, span)
    C = trial(package, geo_b, obj, support, pose_c, True, span)
    scene = rg.setup_scene(sapien.Engine(), with_ground=False)
    dt_s = float(scene.get_timestep())
    del scene
    gap_mm = 1000 * (obj_x[0] - (float(support_bounds[1, 0]) + shift_m))
    result = {
        'case': args.case, 'object_id': obj, 'support_id': support,
        'scope': 'measured-open placement/support sensitivity replay only; not a complete manipulation round or room-layout change',
        'evidence': {
            'trace_path': os.path.relpath(trace_path, repo), 'trace_sha256': digest(trace_path),
            'verdict_path': os.path.relpath(verdict_path, repo), 'verdict_sha256': digest(verdict_path),
            'compose_identity_path': os.path.relpath(receipt_path, repo),
            'pair_sha256': spec['sha256']['pair'], 'frozen_package': os.path.relpath(package, repo),
            'authorization_row': auth, 'measured_open_row': opened, 'source_frame': source_frame,
            'measured_object_pose_world': pose.tolist(), 'frozen_pair_initial_object_pose_world': pair_pose.tolist(),
        },
        'layout_basis': {
            'object_world_x_footprint_m': obj_x, 'object_world_y_footprint_m': obj_y,
            'support_collision_mesh_bounds_world_m': support_bounds.tolist(),
            'support_shift_world_m': translation.tolist(), 'post_shift_x_clearance_mm': gap_mm,
            'shift_rule': 'clear entire support collision-mesh X AABB from measured object X footprint by 5mm; round outward to 10mm',
            'shifted_collision_mesh': shifted_mesh_path.name,
        },
        'trial_parameters': {
            'sapien_timestep_s': dt_s, 'steps': 500, 'duration_s': 500 * dt_s,
            'rest_span_m': span, 'mass_kg': geometry['objects'][obj]['mass_kg'], 'with_ground': False,
        },
        'results': {
            'A_original_support_object_fixed': placement_metrics(A),
            'B_support_shifted_object_fixed_negative_proof': {
                'passed': B['passed'], 'bearing_substeps_last_250': B['final_second_supported_steps'],
                'first_step_contact_penetration_mm': B['first_step_contact_penetration_mm'],
                'post_shift_full_collision_aabb_clearance_mm': gap_mm,
                'support_x_bounds_overlap_after_shift': bool(gap_mm <= 0),
                'ungrounded_delta_z_mm_diagnostic_only': B['delta_z_mm'],
            },
            'C_object_and_support_common_shift_positive_control': placement_metrics(C),
        },
    }
    result_path = outdir / 'result.json'
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f'RESULT_PATH={result_path}')
    print(f'SCRIPT_SHA256={hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
