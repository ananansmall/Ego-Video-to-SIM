#!/usr/bin/env python3
"""Build a Chairbottle-only white-chair translation variant from a frozen package."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def world_bounds(scene, node):
    matrix, geometry = scene.graph[node]
    vertices = np.asarray(scene.geometry[geometry].vertices)
    world = (matrix[:3, :3] @ vertices.T).T + matrix[:3, 3]
    return np.stack((world.min(axis=0), world.max(axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-package', required=True, type=Path)
    ap.add_argument('--output-package', required=True, type=Path)
    ap.add_argument('--support', choices=('white_plastic_chair',), default='white_plastic_chair')
    ap.add_argument('--dx-mm', type=float, default=50.)
    ap.add_argument('--dy-mm', type=float, default=0.)
    args = ap.parse_args()
    source, output = args.source_package.resolve(), args.output_package.resolve()
    if output.exists():
        raise FileExistsError(output)
    geometry_path = source / 'geometry.json'
    original_geometry_bytes = geometry_path.read_bytes()
    source_geometry_sha = hashlib.sha256(original_geometry_bytes).hexdigest()
    source_pair_sha = sha(source / 'paired_targets.npz')
    geometry = json.loads(original_geometry_bytes)
    if geometry.get('source_video') != 'chairbottle.mp4' or args.support not in geometry.get('supports', {}):
        raise ValueError('runner supports only the frozen Chairbottle package and white_plastic_chair')
    delta = np.array([args.dx_mm, args.dy_mm, 0.], dtype=float) / 1000.
    if not np.isfinite(delta).all() or np.linalg.norm(delta[:2]) <= 0:
        raise ValueError('layout translation must be finite and nonzero')
    shutil.copytree(source, output)

    support = args.support
    support_data = geometry['supports'][support]
    actor = support_data['source_actor']
    support_mesh_path = output / support_data['collision_mesh']
    collision = trimesh.load(str(support_mesh_path), force='mesh', process=False)
    collision_bounds_before = collision.bounds.copy()
    collision.apply_translation(delta)
    collision.export(support_mesh_path)
    collision_bounds_after = collision.bounds.copy()
    if not np.allclose(collision_bounds_after - collision_bounds_before, np.broadcast_to(delta, (2, 3)), atol=1e-6, rtol=0):
        raise AssertionError('collision support translation mismatch')
    support_data['center'] = (np.asarray(support_data['center'], float) + delta).tolist()

    scene_path = output / geometry['scene_visual']
    scene = trimesh.load(str(scene_path), force='scene', process=False)
    matrix, visual_geometry = scene.graph[actor]
    owners = []
    for node in scene.graph.nodes:
        try:
            if scene.graph[node][1] == visual_geometry:
                owners.append(node)
        except (KeyError, ValueError):
            pass
    if owners != [actor]:
        raise ValueError(f'visual geometry is shared or aliased: {owners}')
    before_bounds = world_bounds(scene, actor)
    local_delta = np.linalg.solve(matrix[:3, :3], delta)
    scene.geometry[visual_geometry].apply_translation(local_delta)
    scene.export(scene_path)
    rendered = trimesh.load(str(scene_path), force='scene', process=False)
    after_bounds = world_bounds(rendered, actor)
    if not np.allclose(after_bounds - before_bounds, np.broadcast_to(delta, (2, 3)), atol=1e-5, rtol=0):
        raise AssertionError('visual support translation mismatch')

    pair_path = output / 'paired_targets.npz'
    with np.load(pair_path, allow_pickle=False) as loaded:
        pair = {key: loaded[key].copy() for key in loaded.files}
    support_ids = pair['support_ids'].astype(str)
    rows = np.flatnonzero(support_ids == support)
    if not len(rows) or not np.all(np.diff(rows) == 1):
        raise ValueError('destination target rows must be one contiguous support interval')
    local_before = np.linalg.solve(pair['T_world_object'][rows], pair['T_world_pad'][rows])
    changed_fields = []
    for key in ('T_world_object', 'T_world_pad', 'T_world_gripper', 'T_world_pad_retarget'):
        if key in pair:
            pair[key][rows, :3, 3] += delta
            changed_fields.append(key)
    if 'base_reference_se2' in pair:
        pair['base_reference_se2'][rows, :2] += delta[:2]
        changed_fields.append('base_reference_se2')
    local_after = np.linalg.solve(pair['T_world_object'][rows], pair['T_world_pad'][rows])
    if not np.allclose(local_before, local_after, atol=1e-9, rtol=0):
        raise AssertionError('world shift changed the grasp transform')

    collision_sha = sha(support_mesh_path)
    scene_sha = sha(scene_path)
    geometry['layout_variant'] = {
        'fixture_id': 'chairbottle',
        'parent_pair_sha256': source_pair_sha,
        'parent_geometry_sha256': source_geometry_sha,
        'source_video_sha256': geometry['source_video_sha256'],
        'support_id': support,
        'world_translation_m': delta.tolist(),
        'target_rows': rows.tolist(),
        'target_source_frames': pair['src_frames'][rows].astype(int).tolist(),
        'changed_pair_fields': changed_fields,
        'variant_collision_mesh_sha256': collision_sha,
        'variant_scene_visual_sha256': scene_sha,
        'source_video_and_source_axis_unchanged': True,
        'variant_targets_are_derived_not_source_truth': True,
    }
    geometry_path = output / 'geometry.json'
    geometry_path.write_text(json.dumps(geometry, indent=2, allow_nan=False) + '\n')
    geometry_sha = sha(geometry_path)
    if 'spatial_geometry_sha256' in pair:
        pair['spatial_geometry_sha256'] = np.asarray(geometry_sha)
    np.savez_compressed(pair_path, **pair)
    pair_sha = sha(pair_path)
    manifest_path = output / 'agile_pair_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest['pair_sha256'] = pair_sha
        manifest['layout_variant_parent_pair_sha256'] = source_pair_sha
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    report = {
        'fixture_id': 'chairbottle', 'support_id': support,
        'parent_pair_sha256': source_pair_sha, 'parent_geometry_sha256': source_geometry_sha,
        'variant_pair_sha256': pair_sha, 'variant_geometry_sha256': geometry_sha,
        'variant_collision_mesh_sha256': collision_sha, 'variant_scene_visual_sha256': scene_sha,
        'world_translation_m': delta.tolist(), 'target_rows': [int(rows[0]), int(rows[-1])],
        'target_source_frames': [int(pair['src_frames'][rows[0]]), int(pair['src_frames'][rows[-1]])],
        'changed_pair_fields': changed_fields, 'source_video_and_source_axis_unchanged': True,
        'variant_targets_are_derived_not_source_truth': True,
    }
    (output.parent / 'variant_manifest_portable.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()