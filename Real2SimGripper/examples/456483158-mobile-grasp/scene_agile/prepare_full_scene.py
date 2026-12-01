"""Register a ReplicateAnyScene final_scene.glb to the frozen 456 targets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024*1024), b''):
        digest.update(block)
    return digest.hexdigest()


def w2c_to_c2w(extrinsics):
    rotations = np.swapaxes(extrinsics[:, :3, :3], 1, 2)
    return rotations, -np.einsum('nij,nj->ni', rotations, extrinsics[:, :3, 3])


def alignment(ras, frames, world_rotations, world_centers):
    rotations, centers = w2c_to_c2w(ras)
    R = Rotation.from_matrix(world_rotations @ np.swapaxes(rotations, 1, 2)).mean().as_matrix()
    rc = centers @ R.T
    x, y = rc - rc.mean(0), world_centers - world_centers.mean(0)
    if np.sum(x*x) < 1e-6:
        raise ValueError('Matched source camera centers do not determine scale')
    scale = np.sum(x*y) / np.sum(x*x)
    t = (world_centers - scale*rc).mean(0)
    pos = np.linalg.norm(scale*rc + t - world_centers, axis=1)
    ang = np.degrees(Rotation.from_matrix(np.swapaxes(world_rotations, 1, 2) @ R @ rotations).magnitude())
    if scale <= 0 or np.quantile(pos, .95) > .025 or np.quantile(ang, .95) > 2.5:
        raise ValueError(f'RAS camera registration failed: {scale=:.3f}, '
                         f'p95 center {np.quantile(pos,.95)*1000:.1f} mm, p95 angle {np.quantile(ang,.95):.1f} deg')
    # RAS mainv3.save_final_glb explicitly exports z-up world as glTF y-up.
    gltf_to_ras = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale*R@gltf_to_ras, t
    return T, dict(scale=float(scale), source_frames=frames.tolist(),
                   center_p95_mm=float(np.quantile(pos, .95)*1000),
                   angle_p95_deg=float(np.quantile(ang, .95)))


def support_height(mesh, xy):
    triangles = mesh.triangles
    a, b, c = np.moveaxis(triangles, 1, 0)
    edge_b, edge_c, point = b-a, c-a, xy-a[:, :2]
    area = edge_b[:, 0]*edge_c[:, 1] - edge_b[:, 1]*edge_c[:, 0]
    facing = (mesh.face_normals[:, 2] > .80) & (np.abs(area) > 1e-12)
    safe = np.where(facing, area, 1.)
    u = (point[:, 0]*edge_c[:, 1] - point[:, 1]*edge_c[:, 0])/safe
    v = (edge_b[:, 0]*point[:, 1] - edge_b[:, 1]*point[:, 0])/safe
    valid = facing & (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
    heights = (a[:, 2] + u*edge_b[:, 2] + v*edge_c[:, 2])[valid]
    if not len(heights):
        raise ValueError(f'No reconstructed upward support beneath {xy.tolist()}')
    # A lower shelf cannot hide a surface intersecting the case footprint.
    return float(heights.max())


def fit_support(parts, xy, expected_z):
    """Use the same-source depth surface to register the textured furniture."""
    mesh = trimesh.util.concatenate(parts)
    offsets = np.array([(x, y) for x in (-.02, 0., .02) for y in (-.02, 0., .02)])
    heights = np.array([support_height(mesh, xy+offset) for offset in offsets])
    design = np.c_[offsets, np.ones(len(offsets))]
    slope_x, slope_y, original_z = coeff = np.linalg.lstsq(design, heights, rcond=None)[0]
    error = float(np.max(np.abs(design @ coeff-heights)))
    if error > .003:
        raise ValueError(f'Reconstructed support near {xy.tolist()} is not planar: {error*1000:.1f} mm')
    normal = np.array([-slope_x, -slope_y, 1.])
    normal /= np.linalg.norm(normal)
    rotation, _ = Rotation.align_vectors([[0., 0., 1.]], [normal])
    tilt = float(np.degrees(rotation.magnitude()))
    if tilt > 15.:
        raise ValueError(f'Reconstructed support near {xy.tolist()} is tilted by {tilt:.1f} deg')
    rigid = np.eye(4)
    rigid[:3, :3] = rotation.as_matrix()
    rigid[:3, 3] = np.r_[xy, expected_z] - rotation.apply(np.r_[xy, original_z])
    for part in parts:
        part.apply_transform(rigid)
    mesh = trimesh.util.concatenate(parts)
    z = support_height(mesh, xy)
    if abs(z-expected_z) > .003:
        raise ValueError(f'After depth alignment, support near {xy.tolist()} differs by {(z-expected_z)*1000:.1f} mm')
    return mesh, dict(z_m=z, frozen_map_z_m=expected_z, original_plane_z_m=float(original_z),
                      plane_shift_z_mm=float((expected_z-original_z)*1000), plane_rotation_deg=tilt,
                      plane_fit_max_error_mm=error*1000, query_xy_m=xy.tolist(), bounds_m=mesh.bounds.tolist(),
                      world_rigid_transform=rigid.tolist())


def prepare(args):
    ras = args.ras.resolve()
    glb = ras/'final_scene.glb'
    manifest = json.loads((ras/'source_manifest.json').read_text())
    if manifest['source_sha256'] != sha256(args.video) or manifest['final_scene_sha256'] != sha256(glb):
        raise ValueError('The RAS scene manifest does not match the source video and final GLB')
    package = args.output/'refined'
    source = args.frozen/'refined'
    meta = json.loads((source/'geometry.json').read_text())
    with np.load(args.map) as data:
        map_frames = data['source_frames']
        map_ext = data['w2c']
    map_sha = meta.get('map_sha256')
    if map_sha is None:
        baseline_asset = Path(meta['finish_456']['scene_asset'])
        map_sha = json.loads((baseline_asset/'video_scene.json').read_text())['map_sha256']
    if sha256(args.map) != map_sha or not np.array_equal(map_frames, meta['ras_map_frames']):
        raise ValueError('The map is not the one used for the frozen retarget')
    matched = [(i, frame) for i, frame in enumerate(manifest['extrinsic_source_frames']) if frame in map_frames]
    if len(matched) < 4 or len({frame for _, frame in matched}) != len(matched):
        raise ValueError('Need at least four distinct source-frame matches for RAS camera registration')
    indices, frames = np.asarray(matched).T
    ext = np.array([np.loadtxt(ras/'extrinsics'/f'{i}.txt') for i in indices])
    map_r, map_c = w2c_to_c2w(map_ext[np.searchsorted(map_frames, frames)])
    R = np.array(meta['scene_rotation'])
    world_r = R @ map_r
    world_c = float(meta['scene_scale'])*(map_c@R.T)+meta['scene_translation']
    T, registration = alignment(ext, frames, world_r, world_c)

    original = trimesh.load(glb, force='scene', process=False)
    aligned = trimesh.Scene()
    visuals = {}
    colliders = {'table': [], 'chair': []}
    node_roles = {node: label for label, nodes in manifest['support_nodes'].items() for node in nodes}
    excludes = set(manifest['dynamic_nodes']) | {'grid_z0'}
    if (set(manifest['support_nodes']) != set(colliders) or not node_roles
            or not (set(node_roles) | set(manifest['dynamic_nodes'])).issubset(original.graph.nodes_geometry)
            or set(node_roles) & excludes):
        raise ValueError('The manifest must identify distinct static furniture and dynamic GLB nodes')
    for node in original.graph.nodes_geometry:
        if node in excludes:
            continue
        pose, mesh_name = original.graph[node]
        mesh = original.geometry[mesh_name]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        mesh = mesh.copy().apply_transform(T @ pose)
        visuals[node] = mesh
        if node in node_roles:
            colliders[node_roles[node]].append(mesh)
    if not all(colliders.values()):
        raise ValueError('The original final_scene.glb must contain both table and chair meshes')

    with np.load(source/'paired_targets.npz') as data:
        object_poses = data['T_world_object'][[0, -1]]
    case = trimesh.load(source/'case_metric.obj', force='mesh', process=False)
    new_supports = {}
    surface_evidence = {}
    for (name, parts), case_pose in zip(colliders.items(), object_poses, strict=True):
        support = meta['supports'][name]
        mesh, evidence = fit_support(parts, case_pose[:2, 3], support['center'][2])
        z = evidence['z_m']
        new_supports[name] = dict(support, center=[*support['center'][:2], z])
        colliders[name] = mesh
        endpoint = 'initial' if name == 'table' else 'final'
        case_bottom = np.min(case.vertices @ case_pose[2, :3]) + case_pose[2, 3]
        meta[f'{endpoint}_case_bottom_above_{name}_mm'] = float((case_bottom-z)*1000)
        surface_evidence[name] = evidence
    for node, mesh in visuals.items():
        aligned.add_geometry(mesh, node_name=node)

    assets = args.output/'scene_assets'
    assets.mkdir(parents=True, exist_ok=False)
    aligned.export(assets/'final_scene_world.glb')
    for name, mesh in colliders.items():
        mesh.export(assets/f'{name}.obj')
    meta['supports'] = new_supports
    meta['finish_456']['scene_asset'] = str(assets.resolve())
    meta['finish_456']['physical_scene'] = 'ReplicateAnyScene final_scene.glb registered to frozen targets'
    meta['full_scene'] = dict(registration, source_sha256=manifest['source_sha256'],
                              ras_final_glb_sha256=manifest['final_scene_sha256'], support_nodes=manifest['support_nodes'],
                              world_from_gltf=T.tolist(), supports=surface_evidence, files={p.name: sha256(p) for p in assets.iterdir()})
    shutil.copytree(source, package)
    (package/'geometry.json').write_text(json.dumps(meta, indent=2)+'\n')
    assert sha256(source/'paired_targets.npz') == sha256(package/'paired_targets.npz')
    print(json.dumps(meta['full_scene'], indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ras','video','map','frozen','output'):
        p.add_argument(name,type=Path)
    prepare(p.parse_args())
