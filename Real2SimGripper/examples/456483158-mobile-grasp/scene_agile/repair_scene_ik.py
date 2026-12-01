"""Repair the 456 joint plan in the existing scene coordinates."""
import argparse
from itertools import product
import json
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from finish_456 import arm_info
from replay_paired_scene import bp, build_scene, lrt, package_sha256
from prepare_full_scene import sha256


def collision_points(robot):
    points = []
    box_corners = np.array(list(product((-1, 1), repeat=3)))
    for name in ('right_realsense_link', 'right_gripper_link',
                 'right_gripper_finger_link1', 'right_gripper_finger_link2'):
        link = robot.find_link_by_name(name)
        for shape in link.get_collision_shapes():
            if hasattr(shape, 'half_size'):
                vertices = box_corners * shape.half_size
            else:
                vertices = shape.vertices * shape.scale
            local = shape.local_pose.to_transformation_matrix()
            points.append((link, vertices @ local[:3, :3].T + local[:3, 3]))
    return points


def support_box(data):
    center = np.asarray(data['center']) - [0., 0., .0225]
    half = np.r_[data['half_extents'], .0225]
    return center, half, Rotation.from_euler('z', data['yaw']).as_matrix()


def clearance(points, boxes):
    distances = []
    for link, local in points:
        T = link.get_pose().to_transformation_matrix()
        world = local @ T[:3, :3].T + T[:3, 3]
        for center, half, R in boxes:
            v = np.abs((world - center) @ R) - half
            d = np.linalg.norm(v.clip(min=0.), axis=1) + np.minimum(v.max(axis=1), 0.)
            distances.append(d.min())
    return np.asarray(distances)


def repair(package, previous, output, held_trace):
    original_package = previous.parent.parent/'refined'
    if sha256(original_package/'paired_targets.npz') != sha256(package/'paired_targets.npz'):
        raise ValueError('The repair requires the original frozen target file, byte for byte')
    with np.load(package/'paired_targets.npz') as data:
        poses = data['T_world_pad']
        grip = data['grip']
        frames = data['src_frames']
    meta = json.loads((package/'geometry.json').read_text())
    supports = meta['supports']
    scene_meshes = Path(meta['finish_456']['scene_asset']) if 'full_scene' in meta else None
    scene, robot, _ = build_scene(supports, scene_meshes=scene_meshes)
    arm, limits = arm_info(robot)
    with np.load(previous) as data:
        plan = dict(data)
    if str(plan['package_sha256']) != package_sha256(original_package):
        raise ValueError('The original IK plan does not belong to its paired package')
    if not np.array_equal(frames, plan['source_frames']) or not np.array_equal(arm, plan['arm_joint_indices']):
        raise ValueError('The original IK plan has different frames or joint indices')
    q0 = plan['arm_joint_targets'].copy()
    base0 = plan['base_se2'].copy()
    joints = {j.name: i for i, j in enumerate(robot.active_joints)}
    fingers = [joints[f'right_gripper_finger_joint{i}'] for i in (1, 2)]
    q_full = robot.get_qpos().copy()
    points = collision_points(robot)
    boxes = [support_box(supports[name]) for name in ('table', 'chair')]
    q_lo, q_hi = limits.T
    carry = held_trace is not None
    if carry:
        if scene_meshes is None:
            raise ValueError('Carry clearance requires the registered scene')
        table = trimesh.load(scene_meshes/'table.obj', force='mesh', process=False)
        table_z = supports['table']['center'][2]
        top = table.vertices[abs(table.vertices[:, 2]-table_z) < .018]
        edge_planes = ConvexHull(top[:, :2]).equations
        with np.load(held_trace) as trace:
            grasp = slice(73, 80)
            if (str(trace['package_sha256']) != package_sha256(package)
                    or not np.array_equal(trace['source_frames'], frames)
                    or not np.all(trace['bilateral'][grasp] > 0)):
                raise ValueError('The same-scene measured grasp is required for carry IK')
            held_samples = np.linalg.inv(trace['actual_pad'][grasp]) @ trace['actual_object'][grasp]
        held_R = Rotation.from_matrix(held_samples[:, :3, :3]).mean().as_matrix()
        held_t = np.median(held_samples[:, :3, 3], axis=0)
        body = trimesh.load(package/'case_metric.obj', force='mesh', process=False)
        held_points = body.convex_hull.vertices @ held_R.T + held_t
        smoothing = gaussian_filter1d(q0, sigma=1.8, axis=0)
        depth = np.array([-.003, 0., .003])

        def above_table(world):
            # Widen the observed mesh footprint by the measured lateral drive
            # lag so the arm stays above the edge until physically past it.
            outside = np.max(world[:, :2] @ edge_planes[:, :2].T + edge_planes[:, 2], axis=1)
            return np.maximum(world[:, 2]-table_z, outside-.055).min()

    # The position residual uses the original pad goals with a small secondary
    # correction in the approach window. The guard peaks ahead of F56-58
    # because the drive lags the planned clearance. F185 needs margin for the
    # measured 3.57 degree first-section pitch overshoot.
    for k in np.r_[np.arange(43, 145 if carry else 91), np.arange(173, 195)]:
        pose = poses[k]
        q_full[fingers] = grip[k]
        robot.set_qpos(q_full)
        robot.set_root_pose(bp.se2_pose(*base0[k]))
        torso = slice(6, 9)
        tilt_weight = max(0., min(1., (k-173)/5, (194-k)/5))
        caps = np.deg2rad([11.7-4.2*tilt_weight, 15.7-3.2*tilt_weight, 17.7-2.2*tilt_weight])
        edge = max(0., min(1., (k-43)/4, (67-k)/4))
        pulse = max(0., 1.-abs(k-54)/5.)
        guard = .0065*edge + .014*pulse if k < 68 else 0.

        center_gain = max(0., min(1., (k-62)/6, (90-k)/8))
        # Center the box between the pads after routing above the tabletop.
        # The shift fades back into the existing carry trajectory by F90.
        center_offset = center_gain*np.array([.001, -.011, -.0015])
        lift_guard, smooth_gain = 0., 0.
        preferred = q0[k]
        if carry:
            depth_gain = max(0., min(1., (k-63)/8., (88-k)/6.))
            center_offset += depth_gain*(pose[:3, :3] @ depth)
            if 67 <= k <= 79:
                guard = .0015
            lift_guard = .038 * max(0., min(1., (k-79)/9., (144-k)/7.))
            edge_gain = max(0., min(1., (k-107)/10., (135-k)/10.))
            center_offset[2] += edge_gain*.012
            smooth_gain = max(0., min(1., (k-80)/8., (144-k)/8.))
            preferred = q0[k] + smooth_gain*(smoothing[k]-q0[k])

        def fk(x):
            q = x.copy()
            q[torso] = lrt.torso_pitch_coordinates(x[torso], q_lo[torso], q_hi[torso], caps)
            p, R = bp._gripper_pad_fk(robot, 'right', arm, q)
            return q, p, R

        def residual(x):
            q, p, R = fk(x)
            parts = [70*(p-(pose[:3, 3] + center_offset)), 3*(R-pose[:3, :3]).ravel(),
                     (1.6 if smooth_gain else .8)*(q-preferred),
                     950*np.maximum(guard-clearance(points, boxes), 0.)]
            if carry and 81 <= k < 145:
                parts.append([500*max(lift_guard-above_table(held_points@R.T+p),0.)])
                margin = min(.024, lift_guard)
                for link, local in points:
                    T=link.get_pose().to_transformation_matrix()
                    parts.append([500*max(margin-above_table(local@T[:3,:3].T+T[:3,3]),0.)])
            return np.concatenate(parts)

        seed, lo, hi = q0[k].copy(), q_lo.copy(), q_hi.copy()
        seed[torso] = lrt.torso_pitch_coordinates(seed[torso], lo[torso], hi[torso], caps, encode=True)
        lo[torso], hi[torso] = 0., 1.
        result = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=80, diff_step=1e-4)
        q, p, R = fk(result.x)
        if carry and 130 <= k < 145:
            # Fade back into the original joint branch before the final approach.
            blend = np.clip((145-k)/12., 0., 1.)
            blend = blend*blend*(3.-2.*blend)
            q = q0[k] + blend*(q-q0[k])
            p, R = bp._gripper_pad_fk(robot, 'right', arm, q)
        plan['arm_joint_targets'][k] = q
        plan['position_error_mm'][k] = np.linalg.norm(p-pose[:3, 3])*1000
        plan['orientation_error_deg'][k] = np.degrees(Rotation.from_matrix(R.T@pose[:3, :3]).magnitude())
        print(f'F{k} IK {plan["position_error_mm"][k]:.2f} mm / {plan["orientation_error_deg"][k]:.2f} deg, '
              f'clearance {clearance(points, boxes).min()*1000:.2f} mm', flush=True)

    plan['package_sha256'] = package_sha256(package)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('package', 'previous', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--held-trace', type=Path)
    args = parser.parse_args()
    repair(args.package, args.previous, args.output, args.held_trace)
