#!/usr/bin/env python3
"""Compute R1 grasp metadata and execution seeds for a registered source cycle."""
import subprocess
import csv
import hashlib
import json
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from large_range_track import GRIP_INNER_A, GRIP_INNER_K, GRIP_MAX, grasp_width_for_object


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def opposed_grasp(mesh, object_pose, agile_pad, stage0_base):
    """Fit a horizontal R1 pinch to the actual object collision cross-section."""
    world = mesh.copy()
    world.apply_transform(object_pose)
    height = float(world.bounds[:, 2].mean())
    section = world.section(plane_origin=[0, 0, height], plane_normal=[0, 0, 1])
    if section is None:
        raise ValueError("Object collision mesh has no usable cross-section")
    xy = np.unique(section.vertices[:, :2], axis=0)
    hull = ConvexHull(xy)
    points = xy[hull.vertices]
    center = points.mean(axis=0)
    heading = center - stage0_base[:2]
    candidates = []
    clearance = .010   # total jaw clearance while approaching, in metres
    normals = hull.equations[:, :2]
    for normal in normals:
        if np.max(normals @ -normal) < .95:
            continue
        forward = np.array([normal[1], -normal[0]])
        if forward @ heading < 0:
            forward = -forward
        projection = points @ normal
        width = float(np.ptp(projection))
        if (width + clearance - GRIP_INNER_A) / GRIP_INNER_K > GRIP_MAX:
            continue
        for axis in (normal, -normal):
            x, y = np.r_[forward, 0.], np.r_[axis, 0.]
            orientation = np.column_stack((x, y, np.cross(x, y)))
            # Symmetric jaws permit both signs of Y. Match the full AGILE
            # orientation so a valid pinch does not introduce a wrist half-turn.
            angle = Rotation.from_matrix(agile_pad[:3, :3].T @ orientation).magnitude()
            candidates.append((float(angle), width, orientation, normal,
                               (projection.min() + projection.max()) / 2))
    if not candidates:
        raise ValueError("No opposed cross-section fits the R1 jaw envelope")
    _, width, orientation, axis, midpoint = min(candidates, key=lambda item: item[0])
    pose = np.eye(4)
    pose[:3, :3] = orientation
    pose[:2, 3] = center + axis * (midpoint - center @ axis)
    pose[2, 3] = height
    return pose, width, (width + clearance - GRIP_INNER_A) / GRIP_INNER_K


def build_execution_handoff(dest, work, trace, video, manifest, pair, windows, events):
    """Build the seed from the supplied Stage 0 and the actual merged package."""
    if events['source_video_sha256'] != manifest['source_video_sha256']:
        raise ValueError("Execution events belong to a different source video")
    if not str(events.get('evidence') or '').strip():
        raise ValueError("Execution events require source evidence")
    frames = pair['src_frames']
    oid = events['object_id']
    roles = ('grasp', 'release')
    ids = [events[k + '_window_id'] for k in roles]
    if len(set(ids)) != 2 or sorted(ids) != sorted(w['window_id'] for w in windows):
        raise ValueError("Expected two distinct registered windows for this execution handoff")
    rows = []
    for role, wid in zip(roles, ids):
        frame = events[role + '_frame']
        window = next(w for w in windows if w['window_id'] == wid)
        matched = np.flatnonzero(frames == frame)
        if (len(matched) != 1 or not window['first_frame'] <= frame <= window['last_frame']
                or window.get('hand_side') != 'right' or window['object_id'] != oid
                or not window.get('contact_evidence_frames') or pair['object_ids'][matched[0]] != oid):
            raise ValueError(f"Unregistered {role} event for {oid} at frame {frame}")
        rows.append(int(matched[0]))
    grasp, release = rows
    geometry = json.loads((dest/'geometry.json').read_text())
    support = str(pair['support_ids'][release])
    if grasp >= release or support not in geometry['supports']:
        raise ValueError("Execution events have invalid order or target support")
    preflight = work/'execution_preflight'
    script = Path(__file__).resolve().parents[1]/'stage0'/'stage0_render.py'
    subprocess.run([sys.executable, str(script), '--stage', '0', '--whole-body',
                    '--trace', str(trace.resolve()), '--package', str(dest), '--video', str(video.resolve()),
                    '--out', str(preflight)], check=True)
    metrics = json.loads((preflight/'stage0_render_metrics.json').read_text())
    if metrics['trace_sha256'] != manifest['stage0_sha256'] or metrics['package_sha256'] != manifest['pair_sha256']:
        raise ValueError("Execution IK input identity mismatch")
    csv_path = preflight/'stage0_frame_errors.csv'
    with csv_path.open(newline='') as stream:
        ik = list(csv.DictReader(stream))
    if not np.array_equal(frames, [int(row['source_frame']) for row in ik]):
        raise ValueError("Execution IK did not cover the pair timeline")
    base_keys = ('base_fk_x_m', 'base_fk_y_m', 'base_fk_yaw_rad')
    joint_keys = [f'{group}_joint_{j}_rad' for group, n in [('right_arm', 6), ('torso', 4)]
                  for j in range(1, n + 1)]
    base = np.array([[float(row[k]) for k in base_keys] for row in ik])
    arm = np.array([[float(row[k]) for k in joint_keys] for row in ik])
    if not np.isfinite(base).all() or not np.isfinite(arm).all():
        raise ValueError("Nonfinite Stage 0 execution IK")
    spec = geometry['objects'][oid]
    mesh = trimesh.load(dest/spec.get('collision_mesh', spec['mesh']), force='mesh')
    obj = pair['T_world_object'][grasp]
    pose, width, opened = opposed_grasp(mesh, obj, pair['T_world_pad_retarget'][grasp], base[grasp])
    closed = grasp_width_for_object(width)
    if not 0 <= closed < opened <= GRIP_MAX:
        raise ValueError("Registered collision mesh exceeds jaw range")
    seed = dest/'execution_seed.npz'
    np.savez_compressed(seed, source_frames=frames, base_world_se2=base, arm_joints_rad=arm)
    copy2(csv_path, dest/'execution_seed_source.csv')
    return dict(events, target_support=support, seed_sha256=sha(seed), stage0_ik_csv_sha256=sha(csv_path),
                pair_sha256=manifest['pair_sha256'], stage0_sha256=manifest['stage0_sha256'],
                anchor_source='opposed_collision_faces', T_object_pad=np.linalg.solve(obj, pose).tolist(),
                object_width_m=width, open_width_m=opened, closed_width_m=closed)
