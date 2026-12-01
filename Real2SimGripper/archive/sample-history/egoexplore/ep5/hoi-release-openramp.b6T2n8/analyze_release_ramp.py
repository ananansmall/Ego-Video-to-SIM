#!/usr/bin/env python3
"""Read saved A/B release-ramp SAPIEN controller traces; makes no source changes."""
from pathlib import Path
import json
import numpy as np

BASE = Path(__file__).resolve().parent
FPS = 250.0


def frame_summary(d, frame):
    ids = np.flatnonzero(d['source_frame'] == frame)
    if len(ids) == 0:
        return None
    cmd = d['finger_position_cmd'][ids]
    q = d['qpos_out'][ids[-1], d['finger_indices']]
    pose = d['object_pose_out'][ids[-1]]
    axis = pose[:3, :3] @ np.array([0.0, 1.0, 0.0])
    tilt = float(np.degrees(np.arccos(np.clip(abs(axis[2]), -1.0, 1.0))))
    imp = d['contact_impulse_out'][ids].sum(axis=0)
    return {
        'samples_250hz': int(len(ids)),
        'command_mm_mean': (cmd.mean(axis=0) * 1000).round(4).tolist(),
        'command_mm_first_last': (cmd[[0, -1]] * 1000).round(4).tolist(),
        'finger_q_mm_last': (q * 1000).round(4).tolist(),
        'object_position_m_last': pose[:3, 3].round(7).tolist(),
        'bottle_axis_world_last': axis.round(7).tolist(),
        'bottle_tilt_deg_last': round(tilt, 6),
        'finger_contact_impulse_ns': imp[:2].round(7).tolist(),
        'table_contact_impulse_ns': round(float(imp[2]), 7),
        'chair_contact_impulse_ns': round(float(imp[3]), 7),
        'ground_contact_impulse_ns': round(float(imp[4]), 7),
        'support_impulse_ns': round(float(d['support_impulse_out'][ids].sum()), 7),
    }


def run(name):
    d = np.load(BASE / name / 'controller_io.npz', allow_pickle=True)
    pose = d['object_pose_out']
    frame = d['source_frame']
    idx = np.flatnonzero((frame >= 599) & (frame <= 610))
    base_ids = np.flatnonzero(frame == 599)
    p0 = pose[base_ids[-1], :3, 3]
    lateral = np.linalg.norm((pose[idx, :3, 3] - p0)[:, :2], axis=1)
    # Samples are the retained 250 Hz controller/physics substeps.
    dt = np.full(len(idx) - 1, 1.0 / FPS)
    dp = np.diff(pose[idx, :3, 3], axis=0)
    speed = np.linalg.norm(dp[:, :2], axis=1) / dt
    ang = []
    for a, b, step in zip(pose[idx[:-1], :3, :3], pose[idx[1:], :3, :3], dt):
        rel = a.T @ b
        theta = np.arccos(np.clip((np.trace(rel) - 1) * 0.5, -1.0, 1.0))
        ang.append(theta / step)
    rows = {str(f): frame_summary(d, f) for f in range(599, 611)}
    return {
        'trace': name,
        'samples_source_frames_599_610': int(len(idx)),
        'sample_ordinals_first_last': [int(idx[0]), int(idx[-1])],
        'frame_metrics': rows,
        'release_motion_metrics_F600_609': {
            'peak_xy_displacement_from_F599_last_mm': round(float(lateral[np.isin(frame[idx], np.arange(600, 610))].max() * 1000), 4),
            'peak_xy_speed_m_s': round(float(speed.max()), 6),
            'peak_angular_speed_deg_s': round(float(np.degrees(max(ang))), 4),
            'peak_tilt_deg': round(max(rows[str(f)]['bottle_tilt_deg_last'] for f in range(600, 610)), 6),
        },
    }

A = run('A_ramp_legacy')
B = run('B_ramp_fixed')
# Fail if this readback no longer proves the branch fix and the physical no-effect result.
b_cmd = [B['frame_metrics'][str(f)]['command_mm_mean'][0] for f in (600, 601, 602, 603)]
a_cmd = [A['frame_metrics'][str(f)]['command_mm_mean'][0] for f in (599, 600)]
assert a_cmd == [11.35, 45.0], a_cmd
assert b_cmd[0] < b_cmd[1] < b_cmd[2] < b_cmd[3] == 45.0, b_cmd
assert all(B['frame_metrics'][str(f)]['finger_contact_impulse_ns'] == [0.0, 0.0] for f in range(600, 611))
a_io = np.load(BASE/'A_ramp_legacy/controller_io.npz', allow_pickle=True)
b_io = np.load(BASE/'B_ramp_fixed/controller_io.npz', allow_pickle=True)
sel = (a_io['source_frame'] >= 600) & (a_io['source_frame'] <= 610)
max_ab_mm = float(np.linalg.norm(a_io['object_pose_out'][sel, :3, 3] - b_io['object_pose_out'][sel, :3, 3], axis=1).max()*1000)
assert max_ab_mm < 0.5, max_ab_mm
assert abs(A['release_motion_metrics_F600_609']['peak_xy_displacement_from_F599_last_mm'] - 24.3131) < 0.01
assert abs(B['release_motion_metrics_F600_609']['peak_xy_displacement_from_F599_last_mm'] - 24.4977) < 0.01

out = {
    'max_A_B_object_position_difference_mm_F600_610': max_ab_mm,
    'description': 'Isolated physical A/B: legacy immediate open vs corrected 3-frame open ramp; same frozen package, IK plan, SAPIEN scene, source frames, Hermite arm control and physics settings.',
    'sampling_hz': FPS,
    'contact_impulse_columns': ['right_gripper_finger_link1', 'right_gripper_finger_link2', 'table', 'chair', 'ground', 'other'],
    'A': A,
    'B': B,
}
path = BASE / 'release_ramp_metrics.json'
path.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: out[k] for k in ('A', 'B')}, separators=(',', ':')))
print('wrote', path)