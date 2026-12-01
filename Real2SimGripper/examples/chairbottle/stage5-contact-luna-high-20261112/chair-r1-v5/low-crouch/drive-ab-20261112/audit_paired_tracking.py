"""Reconstruct issued and measured wrist poses from a paired replay trace."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def angular_error(a, b):
    relative = np.swapaxes(a[..., :3, :3], -1, -2) @ b[..., :3, :3]
    return Rotation.from_matrix(relative).magnitude() * 180 / np.pi


def translation_error(a, b):
    return np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1) * 1000


def audit(trace, robot, replay):
    frames = trace['source_frames']
    arm = trace['arm_joint_indices']
    q_measured = trace['q_actual']
    q_issued = trace['arm_joint_targets']
    base_issued, base_measured = trace['base_se2_target'], trace['base_se2']
    pad_link = robot.find_link_by_name('right_gripper_link')

    def fk(base, joints):
        poses = []
        for root, q, arm_q in zip(base, q_measured, joints):
            robot.set_root_pose(replay.bp.se2_pose(*root))
            current = q.copy()
            current[arm] = arm_q
            robot.set_qpos(current)
            pose = pad_link.get_entity_pose().to_transformation_matrix()
            pose[:3, 3] += replay.rg.PAD_FWD * pose[:3, 0]
            poses.append(pose)
        return np.asarray(poses)

    issued = fk(base_issued, q_issued)
    actual, target = trace['actual_pad'], trace['target_pad']
    measured = fk(base_measured, q_measured[:, arm])
    measurements = {
        'issued_vs_target_mm': translation_error(issued, target),
        'actual_vs_issued_mm': translation_error(actual, issued),
        'base_only_mm': translation_error(fk(base_measured, q_issued), issued),
        'joints_only_mm': translation_error(fk(base_issued, q_measured[:, arm]), issued),
        'actual_vs_target_mm': translation_error(actual, target),
        'actual_vs_target_deg': angular_error(actual, target),
        'reconstruction_error_mm': translation_error(measured, actual),
    }
    if measurements['reconstruction_error_mm'].max() > .01:
        raise ValueError('The supplied robot does not reconstruct the executed wrist pose')

    impulses = trace['contact_impulses']
    bilateral = trace['bilateral']
    pair = trace['actual_gripper_object']
    airborne = (bilateral > 0) & (impulses[:, 2:] <= 1e-6).all(1)
    first_chair = np.flatnonzero(impulses[:, 3] > 1e-6)
    before_chair = np.arange(len(frames)) < (first_chair[0] if len(first_chair) else len(frames))
    carry = np.flatnonzero(airborne & before_chair)
    slip_mm = np.full(len(frames), np.nan)
    slip_deg = slip_mm.copy()
    if len(carry):
        slip_mm[carry] = translation_error(pair[carry], pair[carry[0]])
        reference = np.broadcast_to(pair[carry[0]], pair[carry].shape)
        slip_deg[carry] = angular_error(pair[carry], reference)
    summary = dict(
        p95={key: float(np.quantile(value, .95)) for key, value in measurements.items()},
        first_airborne_grasp_frame=int(frames[carry[0]]) if len(carry) else None,
        carry_relative_translation_max_mm=float(np.nanmax(slip_mm)) if len(carry) else None,
        carry_relative_rotation_max_deg=float(np.nanmax(slip_deg)) if len(carry) else None,
        max_rotation_source_frame=int(frames[np.nanargmax(slip_deg)]) if len(carry) else None,
        carry_contact_loss_frames=frames[carry[0]:carry[-1]+1][bilateral[carry[0]:carry[-1]+1] == 0].tolist()
        if len(carry) else [],
        reconstruction_max_mm=float(measurements['reconstruction_error_mm'].max()),
    )
    measurements.update(carry_relative_translation_mm=slip_mm, carry_relative_rotation_deg=slip_deg,
                        bilateral_substeps=bilateral, chair_load_ns=trace['chair_vertical_impulse'],
                        chair_only_substeps=trace['chair_only'])
    return summary, measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay_source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('traces', type=Path, nargs='+')
    args = parser.parse_args()
    sys.path.insert(0, str(args.replay_source.resolve().parent))
    import replay_paired_scene as replay

    scene, robot = replay._build_scene(planar_base=False)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, path in enumerate(args.traces):
        with np.load(path, allow_pickle=False) as trace:
            summary, columns = audit(trace, robot, replay)
            table = args.output / f'{index:02d}_frames.csv'
            with table.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['source_frame', *columns])
                writer.writerows(zip(trace['source_frames'], *columns.values()))
        summaries.append(dict(trace=str(path.resolve()), frames_csv=table.name, **summary))
    (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
