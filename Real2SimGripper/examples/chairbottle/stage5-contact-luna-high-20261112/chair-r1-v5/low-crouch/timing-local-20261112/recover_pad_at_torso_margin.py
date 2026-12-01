"""Add torso tracking margin while preserving the issued pad pose via arm IK."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'package', 'plan', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--margin', type=float, nargs=3, required=True)
    p.add_argument('--measured', type=Path)
    p.add_argument('--lead', type=int, default=0)
    p.add_argument('--strength', type=float, default=1.)
    args = p.parse_args()
    sys.path.insert(0, str(args.source.resolve().parent))
    import replay_paired_scene as replay

    with np.load(args.plan, allow_pickle=False) as data:
        plan = dict(data)
    if str(plan['package_sha256']) != replay.package_sha256(args.package):
        raise ValueError('Plan does not belong to the supplied package')
    meta = json.loads((args.package/'geometry.json').read_text())
    cap = np.radians(replay.torso_pitch_limits(meta)[0] - np.asarray(args.margin))
    if np.any(cap <= 0) or np.any(np.asarray(args.margin) < 0):
        raise ValueError('Invalid torso tracking margin')
    scene, robot = replay._build_scene(planar_base=False)
    link = robot.find_link_by_name('right_gripper_link')
    joints = plan['arm_joint_indices']
    lo, hi = plan['joint_limits_rad'].T
    old = plan['arm_joint_targets']
    bases = plan['base_se2']
    anchors = old
    if args.measured is not None:
        with np.load(args.measured, allow_pickle=False) as trace:
            if str(trace['package_sha256']) != str(plan['package_sha256']) or not np.array_equal(trace['source_frames'], plan['source_frames']):
                raise ValueError('Measured baseline does not match plan')
            anchors = trace['q_actual'][:,joints].astype(float)
            bases = trace['base_se2']
    updated = anchors.copy()
    mapping = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., -1.]])
    inverse = np.linalg.inv(mapping)
    q = robot.get_qpos()
    actuated = np.r_[0:6, 9]
    nominal = []
    corrected = []
    def fk(values):
        q[joints] = values
        robot.set_qpos(q)
        t = link.get_entity_pose().to_transformation_matrix().astype(float)
        t[:3, 3] += replay.rg.PAD_FWD*t[:3, 0]
        return t

    for i, (base, arm) in enumerate(zip(bases, anchors)):
        robot.set_root_pose(replay.bp.se2_pose(*base))
        desired = fk(arm)
        nominal.append(desired)
        pose = updated[i]
        pitch = mapping@pose[6:9]
        if np.any(np.abs(pitch) > cap):
            pose[6:9] = inverse@np.clip(pitch, -cap, cap)
            if np.any(pose[6:9] < lo[6:9]) or np.any(pose[6:9] > hi[6:9]):
                raise ValueError(f'Clipped torso exceeds a joint bound at frame {i}')
            start = arm[actuated]

            def error(x):
                pose[actuated] = x
                t = fk(pose)
                angular = Rotation.from_matrix(desired[:3,:3].T@t[:3,:3]).as_rotvec()
                return np.r_[40.*(t[:3,3]-desired[:3,3]), angular, .025*(x-start)]

            def jacobian(x):
                h = 2e-4
                return np.column_stack([(error(x+d)-error(x-d))/(2*h) for d in np.eye(len(x))*h])

            fit = least_squares(error, np.clip(start, lo[actuated], hi[actuated]),
                                jac=jacobian, bounds=(lo[actuated], hi[actuated]), max_nfev=15)
            pose[actuated] = fit.x
        corrected.append(fk(pose))
    a, b = np.asarray(nominal), np.asarray(corrected)
    pad_delta = np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1)*1000.
    if pad_delta.max() > 3.:
        raise ValueError(f'Could not preserve pad pose within 3 mm, maximum {pad_delta.max():.3f} mm')
    if args.measured is not None:
        correction = updated - anchors
        plan['tracking_reference_q'] = updated.copy()
        plan['tracking_reference_mask'] = np.any(correction != 0, axis=1)
        indices = np.minimum(np.arange(len(old))+args.lead, len(old)-1)
        updated = np.clip(old + args.strength*correction[indices], lo, hi)
        # Keep issued positions inside the original limit even when anticipating overshoot.
        nominal_cap = np.radians(replay.torso_pitch_limits(meta)[0])
        pitch = updated[:,6:9]@mapping.T
        updated[:,6:9] = np.clip(pitch,-nominal_cap,nominal_cap)@inverse.T
        corrected = []
        for base, arm in zip(plan['base_se2'], updated):
            robot.set_root_pose(replay.bp.se2_pose(*base))
            corrected.append(fk(arm))
        b = np.asarray(corrected)
    with np.load(args.package/'paired_targets.npz') as targets:
        if 'T_world_pad' in targets:
            target = targets['T_world_pad']
        else:
            target = targets['T_world_gripper'].copy()
            target[:,:3,3] = targets['world_joints'][:,[4,8]].mean(1)
    plan.update(arm_joint_targets=updated, joint_margin_deg=np.degrees(np.minimum(updated-lo,hi-updated)),
                position_error_mm=np.linalg.norm(target[:,:3,3]-b[:,:3,3],axis=1)*1000.,
                orientation_error_deg=np.degrees(Rotation.from_matrix(np.swapaxes(target[:,:3,:3],1,2)@b[:,:3,:3]).magnitude()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as file:
        np.savez_compressed(file,**plan)
    print(json.dumps(dict(margin_deg=args.margin, changed_frames=int(np.any(updated!=old,axis=1).sum()),
                          pad_preservation_max_mm=float(pad_delta.max()),
                          pad_preservation_p95_mm=float(np.quantile(pad_delta,.95)),
                          pose_error_p95_mm=float(np.quantile(plan['position_error_mm'],.95)))))


if __name__=='__main__':
    main()
