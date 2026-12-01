"""Derive a placement wrist target from the measured rigid grasp in a replay."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay_source', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--blend-frames', nargs=2, type=int, required=True, metavar=('START', 'END'))
    args = parser.parse_args()
    package = args.package.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(args.replay_source.resolve().parent))
    from replay_paired_scene import package_sha256

    with np.load(package / 'paired_targets.npz', allow_pickle=False) as source:
        data = dict(source)
    frames = data['src_frames']
    begin, end = np.searchsorted(frames, args.blend_frames)
    release = np.flatnonzero(data['grip_states'] >= 5)[0]
    if not (0 < begin < end < release < len(frames)) or list(frames[[begin, end]]) != args.blend_frames:
        raise ValueError('Blend must start and end at existing source frames before the release')
    sample_count = max(3, round(.5 * float(data['video_fps'])))
    sample = slice(max(0, begin - sample_count), begin)
    with np.load(args.trace, allow_pickle=False) as trace:
        if str(trace['package_sha256']) != package_sha256(package) or not np.array_equal(trace['source_frames'], frames):
            raise ValueError('Trace and input package do not match')
        if begin - sample.start < 3 or not np.all((trace['bilateral'][sample] > 0) &
                                                (trace['contact_impulses'][sample, 2:] <= 1e-6).all(1)):
            raise ValueError('Calibration requires consecutive bilateral carry without external support')
        measured = trace['actual_gripper_object'][sample]
    measured_rotation = Rotation.from_matrix(measured[:, :3, :3])
    grasp_rotation = measured_rotation.mean()
    grasp_position = np.median(measured[:, :3, 3], axis=0)

    old_pad = data['T_world_pad']
    pad = old_pad.copy()
    pair = data['T_pad_object'].copy()
    object_pose = data['T_world_object']
    for i in range(begin, release):
        u = min(1., (i - begin) / (end - begin))
        u = u*u*(3. - 2.*u)
        rotations = Rotation.concatenate([Rotation.from_matrix(pair[i, :3, :3]), grasp_rotation])
        pair[i, :3, :3] = Slerp([0., 1.], rotations)(u).as_matrix()
        pair[i, :3, 3] = (1. - u)*pair[i, :3, 3] + u*grasp_position
    pad[begin:release] = object_pose[begin:release] @ np.linalg.inv(pair[begin:release])
    # Carry the same world-space withdrawal displacement and relative rotation into the new grasp.
    last = release - 1
    pad[release:, :3, :3] = pad[last, :3, :3] @ old_pad[last, :3, :3].T @ old_pad[release:, :3, :3]
    pad[release:, :3, 3] = pad[last, :3, 3] + old_pad[release:, :3, 3] - old_pad[last, :3, 3]
    pair[release:] = np.linalg.inv(pad[release:]) @ object_pose[release:]
    gripper = data['T_world_gripper'].copy()
    gripper[begin:] = pad[begin:] @ np.linalg.inv(old_pad[begin:]) @ gripper[begin:]
    gripper_pair = data['T_gripper_object'].copy()
    gripper_pair[begin:] = np.linalg.inv(gripper[begin:]) @ object_pose[begin:]
    if not np.allclose(pad @ pair, object_pose, atol=1e-9) or not np.array_equal(pad[:begin], old_pad[:begin]):
        raise ValueError('Rebased wrist no longer composes with the frozen trajectory')
    data.update(T_world_pad=pad, T_pad_object=pair, T_world_gripper=gripper, T_gripper_object=gripper_pair)

    meta = json.loads((package / 'geometry.json').read_text(encoding='utf-8'))
    if 'T_world_pad_retarget' in data:
        raise ValueError('This placement calibration requires a package with explicit pad targets')
    provenance = dict(source_package_sha256=package_sha256(package),
                      calibration_trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                      sample_source_frames=frames[sample].tolist(), blend_frames=args.blend_frames,
                      relative_translation_m=grasp_position.tolist(),
                      relative_rotation=grasp_rotation.as_matrix().tolist(),
                      sample_rotation_p95_deg=float(np.degrees(np.quantile((grasp_rotation.inv()*measured_rotation).magnitude(), .95))),
                      sample_translation_p95_mm=float(1000*np.quantile(np.linalg.norm(measured[:, :3, 3]-grasp_position, axis=1), .95)))
    meta['placement_grasp_calibration'] = provenance
    shutil.copytree(package, output)
    asset = Path(meta['mobile_release']['scene_asset']).resolve()
    if asset.is_relative_to(package):
        meta['mobile_release']['scene_asset'] = str(output / asset.relative_to(package))
    np.savez_compressed(output / 'paired_targets.npz', **data)
    (output / 'geometry.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
