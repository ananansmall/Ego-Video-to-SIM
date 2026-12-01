"""Check controller tick continuity and compare ep5 physical traces."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def read_run(run_dir, package):
    verdict = json.loads((run_dir / 'verdict.json').read_text())
    trace_path = run_dir / 'exec_trace.npz'
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == verdict['trace_sha256']
    with np.load(trace_path, allow_pickle=False) as trace:
        frames = trace['source_frames']
        assert np.array_equal(frames, package['src_frames'])
        window = (frames >= 499) & (frames <= 520)
        carry = (frames >= 459) & (frames <= 593)
        pair_pad = package['T_world_pad']
        actual_pad = trace['actual_pad']
        position = np.linalg.norm(actual_pad[:, :3, 3] - pair_pad[:, :3, 3], axis=1) * 1000
        relative_rotation = actual_pad[:, :3, :3].transpose(0, 2, 1) @ pair_pad[:, :3, :3]
        angle = np.degrees(Rotation.from_matrix(relative_rotation).magnitude())
        relative_object = trace['actual_gripper_object'][carry, :3, 3]
        slip = np.linalg.norm(relative_object - relative_object[0], axis=1).max() * 1000
        object_xy = trace['actual_object'][:, :2, 3]
        final_error = np.linalg.norm(object_xy[-1] - package['T_world_object'][-1, :2, 3]) * 1000
        opening = verdict['measured_open_source_frame']
        after_open = object_xy[frames >= opening] if opening is not None else None
        peak = None if after_open is None else np.linalg.norm(after_open - after_open[0], axis=1).max() * 1000
        index_509 = np.searchsorted(frames, 509)
        tick_path = run_dir / 'controller_io.npz'
        ticks = None
        if tick_path.exists():
            with np.load(tick_path, allow_pickle=False) as control:
                assert np.allclose(control['result_time_s'] - control['state_time_s'], trace['dt'])
                assert np.allclose(control['result_time_s'][:-1], control['state_time_s'][1:])
                assert np.array_equal(control['qpos_out'][:-1], control['qpos_in'][1:])
                assert np.array_equal(control['qvel_out'][:-1], control['qvel_in'][1:])
                assert np.array_equal(control['object_pose_out'][:-1], control['object_pose_in'][1:])
                tick_frames = control['source_frame']
                covered = (frames >= tick_frames[0]) & (frames <= tick_frames[-1])
                assert np.array_equal(tick_frames, np.repeat(frames[covered], trace['physics_substeps'][covered]))
                for frame in frames[covered]:
                    frame_ticks = tick_frames == frame
                    i = np.searchsorted(frames, frame)
                    assert np.allclose(control['contact_impulse_out'][frame_ticks].sum(0), trace['contact_impulses'][i])
                ticks = len(tick_frames)
        return dict(
            run=str(run_dir), package_sha256=str(trace['package_sha256']), trace_sha256=verdict['trace_sha256'],
            frames=[int(frames[0]), int(frames[-1])], physics_steps=int(trace['physics_substeps'].sum()),
            controller_ticks=ticks, f509_mm=float(position[index_509]), f509_deg=float(angle[index_509]),
            window_pos_p95_mm=float(np.quantile(position[window], .95)),
            window_ori_p95_deg=float(np.quantile(angle[window], .95)),
            window_peak_mm=float(position[window].max()), window_peak_frame=int(frames[window][position[window].argmax()]),
            window_bilateral_frames=int(np.count_nonzero(trace['bilateral'][window])),
            carry_bilateral_frames=int(np.count_nonzero(trace['bilateral'][carry])),
            carry_relative_motion_mm=float(slip), final_xy_mm=float(final_error),
            post_open_peak_xy_mm=None if peak is None else float(peak),
            opening=opening, independent_support_s=verdict['continuous_chair_only_after_release_s'],
            last_drift_mm=verdict['final_15_frame_drift_mm'], torso_peak_deg=verdict['max_torso_pitch_deg'],
            physically_passed=verdict['training_data_pass'])


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as paired_targets:
        rows = [read_run(Path(arg), paired_targets) for arg in sys.argv[2:]]
    assert len({row['package_sha256'] for row in rows}) == 1
    print(json.dumps(rows, indent=2))
