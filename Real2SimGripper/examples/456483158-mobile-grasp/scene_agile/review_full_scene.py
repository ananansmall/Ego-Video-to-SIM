"""Verify the source-aligned media and export its measured per-frame acceptance evidence."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from prepare_full_scene import sha256
from replay_paired_scene import lrt


def verify(run, frozen):
    out = run/'refined_replay'
    verdict = json.loads((out/'verdict.json').read_text())
    package = run/'refined'
    paired = package/'paired_targets.npz'
    expected = sha256(paired)
    if frozen is not None and expected != sha256(frozen/'refined/paired_targets.npz'):
        raise ValueError('Retarget package changed')
    with np.load(paired) as source:
        source_frames = source['src_frames']
        fps = float(source['video_fps'])
    n = len(source_frames)
    media = {}
    for name in ('source_and_sim.mp4', 'robot_fpv.mp4'):
        video = cv2.VideoCapture(str(out/name))
        decoded = 0
        try:
            rate = video.get(cv2.CAP_PROP_FPS)
            size = [int(video.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            while video.grab():
                decoded += 1
        finally:
            video.release()
        if decoded != n or not np.isclose(rate, fps):
            raise ValueError(f'{name}: decoded {decoded} frames at {rate} fps')
        media[name] = dict(frames=decoded, fps=rate, dimensions=size)
    path = out/('episode.hdf5' if verdict['training_data_pass'] and not verdict.get('ik_only_diagnostic')
                else 'episode_diagnostic.hdf5')
    with h5py.File(path) as f:
        if not np.array_equal(f['timeline/source_frame'][:], source_frames):
            raise ValueError('Dataset frame indices differ from the source')
        cameras = ('front', 'side', 'robot_fpv', 'overhead')
        if any(len(f[f'vision/{name}/colors']) != n for name in cameras):
            raise ValueError('Dataset camera frames differ from the source')
        if f.attrs.get('ras_final_glb_sha256') != verdict.get('ras_final_glb_sha256'):
            raise ValueError('Dataset and physics used different RAS assets')
        dataset = dict(filename=path.name, training_data_pass=bool(f.attrs['training_data_pass']),
                       camera_frames={name: len(f[f'vision/{name}/colors']) for name in cameras})
    with np.load(out/'exec_trace.npz') as trace, (out/'physics_frames.csv').open() as file:
        frames = trace['source_frames']
        commands = trace['command_frames']
        dt = float(trace['dt'])
        steps = trace['physics_substeps']
        q = trace['q_actual']
        pitch = np.degrees(lrt.torso_link_pitch(q[:, trace['arm_joint_indices'][6:9]]))
        jaw = q[:, trace['finger_joint_indices']]
        base = trace['base_se2']
        speed = np.r_[0., np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)/(dt*steps[1:])]
        table_impulse, chair_impulse, floor_impulse = trace['contact_impulses'][:, 2:5].T
        load, minimum = trace['chair_vertical_impulse'], trace['chair_load_threshold']
        furniture = np.array([int(row['robot_furniture_substeps']) for row in csv.DictReader(file)])
        open_frame = verdict['measured_open_source_frame']
        if open_frame is not None:
            authorized = verdict['release_authorized_source_frame']
            if authorized is None or open_frame < authorized:
                raise ValueError('The fingers opened before release authorization')
            index = int(np.searchsorted(frames, authorized))
            window = slice(index-3, index)
            assert np.all(load[window] >= minimum[window])
            assert np.all(trace['bilateral'][window] > 0) and not furniture[window].any()
        columns = np.c_[frames, commands, steps, trace['bilateral'], trace['chair_only'],
                        furniture, pitch, jaw*1000., table_impulse, chair_impulse, floor_impulse,
                        load, minimum, speed, np.degrees(base[:, 2])]
        np.savetxt(out/'acceptance_frames.csv', columns, delimiter=',', comments='',
                   fmt=['%d']*6+['%.9g']*12, header=
                   'frame,command_frame,substeps,bilateral_substeps,chair_only_substeps,robot_furniture_substeps,'
                   'torso_pitch_1_deg,torso_pitch_2_deg,torso_pitch_3_deg,jaw_1_mm,jaw_2_mm,table_impulse_ns,'
                   'chair_impulse_ns,ground_impulse_ns,chair_vertical_impulse_ns,chair_load_threshold_ns,base_speed_mps,base_yaw_deg')
    report = dict(paired_targets_sha256=expected, media=media, dataset=dataset,
                  ras_final_glb_sha256=verdict.get('ras_final_glb_sha256'))
    (out/'artifact_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('frozen', type=Path, nargs='?')
    args = parser.parse_args()
    verify(args.run, args.frozen)
