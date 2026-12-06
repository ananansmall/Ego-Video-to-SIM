"""Overlay executed pad axes on matched Chairbottle views from the archived physical A/B."""
import argparse
import csv
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def project(pose, intrinsic, points):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = local @ intrinsic.T
        pixels = pixels[:, :2] / pixels[:, 2:]
    return pixels, local[:, 2]


def axes(image, frame, intrinsic, poses):
    # Gripper axes use red X, green Y and blue Z. Thin lines show the target.
    for kind, pad in poses:
        center = pad[:3, 3]
        ends = center + .05 * pad[:3, :3].T
        xy, depth = project(frame, intrinsic, np.vstack((center, ends)))
        if np.min(depth) <= .01 or np.max(np.abs(xy)) > 100000:
            continue
        origin, *tips = np.rint(xy).astype(int).tolist()
        for tip, color in zip(tips, [(30, 60, 245), (40, 215, 40), (240, 128, 35)]):
            cv2.arrowedLine(image, tuple(origin), tuple(tip), color, 1 if kind == "T" else 3, cv2.LINE_AA)
        cv2.putText(image, kind, tuple(origin), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1)


def tile(img, label):
    h, w = img.shape[:2]
    scale = min(620/w, 315/h)
    img = cv2.resize(img, (round(w*scale), round(h*scale)))
    out = np.full((350, 640, 3), 18, dtype=np.uint8)
    y, x = 30+(315-img.shape[0])//2, (640-img.shape[1])//2
    out[y:y+img.shape[0], x:x+img.shape[1]] = img
    cv2.putText(out, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run(repo, out, start, end):
    case = repo / 'inputs/frozen/chairbottle'
    episode = repo / 'outputs/experiments/chairbottle-episode-20261202/chairbottle'
    captures = [cv2.VideoCapture(str(f)) for f in (case/'chairbottle.mp4', episode/'source_camera_sim.mp4',
                                                  episode/'robot_head.mp4', episode/'head-ab/B/robot_head.mp4')]
    source = np.load(case/'registered_cameras_37frames.npz', allow_pickle=False)
    K = np.array([[source['fx'], 0., source['cx']], [0., source['fy'], source['cy']], [0., 0., 1.]])
    f = 135 / np.tan(np.deg2rad(68.99805528259/2))
    head_K = np.array([[f, 0, 240], [0, f, 135], [0, 0, 1]])
    replays = []
    for mode, path in [('A', episode/'evidence'), ('B', episode/'head-ab/B')]:
        with np.load(path/'multicontact_trace.npz', allow_pickle=False) as z:
            rec = {k: z[k] for k in ('source_frames', 'source_pad', 'actual_pad', 'actual_object', 'loaded_pair_sha256')}
        with np.load(path/'camera_poses.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['source_frames'], rec['source_frames'])
            rec.update({k: z[k] for k in ('T_world_head_sapien', 'T_world_source_opencv', 'source_valid')})
        with (episode/'head-ab'/mode/'head_visibility.csv').open() as stream:
            vis = list(csv.DictReader(stream))
        np.testing.assert_array_equal([int(r['execution_frame']) for r in vis], rec['source_frames'])
        if any(r['saved_pose_convention'] != 'parent_link' for r in vis):
            raise ValueError('Expected the archived parent-link camera convention (+Z optical)')
        replays.append((rec, vis))
    a, b = [entry[0] for entry in replays]
    np.testing.assert_array_equal(a['source_frames'], b['source_frames'])
    np.testing.assert_array_equal(a['loaded_pair_sha256'], b['loaded_pair_sha256'])
    ids = {int(src): i for i, src in enumerate(a['source_frames'])}
    if start < 0 or end < start or end >= captures[0].get(cv2.CAP_PROP_FRAME_COUNT):
        raise ValueError('Choose a range within the original source clip')
    out.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        with imageio.get_writer(out/'physical_four_view.mp4', fps=8, macro_block_size=2, ffmpeg_log_level='error') as writer:
            for src in range(start, end+1):
                i = ids[src]
                images = []
                for cap, number in zip(captures, [src, i, i, i]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                    success, image = cap.read()
                    if not success:
                        raise ValueError(f'Cannot decode source frame {src} / replay row {i}')
                    images.append(image)
                observed = bool(a['source_valid'][i])
                if observed:
                    axes(images[1], a['T_world_source_opencv'][i], K,
                         [(k, a[n][i]) for k, n in [('T','source_pad'),('A','actual_pad')]])
                else:
                    images[1][:] = 20
                labels = [f'F{src} | Source RGB: raw hand 3D unavailable',
                          'Registered source camera | A measured / T target' if observed else 'Source camera | no registered pose at this frame']
                for view, (rec, vis), mode in zip(images[2:], replays, 'AB'):
                    head, obj = rec['T_world_head_sapien'][i], rec['actual_object'][i, :3, 3]
                    xy, depth = project(head, head_K, obj[None])
                    row = vis[i]
                    np.testing.assert_allclose(depth[0], float(row['center_forward_m']), atol=2e-6)
                    if abs(depth[0]) > .01:
                        np.testing.assert_allclose(xy[0], [float(row['center_u']), float(row['center_v'])],
                                                   rtol=3e-5, atol=.01)
                    axes(view, head, head_K, [(k,rec[n][i]) for k,n in [('T','source_pad'),('A','actual_pad')]])
                    pixels = int(row['visible_object_pixels'])
                    why = 'visible' if pixels else ('behind' if depth[0] <= 0 else
                          'outside FOV' if not int(row['center_in_view']) else 'in FOV, no pixels')
                    labels.append(f'Physical head {mode} | bottle: {why}, {pixels} px')
                    records.append([src,mode,int(observed),xy[0,0],xy[0,1],depth[0],pixels,why])
                panels = [tile(img,label) for img,label in zip(images,labels)]
                image = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
                writer.append_data(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        source.close()
        for cap in captures:
            cap.release()
    with (out/'physical_projection.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_frame','replay','source_camera_observed','center_u_px','center_v_px',
                         'center_depth_m','bottle_pixels','visibility'])
        writer.writerows(records)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--start', type=int, default=150)
    ap.add_argument('--end', type=int, default=180)
    args = ap.parse_args()
    run(Path(__file__).resolve().parents[4], args.out, args.start, args.end)
