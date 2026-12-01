"""Render same-frame HOT3D labels, EgoFound3R and ViDiHand2 hand tracks."""
import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

LINKS = [(0, a) for a in (1, 5, 9, 13, 17)] + [
    (start+i, start+i+1) for start in (1, 5, 9, 13, 17) for i in range(3)]
COLORS = ((0, 170, 255), (255, 130, 45))


def label(img, text, x, y, size=.56):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (238, 241, 245), 1, cv2.LINE_AA)


def project(K, points):
    p = np.einsum("fij,fhkj->fhki", K, points)
    return np.divide(p[..., :2], p[..., 2:], out=np.full_like(p[..., :2], np.nan),
                     where=p[..., 2:] > 1e-6)


def draw(img, pts, color):
    ok = np.isfinite(pts).all(-1) & (np.abs(pts) < 8000).all(-1)
    xy = np.rint(np.where(ok[:, None], pts, 0)).astype(int)
    for a, b in LINKS:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(xy[a]), tuple(xy[b]), color, 2, cv2.LINE_AA)
    for k in np.flatnonzero(ok):
        cv2.circle(img, tuple(xy[k]), 5 if k == 0 else 3, color, -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("existing", type=Path)
    ap.add_argument("prediction", type=Path)
    ap.add_argument("contacts", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    with np.load(args.prediction, allow_pickle=False) as model:
        src = model["source_frame_ids"].astype(int)
        raw = model["joints3d"]
        v_valid = model["valid"].astype(bool)
    identity = json.loads((args.existing / "source_identity.json").read_text())
    ref = np.load(args.existing / "calibration_gt.npz", allow_pickle=False)
    pred = raw[:, :, identity["ordered_mano_raw_indices"]]
    pred = np.where(v_valid[:, :, None, None], pred, np.nan)
    slots = np.searchsorted(ref["src_frames"], src)
    np.testing.assert_array_equal(ref["src_frames"][slots], src)
    K = ref["K"][slots]
    w2c = np.linalg.inv(ref["upright_cam_to_world"][slots])
    gt = np.einsum("fij,fhkj->fhki", w2c[:, :3, :3], ref["gt_world"][slots])
    gt += w2c[:, None, None, :3, 3]
    gt_vis = ref["gt_visibility"][slots] > 0
    ef = np.load(args.existing / "ef3r/hands/joint_xyz_cam.npy", allow_pickle=False)[slots]
    e_valid = np.load(args.existing / "ef3r/hands/valid.npy", allow_pickle=False)[slots].astype(bool)
    e_proj = project(K, np.where(e_valid[:, :, None, None], ef, np.nan))
    v_proj = project(K, pred)
    g_proj = project(K, np.where(gt_vis[:, :, None, None], gt, np.nan))
    with np.load(args.contacts, allow_pickle=False) as contact:
        np.testing.assert_array_equal(contact["source_frames"][slots], src)
        events = contact["candidate"][slots]

    video_path = args.existing / "002088_rgb_rectified.mp4"
    with imageio.get_reader(video_path) as reader, imageio.get_writer(
            args.output, fps=15, quality=8, macro_block_size=8,
            ffmpeg_params=["-threads", "2", "-movflags", "+faststart"]) as writer:
        for i, frame in enumerate(src):
            image = cv2.cvtColor(reader.get_data(int(frame)), cv2.COLOR_RGB2BGR)
            size = image.shape[0]
            canvas = np.full((size + 96, 3 * size, 3), (20, 23, 28), np.uint8)
            for col, (title, uv) in enumerate((("HOT3D annotation", g_proj),
                                                ("EgoFound3R 3D", e_proj),
                                                ("ViDiHand2 3D", v_proj))):
                panel = image.copy()
                for s, color in enumerate(COLORS):
                    draw(panel, uv[i, s], color)
                left = col * size
                canvas[42:42+size, left:left+size] = panel
                label(canvas, title, left+12, 28, .65)
            cue = ", ".join(name for name, yes in zip(("L", "R"), events[i]) if yes) or "-"
            label(canvas, f"F{frame:03d}  |  EF3R contact candidates: {cue}  |  0.5x source speed", 12, size+70)
            writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    print(json.dumps(dict(output=str(args.output), frames=len(src), source_frames=[int(src[0]),int(src[-1])],
                          comparison="Official camera, no alignment fit. Three projections of 3D joints; orange left, blue right.")))


if __name__ == "__main__":
    main()
