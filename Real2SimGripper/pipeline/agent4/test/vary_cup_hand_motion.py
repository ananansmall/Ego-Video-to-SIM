"""Add intermediate navigation points and observed motion variation to the cup fixture."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

HAND_POINTS = ("wrist", "middle_mcp", "thumb_mcp", "thumb_tip", "index_tip")


def vary(parent, bimanual, out):
    source = parent / "hand_landmarks.npz"
    with np.load(source, allow_pickle=False) as data:
        hand = dict(data)
    with np.load(bimanual, allow_pickle=False) as data:
        if str(data["units"]) != "m" or not np.all(data["mano_valid_left"] & data["mano_valid_right"]):
            raise ValueError("the reference clip must have both hands in metres at every row")
        span = np.linalg.norm(data["J_left"].mean(axis=1) - data["J_right"].mean(axis=1), axis=1)
        clip = str(data["clip_sha256"])
        hand_frames = data["src_frames"]
    if not np.isfinite(span).all():
        raise ValueError("the reference hand clip has invalid observations")

    obj = hand["T_world_object"]
    walk = (hand["phase"] == "turn") & np.isclose(obj[:, 1, 0], -1., rtol=0., atol=1e-10)
    rows = np.flatnonzero(walk)
    y = obj[rows, 1, 3]
    progress = (y[0] - y) / (y[0] - y[-1])
    anchors = np.array([0., 1/3, 2/3, 1.])
    lateral = np.array([0., .14, .12, 0.])
    dx = PchipInterpolator(anchors, lateral)(progress)

    residual = gaussian_filter1d(span, 1.25) - gaussian_filter1d(span, 9.)
    t = np.linspace(0., 1., len(rows))
    residual = np.interp(t, np.linspace(0., 1., len(span)), residual) * np.hanning(len(rows))
    if not np.any(residual):
        raise ValueError("the reference hand clip has no measurable motion variation")
    dz = .004 * residual / np.max(np.abs(residual))
    offset = np.column_stack((dx, np.zeros(len(rows)), dz))
    obj[rows, :3, 3] += offset
    for point in HAND_POINTS:
        hand[point][rows] += offset
    hand["source"] = np.asarray("synthetic_cup_hand_with_hot3d_bimanual_span_variation")

    out.mkdir(parents=True)
    for asset in parent.iterdir():
        if asset != source and asset.is_file():
            shutil.copy2(asset, out / asset.name)
    np.savez_compressed(out / source.name, **hand)
    (out / "motion_variant.json").write_text(json.dumps({
        "parent_hand_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "variant_hand_sha256": hashlib.sha256((out/source.name).read_bytes()).hexdigest(),
        "bimanual_landmarks_sha256": hashlib.sha256(bimanual.read_bytes()).hexdigest(),
        "bimanual_clip_sha256": clip,
        "bimanual_source_frames": [int(hand_frames[0]), int(hand_frames[-1])],
        "affected_hand_rows": [int(rows[0]), int(rows[-1])],
        "waypoints": [{"progress": float(x), "lateral_offset_m": float(d),
                       "source_hand_row": int(rows[np.argmin(abs(progress-x))]),
                       "world_xy_m": [float(obj[rows[0], 0, 3]+d), float(y[0]+x*(y[-1]-y[0])+.65)]}
                      for x, d in zip(anchors[1:-1], lateral[1:-1])],
        "vertical_peak_m": float(np.max(np.abs(dz))),
    }, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("parent", "bimanual", "out"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    vary(args.parent, args.bimanual, args.out)
