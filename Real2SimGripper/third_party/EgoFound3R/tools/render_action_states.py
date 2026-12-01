"""Annotate a video with pick/place states derived from EgoFound3R contact + wrist depth.

State machine (right hand by default):
    FREE  -> PICK   : contact fraction (dist<20mm) crosses 0.15
    PICK  -> GRASP  : contact drops below 0.06 while the hand has not descended
    GRASP -> LIFT   : wrist depth derivative > +0.03 m/s
    LIFT  -> HOLD   : depth derivative <= 0 (depth peak reached)
    HOLD  -> PLACE  : depth derivative < -0.03 m/s AND contact present  (i.e. moving down onto the surface)
    PLACE -> RELEASED: contact drops below 0.06 after the descent

Note: contact is a per-vertex distance-to-surface field, so a small object held inside the
palm is occluded and contact under-reports during CARRY/HOLD. The state machine therefore
carries the held state by persistence instead of trusting contact alone.

Usage:
    python tools/render_action_states.py --run outputs/<name> --video <video.mp4> [--side right]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location("rpp", REPO / "tools" / "render_pressure_panel.py")
rpp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rpp)

from egohandmetric_prompt.hand_upsampling import build_mano778_hand  # noqa: E402
from hq_video import write_mp4  # noqa: E402
from infer_marker_video import _project_points  # noqa: E402

COLORS = {
    "FREE": (170, 170, 170), "PICK": (0, 215, 0), "GRASP": (0, 200, 90), "LIFT": (0, 215, 255),
    "HOLD": (255, 190, 0), "PLACE": (0, 150, 255), "RELEASED": (150, 150, 150),
}
NOTES = {"HOLD": "contact~0 (object occluded inside palm)"}


def detect_states(near: np.ndarray, depth: np.ndarray, smooth_frames: int = 7,
                  min_lobe: int = 10) -> tuple[np.ndarray, dict]:
    t = len(near)
    # 接触信号先中值+均值平滑，再做滞回，避免逐帧闪断
    k = max(3, smooth_frames | 1)
    from scipy.ndimage import median_filter, uniform_filter1d
    sig = uniform_filter1d(median_filter(np.asarray(near, float), size=k), size=k)
    near = sig
    smooth = np.convolve(np.r_[depth[:1].repeat(7), depth, depth[-1:].repeat(7)],
                         np.ones(15) / 15, mode="same")[7:-7]
    dv = np.gradient(smooth) * 30.0
    state = np.full(t, "FREE", dtype=object)
    bounds = {}
    try:
        pick_a = next(i for i in range(t) if near[i] >= 0.15)
        # PICK 凹谷只在限定窗口内找 (60 帧): 小物体全程贴掌无凹谷 (实测 7.mp4 鸭:
        # near 全程 0.4+, pick_b 一路滑到释放帧 -> lift_a 永不存在 -> 全判 FREE)。
        # 无谷则 PICK 直接到 LIFT (GRASP 段为空), 456 类"抓-放-抓"模式不受影响。
        try:
            pick_b = next(i for i in range(pick_a, min(pick_a + 60, t)) if near[i] < 0.08)
            if pick_b - pick_a < min_lobe:
                raise StopIteration
        except StopIteration:
            pick_b = None
        lift_a = next(i for i in range(pick_b or pick_a, t) if dv[i] > 0.03)
        lift_b = next(i for i in range(lift_a, t) if dv[i] <= 0.0)
        peak = int(np.argmax(smooth))
        drop = 0.95 * smooth[peak]
        place_a = next(i for i in range(peak, t)
                       if smooth[i] < drop and dv[i] < -0.03 and near[i] > 0.10)
        place_b = next(i for i in range(place_a, t) if near[i] < 0.08)
        if place_b - place_a < min_lobe:
            place_b = place_a + min_lobe
    except StopIteration:
        return state, bounds
    _pick_end = pick_b if pick_b is not None else lift_a
    state[pick_a:_pick_end] = "PICK"
    if pick_b is not None:
        state[pick_b:lift_a] = "GRASP"
    state[lift_a:lift_b] = "LIFT"
    state[lift_b:place_a] = "HOLD"
    state[place_a:place_b] = "PLACE"
    if place_b < t:                     # 尾窗不足时 RELEASED 至少留 1 帧 (下游契约)
        state[place_b:] = "RELEASED"
    else:
        place_b = t - 1
        state[place_b:] = "RELEASED"
    bounds = {"PICK": (pick_a, _pick_end), "LIFT": (lift_a, lift_b), "HOLD": (lift_b, place_a),
              "PLACE": (place_a, place_b), "RELEASED": (place_b, t)}
    return state, bounds


def curve_panel(t, near, speed, depth, bounds, width, height) -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax1 = fig.add_axes([0.10, 0.72, 0.87, 0.24])
    ax2 = fig.add_axes([0.10, 0.41, 0.87, 0.24])
    ax3 = fig.add_axes([0.10, 0.10, 0.87, 0.24])
    ax1.plot(t, near, lw=1.2, label="frac(dist<20mm)")
    for name, (a, b) in bounds.items():
        ax1.axvspan(a / 30, b / 30, color="orange", alpha=0.16 if name != "PLACE" else 0.26)
        ax1.text((a + b) / 60, 0.42, name, fontsize=6, ha="center", color="#333")
    ax1.set_ylim(-0.02, 0.48)
    ax1.legend(fontsize=7, loc="upper left")
    ax1.set_ylabel("contact", fontsize=8)
    ax1.set_title("contact / speed / wrist depth with detected states", fontsize=9)
    ax2.plot(t, speed, lw=1.2, color="tab:red")
    ax2.set_ylabel("speed m/s", fontsize=8)
    ax3.plot(t, depth, lw=1.2, color="tab:green")
    ax3.set_ylabel("wrist z m", fontsize=8)
    ax3.set_xlabel("time (s)", fontsize=8)
    for a in (ax1, ax2, ax3):
        a.set_xlim(0, t[-1])
        a.grid(alpha=0.25)
        a.tick_params(labelsize=7)
    fig.canvas.draw()
    box1, box3 = ax1.get_window_extent(), ax3.get_window_extent()
    fig.savefig("/tmp/_action_panel.png", dpi=100)
    img = cv2.imread("/tmp/_action_panel.png")
    return img, (int(box1.x0), int(box1.x1), int(box3.y0), int(box1.y1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--side", choices=("left", "right"), default="right")
    ap.add_argument("--video-w", type=int, default=0, help="0 keeps the source video width")
    ap.add_argument("--layout", choices=("below", "right"), default="below")
    ap.add_argument("--no-mesh", action="store_true")
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args()

    payload = torch.load(args.run / "inference_output.pt", map_location="cpu", weights_only=False)
    side = 1 if args.side == "right" else 0
    T = int(payload["T_R"])
    hand = payload["metric_predictions"]["hand"]
    hand778 = build_mano778_hand(hand)
    verts = hand778["vertex_xyz_metric"].float()
    score = hand778["vertex_contact_probability"].float()
    faces = hand778["marker_faces"].numpy()
    joints = payload["joint_xyz"].float()
    intr = payload["hand_projection_K_full"].float()

    dist = hand["vertex_contact_distance_metric"][:, side].float()
    near = (dist < 0.02).float().mean(-1).numpy()
    depth = joints[:, side, 0, 2].numpy()
    speed = np.r_[(joints[1:, side, 0] - joints[:-1, side, 0]).norm(dim=-1).numpy() * 30, 0.0]
    t = np.arange(T) / 30.0
    state, bounds = detect_states(near, depth)

    src_h, src_w = payload["image_size_hw"]
    cap = cv2.VideoCapture(str(args.video))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or src_w
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or src_h
    vw = args.video_w if args.video_w > 0 else vid_w
    vh = int(round(vw * vid_h / vid_w))
    uv, _ = _project_points(verts, intr)
    uv = (uv * torch.tensor([vw / src_w, vh / src_h])).numpy()
    lut = rpp.color_lut()

    vis = payload["vertex_visibility_logits"].float().sigmoid().mean(-1)
    spread = (hand["vertex_xyz_metric"].float()
              - hand["vertex_xyz_metric"].float().mean(2, keepdim=True)).norm(dim=-1).mean(-1)
    keep = (payload["hand_metric_valid_full"].bool() & (vis > 0.15) & (spread > 0.035)).numpy()

    panel_w = vw if args.layout == "below" else int(vw * 1.32)
    panel_h = max(300, int(panel_w * 0.52))
    panel, (px0, px1, py0, py1) = curve_panel(t, near, speed, depth, bounds, panel_w, panel_h)

    header = 92
    def rows():
        for i in range(T):
            ok, frame = cap.read()
            if not ok:
                break
            img = cv2.resize(frame, (vw, vh))
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if not args.no_mesh:
                for s in (0, 1):
                    if not keep[i, s]:
                        continue
                    pts = verts[i, s].numpy()
                    normals = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])
                    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
                    shade = (0.45 + 0.55 * np.abs(normals[:, 2])).astype(np.float32)
                    m, val, sh = rpp.rasterize(uv[i, s], verts[i, s, :, 2].numpy(), score[i, s].numpy(),
                                               faces, shade, (vh, vw))
                    color = (lut[(np.clip(val, 0, 1) * 255).astype(np.uint8)].astype(np.float32)
                             * (0.55 + 0.45 * sh)[..., None]).astype(np.uint8)
                    alpha = (m.astype(np.float32) * 0.62)[..., None]
                    rgb = (rgb * (1 - alpha) + color * alpha).astype(np.uint8)
            out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            st = state[i]
            color = COLORS[st]
            shade_box = out.copy()
            cv2.rectangle(shade_box, (0, 0), (vw, header), (18, 18, 18), -1)
            out = cv2.addWeighted(shade_box, 0.62, out, 0.38, 0)
            cv2.putText(out, st, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
            cv2.putText(out, "t=%.2fs  f=%d" % (t[i], i), (vw - 135, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (230, 230, 230), 1)
            cv2.rectangle(out, (vw - 135, 26), (vw - 8, 42), (65, 65, 65), -1)
            bar = int(127 * min(1.0, near[i] / 0.45))
            cv2.rectangle(out, (vw - 135, 26), (vw - 135 + bar, 42), color, -1)
            cv2.putText(out, "c %.2f  z %.2f" % (near[i], depth[i]), (vw - 135, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1)
            if st in NOTES:
                cv2.putText(out, NOTES[st], (12, header - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (205, 205, 205), 1)
            frame_panel = panel.copy()
            xx = int(px0 + (i / max(T - 1, 1)) * (px1 - px0))
            cv2.line(frame_panel, (xx, py0), (xx, py1), (0, 255, 255), 2)
            if args.layout == "below":
                if frame_panel.shape[1] != vw:
                    scale = vw / frame_panel.shape[1]
                    frame_panel = cv2.resize(frame_panel, (vw, int(frame_panel.shape[0] * scale)))
                yield {"annotated_pickplace": np.concatenate([out, frame_panel], 0)}
            else:
                yield {"annotated_pickplace": np.concatenate([out, frame_panel], 1)}
    write_mp4((next(iter(d.values())) for d in rows()), args.run / "annotated_pickplace.mp4", 30.0)
    cap.release()

    info = {"side": args.side, "states": {k: [int(v[0]), int(v[1])] for k, v in bounds.items()},
            "seconds": {k: [round(v[0] / 30, 2), round(v[1] / 30, 2)] for k, v in bounds.items()},
            "counts": {s: int((state == s).sum()) for s in set(state.tolist())}}
    if args.gif:
        from PIL import Image
        handle = cv2.VideoCapture(str(args.run / "annotated_pickplace.mp4"))
        step = max(1, round((handle.get(cv2.CAP_PROP_FPS) or 30) / 15))
        frames, index = [], 0
        while True:
            ok, frame = handle.read()
            if not ok:
                break
            if index % step == 0:
                w = min(760, frame.shape[1])
                small = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])),
                                   interpolation=cv2.INTER_AREA)
                frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).quantize(colors=128))
            index += 1
        handle.release()
        if frames:
            gif = args.run / "annotated_pickplace.gif"
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=67, loop=0, optimize=True)
            info["gif"] = str(gif)
    (args.run / "state_labels.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
