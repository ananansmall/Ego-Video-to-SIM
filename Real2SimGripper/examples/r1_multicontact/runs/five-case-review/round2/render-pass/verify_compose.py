#!/usr/bin/env python3
"""render-pass 视频验收：帧数/fps/左面板↔源帧、右面板↔sim 渲染帧、物理时钟。

用法：
  verify_compose.py COMPOSED.mp4 SOURCE.mp4 TRACE.npz OUT.json [--sim SIM.mp4] [--full]

左栏裁剪坐标与 scripts/render_source_and_sim.py:194-197 的粘贴几何一致；
右栏 sim 面板粘贴于 (416,40) 尺寸 960x720（render_source_and_sim.py:197）。
时钟核对同 trace-iface/verify_ep4_video.py：视频墙钟帧起点 k/fps 与
trace 物理帧起点 sim_time_s[k]-steps[k]/dt_hz 对比（dt_hz=250）。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TRACE_DT_HZ = 250.0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    video, source, trace_path, out_json = args[:4]
    sim_path = None
    full = False
    ego = False
    rest = sys.argv[1:]
    if "--sim" in rest:
        sim_path = rest[rest.index("--sim") + 1]
    full = "--full" in rest
    ego = "--ego" in rest

    trace = np.load(trace_path, allow_pickle=False)
    source_frames = np.asarray(trace["source_frames"], int)
    sim_time = np.asarray(trace["sim_time_s"], float)
    playback_fps = float(trace["playback_fps"])
    steps = (np.asarray(trace["physics_substeps"], int)
             if "physics_substeps" in trace.files else np.zeros(len(source_frames), int))

    cap = cv2.VideoCapture(video)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    check = {
        "composed_video": str(video),
        "sim_render": str(sim_path) if sim_path else None,
        "output_frame_count": len(frames),
        "output_fps": out_fps,
        "trace_rows": len(source_frames),
        "trace_playback_fps": playback_fps,
        "frame_count_match": len(frames) == len(source_frames),
        "fps_is_physical_playback": abs(out_fps - playback_fps) < 0.02,
        "clock_check": [],
        "pixel_checks": [],
        "sim_checks": [],
    }

    def source_frame(index):
        reader = cv2.VideoCapture(source)
        reader.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = reader.read()
        reader.release()
        if not ok:
            raise RuntimeError(f"cannot decode source frame {index}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def contain_shape(src_w, src_h, box_w=405, box_h=720):
        scale = min(box_w / src_w, box_h / src_h)
        return int(round(src_w * scale)), int(round(src_h * scale))

    src0 = source_frame(int(source_frames[0]))
    h0, w0 = src0.shape[:2]
    pw, ph = contain_shape(w0, h0)
    x0, y0 = (408 - pw) // 2, 40 + (720 - ph) // 2

    def left_panel(frame):
        return frame[y0:y0 + ph, x0:x0 + pw]

    def resized_source(index):
        return cv2.resize(source_frame(index), (pw, ph), interpolation=cv2.INTER_AREA).astype(np.int16)

    sim_frames = None
    if sim_path:
        scap = cv2.VideoCapture(sim_path)
        sim_frames = []
        while True:
            ok, frame = scap.read()
            if not ok:
                break
            sim_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scap.release()
        check["sim_frame_count"] = len(sim_frames)

    rows = range(len(frames)) if full else (0, len(frames) // 2, len(frames) - 1)
    for row in rows:
        src_index = int(source_frames[row])
        if ego:
            # --ego: 导出的是原尺寸全幅帧（带盖字），遮住上下文字带后整帧对比。
            got = frames[row].astype(np.int16)
            want = source_frame(src_index).astype(np.int16)
            hband = min(50, got.shape[0] // 12)
            got = got[hband:got.shape[0] - hband]
            want = want[hband:want.shape[0] - hband]
            mae = float(np.abs(got - want).mean())
        else:
            got = left_panel(frames[row]).astype(np.int16)
            want = resized_source(src_index)
            mae = float(np.abs(got - want).mean())
        wall_start = row / playback_fps
        if steps[row] > 0:
            phys_start = float(sim_time[row] - steps[row] / TRACE_DT_HZ)
            clock_gap = float(abs(wall_start - phys_start))
            clock_mode = "frame_start (sim_time_s - substeps/250)"
        else:
            # trace 无 physics_substeps：帧起点不可从 trace 推出，改为核对
            # 「相邻行物理间隔 vs 1/fps」差 <= 1 个 250 Hz 子步（帧末口径）。
            j = min(row + 1, len(sim_time) - 1)
            i = max(row - 1, 0) if row == len(sim_time) - 1 else row
            phys_gap = float(sim_time[j] - sim_time[i]) if j != i else 1.0 / TRACE_DT_HZ
            wall_gap = (j - i) / playback_fps
            clock_gap = float(abs(phys_gap - wall_gap))
            phys_start = float(sim_time[row])
            clock_mode = "frame_gap (no substeps in trace; frame-end clock)"
        entry = {
            "row": row, "expected_source_frame": src_index,
            "left_panel_mae_vs_source_frame": round(mae, 4),
            "matches_source_frame": bool(mae < 3.0),
            "video_wall_start_s": round(wall_start, 5),
            "trace_phys_clock": round(phys_start, 5),
            "clock_mode": clock_mode,
            "clock_gap_s": round(clock_gap, 5),
            "within_one_substep": bool(clock_gap <= 1 / TRACE_DT_HZ + 2e-3),
        }
        check["clock_check"].append({"row": row, "gap_s": entry["clock_gap_s"],
                                     "clock_mode": clock_mode,
                                     "within_one_substep": entry["within_one_substep"]})
        check["pixel_checks"].append({k: entry[k] for k in
                                      ("row", "expected_source_frame", "left_panel_mae_vs_source_frame",
                                       "matches_source_frame")})
        if sim_frames is not None:
            # four_views.mp4 与合成输出都是 H.264：同帧 MAE 含双重压缩噪声（约 4-5），
            # 判定改为「同帧 MAE < 8 且小于两个邻帧方向的 MAE」（真错位时邻帧更优）。
            sim = cv2.resize(sim_frames[row], (960, 720), interpolation=cv2.INTER_AREA).astype(np.float32)
            right = frames[row][40:40 + 720, 416:416 + 960].astype(np.float32)
            smae = float(np.abs(right - sim).mean())
            neighbors = {}
            for k in (-1, 1):
                j = row + k
                if 0 <= j < len(sim_frames):
                    neighbors[k] = float(np.abs(
                        right - cv2.resize(sim_frames[j], (960, 720),
                                           interpolation=cv2.INTER_AREA).astype(np.float32)).mean())
            best_neighbor = min(neighbors.values()) if neighbors else float("inf")
            check["sim_checks"].append({
                "row": row, "right_panel_mae_vs_sim_frame": round(smae, 4),
                "neighbor_mae": {str(k): round(v, 4) for k, v in neighbors.items()},
                "compression_noise_bound": 8.0,
                "matches_sim_frame": bool(smae < 8.0 and smae < best_neighbor)})

    check["all_frame_mapping_ok"] = all(p["matches_source_frame"] for p in check["pixel_checks"])
    check["physical_clock_ok"] = all(c["within_one_substep"] for c in check["clock_check"])
    if sim_frames is not None:
        check["all_sim_mapping_ok"] = bool(check["sim_checks"]) and all(
            s["matches_sim_frame"] for s in check["sim_checks"])
        check["sim_count_match"] = len(sim_frames) == len(source_frames)
    with open(out_json, "w") as f:
        json.dump(check, f, indent=2, ensure_ascii=False)
    summary = {k: check[k] for k in ("frame_count_match", "fps_is_physical_playback",
                                     "all_frame_mapping_ok", "physical_clock_ok")}
    if sim_frames is not None:
        summary["all_sim_mapping_ok"] = check["all_sim_mapping_ok"]
        summary["sim_count_match"] = check["sim_count_match"]
    print(json.dumps(summary, indent=2))
    bad = [p for p in check["pixel_checks"] if not p["matches_source_frame"]]
    if bad:
        print("FAILED source-frame rows:", json.dumps(bad[:8]))
    bad_sim = [s for s in check.get("sim_checks", []) if not s["matches_sim_frame"]]
    if bad_sim:
        print("FAILED sim rows:", json.dumps(bad_sim[:8]))
    ok = (check["frame_count_match"] and check["fps_is_physical_playback"]
          and check["all_frame_mapping_ok"] and check["physical_clock_ok"])
    if sim_frames is not None:
        ok = ok and check["all_sim_mapping_ok"] and check["sim_count_match"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
