"""ep4 视频验收：首/中/末帧与源帧像素对照、物理时钟核对。"""
import json
import sys

import cv2
import imageio.v2 as iio
import numpy as np

VIDEO = sys.argv[1]
SOURCE = sys.argv[2]
TRACE = sys.argv[3]
OUT = sys.argv[4]

trace = np.load(TRACE, allow_pickle=False)
source_frames = np.asarray(trace['source_frames'], int)
sim_time = np.asarray(trace['sim_time_s'], float)
playback_fps = float(trace['playback_fps'])

cap = cv2.VideoCapture(VIDEO)
out_fps = float(cap.get(cv2.CAP_PROP_FPS))
out_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()

check = {
    'composed_video': VIDEO,
    'output_frame_count': len(frames),
    'output_fps': out_fps,
    'trace_rows': len(source_frames),
    'trace_playback_fps': playback_fps,
    'frame_count_match': len(frames) == len(source_frames),
    'fps_is_physical_playback': abs(out_fps - playback_fps) < 0.01,
    'clock_check': [],
    'pixel_checks': [],
}


def composed_left_panel(frame):
    # 左侧面板在画布 (416-405)//2=5, 40+(720-h)//2 起，宽高由 contain 决定；直接裁整个左栏区域。
    return frame[:, 0:414]


def source_frame(index):
    reader = cv2.VideoCapture(SOURCE)
    reader.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = reader.read()
    reader.release()
    if not ok:
        raise RuntimeError(f'cannot decode source frame {index}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def contain_pil_shape(src_w, src_h, box_w=405, box_h=720):
    scale = min(box_w / src_w, box_h / src_h)
    return int(round(src_w * scale)), int(round(src_h * scale))


src_probe = source_frame(0)
h0, w0 = src_probe.shape[:2]
pw, ph = contain_pil_shape(w0, h0)
x0, y0 = (408 - pw) // 2, 40 + (720 - ph) // 2


def left_panel(frame):
    return frame[y0:y0 + ph, x0:x0 + pw]


def resized_source(index):
    img = source_frame(index)
    img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
    return img.astype(np.int16)


for label, row in (('first', 0), ('middle', len(frames) // 2), ('last', len(frames) - 1)):
    src_index = int(source_frames[row])
    got = left_panel(frames[row]).astype(np.int16)
    want = resized_source(src_index)
    mae = float(np.abs(got - want).mean())
    same = mae < 3.0
    # 半速物理时钟对齐：trace 的 sim_time_s[k] 是第 k 行子步累积后的帧末时刻；
    # 帧起点物理时间 = sim_time_s[k] - steps[k]/250。视频墙钟帧起点 = k/playback_fps。
    # 两者须在同一物理时钟上重合（容差：1 个 250 Hz 子步 + fps 容器舍入 2 ms）。
    steps = np.asarray(trace['physics_substeps'], int)
    wall_start = row / playback_fps
    phys_start = float(sim_time[row] - steps[row] / 250)
    clock_gap = float(abs(wall_start - phys_start))
    check['clock_check'].append({
        'row': row, 'video_wall_start_s': round(wall_start, 5),
        'trace_phys_frame_start_s': round(phys_start, 5),
        'trace_sim_frame_end_s': float(sim_time[row]), 'gap_s': round(clock_gap, 5),
        'within_one_substep': clock_gap <= 1 / 250 + 2e-3})
    check['pixel_checks'].append({
        'position': label, 'video_row': row, 'expected_source_frame': src_index,
        'left_panel_mae_vs_source_frame': round(mae, 4), 'matches_source_frame': bool(same)})
    print(f"{label}: video row {row} vs source F{src_index}: MAE={mae:.3f} match={same}; "
          f"wall_start={wall_start:.4f}s phys_start={phys_start:.4f}s gap={clock_gap*1000:.2f}ms")

check['all_frame_mapping_ok'] = all(p['matches_source_frame'] for p in check['pixel_checks'])
check['physical_clock_ok'] = all(c['within_one_substep'] for c in check['clock_check'])
with open(OUT, 'w') as f:
    json.dump(check, f, indent=2, ensure_ascii=False)
print(json.dumps({k: check[k] for k in ('frame_count_match', 'fps_is_physical_playback',
                                        'all_frame_mapping_ok', 'physical_clock_ok')}, indent=2))
sys.exit(0 if (check['all_frame_mapping_ok'] and check['physical_clock_ok']
               and check['frame_count_match']) else 1)
