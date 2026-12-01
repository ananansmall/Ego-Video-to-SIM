from pathlib import Path
import hashlib, json
import cv2
import imageio.v2 as imageio
import numpy as np

base = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review/round3/hot3d')
source = base / '002088_rgb_rectified.mp4'
tracks = base / 'matched_stage0.npz'
out = base / 'hot3d_002088_gt_vs_ef3r.mp4'
links = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
colors = ((0,170,255),(255,130,45))  # left, right; OpenCV BGR

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def text(img, value, xy, scale=.62, color=(245,247,250)):
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (12,14,18), 3, cv2.LINE_AA)
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def draw_hand(img, uv, color):
    pts = np.asarray(uv, float)
    good = np.isfinite(pts).all(axis=1) & (np.abs(pts) < 4096).all(axis=1)
    for a,b in links:
        if good[a] and good[b]:
            cv2.line(img, tuple(np.rint(pts[a]).astype(int)), tuple(np.rint(pts[b]).astype(int)), color, 2, cv2.LINE_AA)
    for j,p in enumerate(pts):
        if good[j] and 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
            cv2.circle(img, tuple(np.rint(p).astype(int)), 5 if j == 0 else 3, color, -1, cv2.LINE_AA)

def draw_pad(img, uv, color):
    p = np.asarray(uv, float)
    if np.isfinite(p).all() and 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
        cv2.drawMarker(img, tuple(np.rint(p).astype(int)), color, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

with np.load(tracks, allow_pickle=False) as z:
    src = z['src_frames'].astype(int)
    gt_uv, ef_uv = z['gt_joint_uv'], z['ef3r_joint_uv']
    gt_pad, ef_pad = z['gt_pad_uv'], z['ef3r_pad_uv']
    valid, gt_visible, matched = z['valid'], z['gt_visible'], z['matched']
    high, pad_error, rot_error = z['high_frame'], z['pad_error_mm'], z['rot_error_deg']
    ts = z['source_timestamp_ns']
    assert gt_uv.shape == ef_uv.shape == (len(src),2,21,2)

reader = imageio.get_reader(source)
meta = reader.get_meta_data()
assert float(meta['fps']) == 30.0
assert len(src) == 150 and int(max(src)) < reader.count_frames()
with imageio.get_writer(out, fps=30, macro_block_size=8, quality=8, ffmpeg_log_level='error', ffmpeg_params=['-threads','2','-movflags','+faststart']) as video:
    for k, frame_id in enumerate(src):
        raw = np.asarray(reader.get_data(int(frame_id)))
        if raw.shape[:2] != (512,512):
            raise ValueError(f'unexpected source shape at frame {frame_id}: {raw.shape}')
        canvas = np.full((632,1120,3), (20,23,29), np.uint8)
        gt_img = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
        ef_img = gt_img.copy()
        for side,color in enumerate(colors):
            if gt_visible[k,side]:
                draw_hand(gt_img, gt_uv[k,side], color)
                draw_pad(gt_img, gt_pad[k,side], color)
            if valid[k,side]:
                draw_hand(ef_img, ef_uv[k,side], color)
                draw_pad(ef_img, ef_pad[k,side], color)
        canvas[64:576,32:544] = gt_img
        canvas[64:576,576:1088] = ef_img
        sec = (int(ts[k]) - int(ts[0])) * 1e-9
        text(canvas, 'HOT3D 002088  |  SOURCE F%03d  |  %.2f s%s' % (frame_id, sec, '  |  EF3R HIGH' if high[k] else ''), (32,34), .66)
        text(canvas, 'GT REFERENCE  (left + right hands)', (42,600), .58)
        text(canvas, 'EF3R PREDICTION  (left + right hands)', (586,600), .58)
        cv2.rectangle(canvas,(32,64),(543,575),(95,100,108),1)
        cv2.rectangle(canvas,(576,64),(1087,575),(95,100,108),1)
        vals=[]
        for side,name in enumerate(('L','R')):
            p, r = pad_error[k,side], rot_error[k,side]
            vals.append('%s pad %s / rot %s' % (name, '%.1fmm'%p if np.isfinite(p) else 'n/a', '%.1fdeg'%r if np.isfinite(r) else 'n/a'))
        text(canvas, ' | '.join(vals) + '    matched L/R=%d/%d' % (matched[k,0],matched[k,1]), (32,623), .48, (195,205,216))
        video.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
reader.close()
meta_out = {'source_video':str(source),'source_sha256':sha(source),'matched_stage0':str(tracks),'matched_stage0_sha256':sha(tracks),'output':str(out),'frames':len(src),'fps':30,'source_rows':src.tolist(),'render':'sample-aligned source frames; left GT hand joints/pads and right EF3R joints/pads; no physics render'}
(base/'hot3d_002088_gt_vs_ef3r.json').write_text(json.dumps(meta_out,indent=2)+'\n')
print(json.dumps({'output':str(out),'frames':len(src),'fps':30,'source_sha256':meta_out['source_sha256'],'matched_stage0_sha256':meta_out['matched_stage0_sha256'],'bytes':out.stat().st_size},indent=2))
