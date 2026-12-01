#!/usr/bin/env python3
"""456：源帧证实接触窗登记 + 新旧 pair 逐窗差分 + 产物 sha256 清单。"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
PF = BASE / 'examples/r1_multicontact/runs/five-case-review/round2/pair-fix/456'


def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as s:
        for c in iter(lambda: s.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


NEW = np.load(PF / 'pair-fixed/paired_targets.npz', allow_pickle=False)
OLD = np.load(BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/paired_targets.npz', allow_pickle=False)
fr_n = NEW['src_frames'].astype(int)
fr_o = OLD['src_frames'].astype(int)
assert np.array_equal(fr_n, fr_o[:len(fr_n)]), 'frame grids must share the prefix'

windows = {'windows': [
    dict(window_id='grasp', object_id='headset_case', hand_side='right', first_frame=71, last_frame=123,
         contact_evidence_frames=[75, 90, 105, 120],
         source_evidence='EgoFound3R state_labels PICK[71,124)；AGILE 手物掩码锚点 F75-120 手贴盒体'
                         '（package 独立手掩码 + F60 深度 -20mm 贴合、F75 首个可判定锚点）',
         agile_native='pair-fix/456/agile-fixed-v2/aligned (object_poses/optimized_mano_joints/camera_data)'),
    dict(window_id='lift_hold', object_id='headset_case', hand_side='right', first_frame=124, last_frame=189,
         contact_evidence_frames=[135, 150, 165, 180],
         source_evidence='state_labels LIFT[124,159)+HOLD[159,190)；v2 物体底离桌 +142mm(F135) 后回落'),
    dict(window_id='place', object_id='headset_case', hand_side='right', first_frame=190, last_frame=229,
         contact_evidence_frames=[195, 210, 225],
         source_evidence='state_labels PLACE[190,230)；v2 物体底接近椅面（F210 -14mm）'),
    dict(window_id='release', object_id='headset_case', hand_side='right', first_frame=230, last_frame=242,
         contact_evidence_frames=[240],
         source_evidence='state_labels RELEASED[230,300) 起；冻结正例 release 事件 F242/F243 开爪')]}
(PF / 'windows.json').write_text(json.dumps(windows, indent=1, ensure_ascii=False) + '\n')

diff_rows = []
for w in windows['windows']:
    lo, hi = w['first_frame'], w['last_frame']
    sel_o = (fr_o >= lo) & (fr_o <= hi)
    sel_n = (fr_n >= lo) & (fr_n <= hi)
    po = OLD['T_world_pad'][sel_o]
    pn = NEW['T_world_pad'][sel_n]
    oo = OLD['T_world_object'][sel_o]
    on = NEW['T_world_object'][sel_n]
    go = OLD['grip'][sel_o]
    gn = NEW['grip'][sel_n]
    assert len(po) == len(pn) == len(oo) == len(on) == len(go) == len(gn)
    dp = np.linalg.norm(pn[:, :3, 3] - po[:, :3, 3], axis=1) * 1000
    da = Rotation.from_matrix(np.swapaxes(po[:, :3, :3], 1, 2) @ pn[:, :3, :3]).magnitude() * 180 / np.pi
    do = np.linalg.norm(on[:, :3, 3] - oo[:, :3, 3], axis=1) * 1000
    dgo = np.linalg.norm(gn - go, axis=1) * 1000
    diff_rows.append(dict(window=w['window_id'], frames=f'{lo}-{hi}', n=int(sel_o.sum()),
                          pad_pos_diff_mm_p50=float(np.median(dp)), pad_pos_diff_mm_max=float(dp.max()),
                          pad_rot_diff_deg_p50=float(np.median(da)), pad_rot_diff_deg_max=float(da.max()),
                          obj_pos_diff_mm_p50=float(np.median(do)), obj_pos_diff_mm_max=float(do.max()),
                          grip_diff_mm_p50=float(np.median(dgo))))

both = fr_o <= 285
outside = (((fr_o < 43) | (fr_o > 274)) & both)
sel_o = outside
sel_n = outside[:len(fr_n)]  # both grids share frames F0..F285 element-wise
dn = np.linalg.norm(NEW['T_world_pad'][sel_n][:, :3, 3] - OLD['T_world_pad'][sel_o][:, :3, 3], axis=1) * 1000
diff_rows.append(dict(window='outside_windows(info, shared 286 frames only)', frames='F0-42,F275-285',
                      n=int(sel_o.sum()),
                      pad_pos_diff_mm_p50=float(np.median(dn)), pad_pos_diff_mm_max=float(dn.max()),
                      pad_rot_diff_deg_p50=None, pad_rot_diff_deg_max=None,
                      obj_pos_diff_mm_p50=None, obj_pos_diff_mm_max=None, grip_diff_mm_p50=None))
(PF / 'window_diffs.json').write_text(json.dumps(diff_rows, indent=1) + '\n')
print(json.dumps(diff_rows, indent=1))

man = {
    'video_456483158_mp4': digest(BASE / 'examples/456483158.mp4'),
    'ras_raw_npz': digest(BASE / 'examples/456483158-mobile-grasp/scene_agile/ras_raw.npz'),
    'geometry_template': digest(BASE / 'examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/geometry.json'),
    'agile_fixed_v2_scene_input': digest(PF / 'agile-fixed-v2/scene_input.json'),
    'agile_fixed_v2_object_poses': digest(PF / 'agile-fixed-v2/aligned/object_poses.npz'),
    'agile_fixed_v2_optimized_mano_joints': digest(PF / 'agile-fixed-v2/aligned/optimized_mano_joints.npz'),
    'agile_fixed_v2_camera_data': digest(PF / 'agile-fixed-v2/aligned/camera_data.npz'),
    'pair_agile_retarget_npz': digest(PF / 'pair-agile-retarget/paired_targets.npz'),
    'pair_fixed_npz': digest(PF / 'pair-fixed/paired_targets.npz'),
    'pair_fixed_geometry': digest(PF / 'pair-fixed/geometry.json'),
    'pair_fixed_contact_refinement': digest(PF / 'pair-fixed/contact_refinement.json'),
    'frozen_package_pair': digest(BASE / 'examples/r1_multicontact/runs/contact-policy-20261117/headset/package-world-base-v2/paired_targets.npz'),
    'windows_json': digest(PF / 'windows.json'),
    'window_diffs_json': digest(PF / 'window_diffs.json'),
}
(PF / 'output_sha256.txt').write_text('\n'.join(f'{v}  {k}' for k, v in man.items()) + '\n')
print(json.dumps(man, indent=1))
