"""S2 v2: occluded-grasp evidence with correctly composed glove hands.

glove_world = wrist_tracker_T @ glove_local_points (MANO 21 joints, wrist-local).
Hand evidence: composed gloves (primary), wrist trackers (position), tactile 17-zone,
AGILE/ef3r anchors F460/F467/F509/F584, backprop candidates F405/F418.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
NECK_UP = np.array([0., 0., 1.])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mocap', type=Path, required=True)
    ap.add_argument('--anchors', type=Path, required=True)
    ap.add_argument('--backprop', type=Path, required=True)
    ap.add_argument('--scene-audit', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    moc = np.load(args.mocap, allow_pickle=True)
    ids = moc['video_frame_index'].astype(int)
    row_of = {int(f): i for i, f in enumerate(ids)}
    origin = np.array([0., 0., -float(moc['ground_y_m'])])
    roles = list(moc['tracker_roles'])
    lw_role, rw_role = roles.index('left_wrist'), roles.index('right_wrist')

    def hand_world(f, side):
        r = row_of[f]
        role = lw_role if side == 'left' else rw_role
        C = moc['tracker_position'][r, role].astype(float) @ SIM.T + origin
        Rm = SIM @ moc['tracker_rotation'][r, role].astype(float)
        local = (moc[f'glove_{side}_points'][r].astype(float) @ SIM.T) if side == 'left' else \
                (moc[f'glove_{side}_points'][r].astype(float) @ SIM.T)
        pts = local @ Rm.T + C
        return pts, C, Rm

    scene = json.load(open(args.scene_audit))
    rack_top = float(scene['rack_slab_top_z'])
    counter_top = float(scene['counter_slab_top_z'])

    raw = open(args.anchors).read().rstrip()
    if raw.endswith('\\n'):
        raw = raw[:-2]
    doc = json.loads(raw)
    anchors = {int(a['source_frame']): a for a in doc['anchor_poses']}
    scale = float(doc['scale_m_per_unit'])

    # --- anchor poses with mesh-aware neck axis (mesh local +y = neck) ---
    anchor_rows = []
    for f in sorted(anchors):
        T = np.asarray(anchors[f]['T_metric_from_scaled_local'])
        neck = T[:3, 1]
        c = T[:3, 3]
        entry = dict(frame=f, ras_frame=anchors[f].get('ras_frame'),
                     confidence=anchors[f].get('confidence'),
                     center=c.tolist(), neck_axis_world=neck.tolist(),
                     neck_vs_up_deg=float(np.degrees(np.arccos(np.clip(neck[2], -1, 1)))),
                     evidence=anchors[f].get('evidence'))
        # hand residuals with composed gloves
        ptsL, cl, _ = hand_world(f, 'left')
        ptsR, cr, _ = hand_world(f, 'right')
        entry['left_wrist_tracker_dist_mm'] = float(np.linalg.norm(c - cl) * 1000)
        entry['left_palm_centroid_dist_mm'] = float(np.linalg.norm(c - ptsL.mean(0)) * 1000)
        entry['right_wrist_tracker_dist_mm'] = float(np.linalg.norm(c - cr) * 1000)
        entry['right_palm_centroid_dist_mm'] = float(np.linalg.norm(c - ptsR.mean(0)) * 1000)
        anchor_rows.append(entry)

    # --- tactile first contact + per-hand contact series F394-583 ---
    frames = [f for f in range(394, 584) if f in row_of]
    tactile_series = {}
    for hand in ('left', 'right'):
        key = 'tactile_L_L4_contact' if hand == 'left' else 'tactile_R_L4_contact'
        coarse_key = 'tactile_L_coarse_contact' if hand == 'left' else 'tactile_R_coarse_contact'
        l4 = moc[key]
        coarse = moc[coarse_key]
        contact_frames = [f for f in frames if l4[row_of[f]].any()]
        coarse_frames = [f for f in frames if coarse[row_of[f]].any()]
        tactile_series[hand] = dict(
            first_l4_frame=contact_frames[0] if contact_frames else None,
            l4_contact_count=len(contact_frames),
            first_coarse_frame=coarse_frames[0] if coarse_frames else None,
            coarse_contact_count=len(coarse_frames),
            l4_frames=contact_frames)

    # --- carry-hand decision: contact+proximity over F460-583 ---
    def wrist(f, side):
        r = row_of[f]
        return moc['tracker_position'][r, lw_role if side == 'left' else rw_role].astype(float) @ SIM.T + origin

    rel = anchors[460]['T_metric_from_scaled_local']
    # grasp-relative offset of flask center to chosen hand (left per F509 tactile)
    ptsL, cl, Rl = hand_world(460, 'left')
    c460 = np.asarray(anchors[460]['T_metric_from_scaled_local'])[:3, 3]
    T_rel_left = np.linalg.inv(np.r_[np.c_[Rl, cl], [[0, 0, 0, 1]]]) @ np.r_[np.c_[np.eye(3), c460], [[0, 0, 0, 1]]]
    contact_score = {'left': len(tactile_series['left']['l4_frames']),
                     'right': len(tactile_series['right']['l4_frames'])}
    carry = dict(contact_score_l4_F394_583=contact_score,
                 chosen='left' if contact_score['left'] >= contact_score['right'] else 'right',
                 grasp_relative_T_hand_to_flask_center=T_rel_left.tolist(),
                 note='relative transform measured at F460 anchor on the chosen hand')

    # --- initial pose candidates on the rack (mesh-aware) ---
    f460 = np.asarray(anchors[460]['T_metric_from_scaled_local'])
    neck460 = f460[:3, 1]
    neck_horiz = neck460.copy()
    neck_horiz[2] = 0.
    n = float(np.linalg.norm(neck_horiz))
    neck_horiz = neck_horiz / n if n > 1e-9 else np.array([1., 0., 0.])
    half_w = 0.0763 / 2
    candidates = dict(
        side_lying_neck_fwd=dict(center_z=rack_top + half_w,
            axis_xy=neck_horiz[:2].tolist(),
            rot_axis_deg_to_F460_horizontal=float(np.degrees(np.arccos(np.clip(
                float(neck_horiz @ neck460 / max(float(np.linalg.norm(neck460)), 1e-9)), -1, 1)))),
            note='flask lying on rack, horizontal axis matched to F460 yaw; minimal-motion continuity'),
        upright_neck_up=dict(center_z=rack_top + 0.1443 / 2, axis=[0., 0., 1.],
            note='standing on base; would need ~90deg in-oven rotation before F460'),
        inverted_rim_down=dict(center_z=rack_top + 0.1443 / 2, axis=[0., 0., -1.],
            note='rim 27.6mm contact; needs flip before F460'),
    )
    chosen = 'side_lying_neck_fwd'

    # --- trajectory labels ---
    labels = []
    for f in range(303, 621):
        if f in anchors:
            labels.append(dict(frame=f, kind='object_anchor'))
        elif f <= 459:
            labels.append(dict(frame=f, kind='unobserved_initial'))
        elif f <= 583:
            labels.append(dict(frame=f, kind='hand_attached_interpolation'))
        elif f <= 586:
            labels.append(dict(frame=f, kind='release_separation'))
        else:
            labels.append(dict(frame=f, kind='static_on_counter'))
    counts = {}
    for lab in labels:
        counts[lab['kind']] = counts.get(lab['kind'], 0) + 1

    out = dict(rack_top_z=rack_top, counter_top_z=counter_top,
               flask=dict(scale_m_per_unit=scale, height_m=0.1443, width_m=0.0763,
                          neck='local +y', mesh_sha256='ec29b75c20d99cf8ce2211394cfaa7d2124d5ce71ab3941a70e2890a24051d53'),
               anchors=anchor_rows,
               tactile_series=tactile_series,
               carry_hand_decision=carry,
               initial_pose=dict(candidates=candidates, chosen=chosen,
                  rationale='horizontal-axis continuity with F460/F467; upright requires an '
                            'in-oven rotation with no visual support; final validation happens '
                            'at spawn via the free-body stability probe against the rack slab.'),
               trajectory_labels_counts=counts,
               event_bounds=doc['observed_event_bounds'],
               unobserved=doc['unobserved_or_uncertain'])
    args.out.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ('anchors', 'tactile_series', 'carry_hand_decision',
                                          'initial_pose', 'trajectory_labels_counts')},
                     indent=2)[:4000], flush=True)


if __name__ == '__main__':
    main()
