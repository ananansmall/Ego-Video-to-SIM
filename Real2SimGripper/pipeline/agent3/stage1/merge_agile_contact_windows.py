"""Apply registered, robot-retargeted AGILE corrections to a frozen pair.

This entry supports two merge modes:

  * default per-window merge (``merge`` below), used when no corridor policy is
    given or when the windows resolve to several disjoint corridors;
  * corridor-aware merge (``corridor_seam``) used when ``--corridor-policy`` is
    given: windows that share one native correction provenance and are
    contiguous form a single continuous corridor, so interior boundaries do not
    re-blend through the frozen baseline and the outer seams are shaped by the
    shared transition rule.  This is the shared Stage 1 fix for the registered
    456 seams (F73->74 = 100.8 mm and F121->122 = 105.2 mm in the old per-window
    blends) while keeping every outside row bit-exact.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

import corridor_seam


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rigid(poses, count, label):
    if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f'{label}: expected {count} finite 4×4 poses')
    rotations = poses[:, :3, :3]
    if not (np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-5)):
        raise ValueError(f'{label}: invalid SE(3) pose')


def _grasp_alignment_summary(updated, frames, *, finger_half=0.017, z_tol=0.030,
                             object_center_offset=None):
    """Shared add-only evidence: grasp-alignment on the confirmed (weight==1) rows.

    Mirrors the shared Stage 2 screen (large_range_track.grasp_alignment_report)
    but evaluated only on the rows the merged pair actually claims as confirmed
    contact anchors (corridor hand weight == 1).  For those rows the object
    centre must lie in the pad-local bands lateral |y|<=finger_half+grip/2,
    vertical |z|<=z_tol, frontal x in [0.02, 0.12].  object_center_offset
    (round5): measure the mesh centre, not the object frame origin (ep4 flask
    origin sits on its bottom face — an origin-based read shows a constant
    half-mesh-height vertical miss on every properly-centred row).
    Returns a JSON-friendly summary or None when there are no confirmed rows.
    """
    if 'contact_blend' not in updated:
        return None
    pad = np.asarray(updated['T_world_pad'])
    obj = np.asarray(updated['T_world_object'])
    grip = np.asarray(updated['grip'])
    weight = np.asarray(updated['contact_blend'])
    frames = np.asarray(frames)
    n = len(frames)
    sel = (weight >= 1.0 - 1e-9)
    if not sel.any():
        return None
    objc = obj[sel, :3, 3]
    if object_center_offset is not None:
        off = np.asarray(object_center_offset, float)
        objc = objc + np.einsum('nij,j->ni', obj[sel, :3, :3], off)
    loc = np.einsum('nij,nj->ni', pad[sel, :3, :3].transpose(0, 2, 1),
                    objc - pad[sel, :3, 3])
    g = np.max(grip, axis=1)[sel]
    y, z, x = loc[:, 1], loc[:, 2], loc[:, 0]
    fail = np.zeros(sel.sum(), dtype=bool)
    reason = np.full(sel.sum(), '', dtype=object)
    m = np.abs(y) > finger_half + 0.5 * g
    fail[m] = True; reason[m] = 'lateral'
    vz = np.abs(z) > z_tol
    badz = vz & ~fail
    fail[badz] = True; reason[badz] = 'vertical'
    fx = (x < 0.02) | (x > 0.12)
    badx = fx & ~fail
    fail[badx] = True; reason[badx] = 'frontal'
    counts = {str(k): int((reason == k).sum()) for k in np.unique(reason[reason != ''])}
    bad_frames = [int(frames[np.flatnonzero(sel)[i]]) for i in np.flatnonzero(fail)[:50]]
    summary = dict(
        confirmed_rows=int(sel.sum()),
        aligned_rows=int((~fail).sum()),
        misaligned_rows=int(fail.sum()),
        reasons=counts,
        first_misaligned_source_frame=(int(bad_frames[0]) if bad_frames else None),
        max_lateral_mm=round(float(np.abs(y).max() * 1000.0), 1),
        max_vertical_mm=round(float(np.abs(z).max() * 1000.0), 1),
        frontal_x_range_mm=[round(float(x.min() * 1000.0), 1), round(float(x.max() * 1000.0), 1)],
    )
    return summary


def interpolate_pose(old, new, weight):
    result = old.copy()
    relative = Rotation.from_matrix(old[:, :3, :3].transpose(0, 2, 1) @ new[:, :3, :3])
    result[:, :3, :3] = old[:, :3, :3] @ Rotation.from_rotvec(weight[:, None] * relative.as_rotvec()).as_matrix()
    result[:, :3, 3] += weight[:, None] * (new[:, :3, 3] - old[:, :3, 3])
    return result


def merge(baseline, windows, *, allow_sampled_source=False, freeze_object=False):
    frames = baseline['src_frames']
    count = len(frames)
    if frames.ndim != 1 or not count:
        raise ValueError('Baseline needs a source-frame axis')
    differences = np.diff(frames)
    if allow_sampled_source:
        if frames.dtype.kind not in 'iu' or np.any(frames[1:] <= frames[:-1]):
            raise ValueError('Sampled source frames must be strictly increasing integers')
    elif not np.all(differences == 1):
        raise ValueError('Baseline must use one contiguous source-frame axis')
    pad = baseline['T_world_pad_retarget']
    grip = baseline['grip_retarget']
    obj = baseline['T_world_object']
    rigid(pad, count, 'baseline retarget')
    rigid(obj, count, 'baseline object')
    if ('T_world_pad' in baseline and not np.array_equal(baseline['T_world_pad'], pad)
            or 'grip' in baseline and not np.array_equal(baseline['grip'], grip)):
        raise ValueError('The input pair must contain the original retarget commands')
    if grip.shape != (count, 2) or not np.isfinite(grip).all():
        raise ValueError('Baseline must have two calibrated gripper commands per frame')
    object_ids = baseline['object_ids']
    if object_ids.shape != (count,) or object_ids.dtype.kind != 'U':
        raise ValueError('Baseline must have a string object ID on the source-frame axis')
    # Hand-side routing (additive): a window may declare 'hand_side': 'left' to
    # patch the opposite hand's targets (T_world_pad_left / grip_left) while the
    # primary right targets stay bit-exact.  Windows without the field default
    # to the primary right hand, byte-for-byte as before.
    sides = []
    for entry, _ in windows:
        side = str(entry.get('hand_side', 'right')).lower()
        if side not in ('right', 'left'):
            raise ValueError(f"{entry['window_id']}: hand_side must be 'right' or 'left'")
        sides.append(side)
    out_pad_left = out_grip_left = None
    left_valid = None
    if 'left' in sides:
        for key in ('T_world_pad_left', 'grip_left', 'left_pad_valid'):
            if key not in baseline:
                raise ValueError(f'left-hand windows require {key} in the baseline pair')
        out_pad_left = np.asarray(baseline['T_world_pad_left'], float).copy()
        out_grip_left = np.asarray(baseline['grip_left'], float).copy()
        left_valid = np.asarray(baseline['left_pad_valid'], bool)
    weight = np.zeros(count)
    occupied = np.zeros(count, dtype=bool)
    out_pad, out_grip, out_obj = pad.copy(), grip.copy(), obj.copy()
    summary = []
    for (entry, correction), side in zip(windows, sides):
        first, last = entry['first_frame'], entry['last_frame']
        selected = np.flatnonzero((frames >= first) & (frames <= last))
        if len(selected) < 3 or frames[selected[0]] != first or frames[selected[-1]] != last:
            raise ValueError(f"{entry['window_id']}: invalid source-frame interval")
        if occupied[selected].any() or not np.all(object_ids[selected] == entry['object_id']):
            raise ValueError(f"{entry['window_id']}: overlapping patch or object identity mismatch")
        if side == 'left' and not left_valid[selected].all():
            raise ValueError(f"{entry['window_id']}: left window must sit on observed left rows")
        occupied[selected] = True
        if not np.array_equal(correction['source_frames'], frames[selected]):
            raise ValueError(f"{entry['window_id']}: correction does not map exactly to source frames")
        if str(correction['object_id']) != entry['object_id']:
            raise ValueError(f"{entry['window_id']}: correction object identity does not match")
        evidence = np.asarray(entry['contact_evidence_frames'], dtype=int)
        if not len(evidence) or not np.isin(evidence, frames[selected]).all():
            raise ValueError(f"{entry['window_id']}: no in-range source-frame contact evidence")
        w = correction['weight']
        if (w.shape != (len(selected),) or not np.isfinite(w).all() or
                np.any((w < 0) | (w > 1)) or np.any(w[[0, -1]] != 0) or not np.any(w > 0)):
            raise ValueError(f"{entry['window_id']}: weights need nonzero interior and zero boundary")
        for field in ('T_world_pad', 'T_world_object'):
            rigid(correction[field], len(selected), field)
        if freeze_object and not np.array_equal(correction['T_world_object'], obj[selected]):
            raise ValueError('The contact plan changes the frozen object trajectory')
        g = correction['grip']
        if g.shape != (len(selected), 2) or not np.isfinite(g).all() or np.any(g < 0):
            raise ValueError('AGILE correction needs two finite nonnegative jaw commands per frame')
        active = w > 0
        j = selected[active]
        if side == 'right':
            out_pad[j] = interpolate_pose(pad[j], correction['T_world_pad'][active], w[active])
            out_grip[j] = grip[j] + w[active, None] * (g[active] - grip[j])
        else:
            base_left = out_pad_left[j]
            finite_rows = np.isfinite(base_left).all(axis=(1, 2))
            if not finite_rows.all():
                raise ValueError(f"{entry['window_id']}: left window blends into non-finite left rows")
            out_pad_left[j] = interpolate_pose(base_left, correction['T_world_pad'][active], w[active])
            out_grip_left[j] = out_grip_left[j] + w[active, None] * (g[active] - out_grip_left[j])
        if not freeze_object:
            out_obj[j] = interpolate_pose(obj[j], correction['T_world_object'][active], w[active])
        weight[selected] = w
        changed = (np.any(out_pad[j] != pad[j], axis=(1, 2)) | np.any(out_grip[j] != grip[j], axis=1)
                   | np.any(out_obj[j] != obj[j], axis=(1, 2)))
        if side == 'left':
            changed = changed | (np.any(out_pad_left[j] != np.asarray(baseline['T_world_pad_left'], float)[j],
                                        axis=(1, 2))
                                 | np.any(out_grip_left[j] != np.asarray(baseline['grip_left'], float)[j], axis=1))
        if not changed.any():
            raise ValueError(f"{entry['window_id']}: patch made no change to the pair")
        summary.append(dict(window_id=entry['window_id'], hand_side=side, object_id=entry['object_id'],
                            source_frames=[first, last], changed_source_frames=frames[j][changed].tolist(),
                            contact_evidence_frames=evidence.tolist(),
                            native_sha256=entry.get('native_sha256'),
                            correction_sha256=entry.get('correction_sha256')))
    active = weight > 0
    original_pad_object = np.linalg.solve(pad, obj)
    pad_object = baseline.get('T_pad_object', original_pad_object).copy()
    if not np.allclose(pad_object, original_pad_object, atol=1e-5):
        raise ValueError('The baseline pad-to-object transform disagrees with its world poses')
    pad_object[active] = np.linalg.solve(out_pad[active], out_obj[active])
    updated = dict(baseline, T_world_pad=out_pad, T_world_object=out_obj, grip=out_grip,
                   T_pad_object=pad_object, contact_blend=weight)
    if out_pad_left is not None:
        updated['T_world_pad_left'] = out_pad_left
        updated['grip_left'] = out_grip_left
    if 'T_world_gripper' in baseline:
        gripper = baseline['T_world_gripper']
        rigid(gripper, count, 'baseline gripper')
        out_gripper = gripper.copy()
        out_gripper[active] = out_pad[active] @ np.linalg.solve(pad[active], gripper[active])
        original_gripper_object = np.linalg.solve(gripper, obj)
        gripper_object = baseline.get('T_gripper_object', original_gripper_object).copy()
        if not np.allclose(gripper_object, original_gripper_object, atol=1e-5):
            raise ValueError('The baseline gripper-to-object transform disagrees with its world poses')
        gripper_object[active] = np.linalg.solve(out_gripper[active], out_obj[active])
        updated['T_world_gripper'] = out_gripper
        updated['T_gripper_object'] = gripper_object
    return updated, summary


def from_stage0(trace_path, template, metadata):
    """Stage 0 owns motion; the R1 package supplies task labels and assets."""
    with np.load(trace_path, allow_pickle=False) as src:
        frames = template['src_frames']
        axis = src['src_frames']
        if axis.dtype.kind not in 'iu' or frames.dtype.kind not in 'iu' or np.any(np.diff(axis) <= 0):
            raise ValueError('Expected ordered integer source frames')
        rows = np.searchsorted(axis, frames)
        if np.any(rows >= len(axis)) or not np.array_equal(axis[rows], frames):
            raise ValueError('Template timeline is not covered by frozen Stage 0')
        if not np.isclose(float(src['video_fps']), float(template['video_fps']), rtol=1e-5):
            raise ValueError('Stage 0 and R1 source rates differ')
        aliases = metadata.get('object_id_aliases', {})
        ids = [aliases.get(str(v), str(v)) for v in src['object_ids'][rows]]
        if not np.array_equal(ids, template['object_ids']):
            raise ValueError('Stage 0 and template refer to different objects')
        base = {key: template[key] for key in ('src_frames', 'video_fps', 'grip_states',
                                               'object_ids', 'support_ids')}
        for key in ('T_world_pad', 'T_world_object', 'grip', 'hand_observed', 'object_observed',
                    'hand_filled', 'object_filled', 'object_unavailable', 'T_world_pad_left',
                    'left_pad_valid', 'grip_left', 'head_reference_pose', 'head_reference_valid'):
            if key in src:
                base[key] = src[key][rows]
            elif key in ('hand_observed', 'object_observed') or key in template and key in (
                    'T_world_pad_left', 'left_pad_valid', 'grip_left'):
                raise ValueError(f'Stage 0 missing {key}')
        for key in ('hand_observed', 'object_observed'):
            if base[key].dtype.kind != 'b' or base[key].shape != frames.shape:
                raise ValueError(f'{key} must be a boolean mask on the source timeline')
        for key in ('head_reference_world', 'spatial_geometry_sha256', 'spatial_scale_factor'):
            if key in src:
                base[key] = src[key]
        base['base_reference_se2'] = src['base_se2'][rows]
        convention = metadata.get('stage0_base_yaw_convention')
        if convention not in ('world', 'r1_relative', 'legacy', 'incremental'):
            raise ValueError('Specify the frozen Stage 0 base yaw convention')
        base['base_yaw_convention'] = np.array(convention)
        base['T_world_pad_retarget'] = base['T_world_pad']
        base['grip_retarget'] = base['grip']
        return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='Directory containing an unrefined R1 pair')
    parser.add_argument('windows', type=Path, help='JSON window list with correction and native AGILE provenance')
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--stage0', type=Path)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--execution-events', type=Path, help='Reviewed single-cycle grasp and release events on the source timeline')
    parser.add_argument('--corridor-policy', type=Path, help='shared Stage 1 corridor/transition policy JSON '
                        '(round4/shared_stage1_config.json); enables the corridor-aware merge')
    parser.add_argument('--rest-origin-z', type=Path, action='append',
                        help='A04 drop-test JSON (round5 drop_test.py output); its measured '
                             'rest_origin_z replaces the support-top+half arithmetic for seating')
    args = parser.parse_args()
    base_path = args.baseline / 'paired_targets.npz'
    metadata = json.loads(args.windows.read_text())
    provenance = {}
    if args.stage0:
        if not args.video:
            parser.error('--stage0 requires --video')
        for key, path in [('source_video_sha256', args.video), ('stage0_sha256', args.stage0),
                          ('template_pair_sha256', base_path)]:
            provenance[key] = digest(path)
            if provenance[key] != metadata.get(key):
                raise ValueError(f'{key}: wrong input for these registered windows')
        evidence = (args.windows.parent / metadata['world_registration_evidence']).resolve()
        provenance['world_registration_sha256'] = digest(evidence)
        if metadata.get('world_registration_sha256') != provenance['world_registration_sha256']:
            raise ValueError('World registration evidence has changed')
    with np.load(base_path, allow_pickle=False) as template:
        baseline = from_stage0(args.stage0, template, metadata) if args.stage0 else dict(template)
    if "spatial_geometry_sha256" in baseline:
        if digest(args.baseline / "geometry.json") != str(baseline["spatial_geometry_sha256"].item()):
            raise ValueError("Stage 1 geometry is from a different Stage 0 scale")
    sources = []
    for entry in metadata['windows']:
        if args.stage0:
            anchors = np.asarray(entry['contact_evidence_frames'])
            observed = baseline['hand_observed'] & baseline['object_observed']
            # windows produced by the shared geometric solver (no native AGILE
            # triplet) carry their evidence in geometry; they do not need the
            # hand+object co-observed anchor gate that native AGILE windows use.
            # The anchor gate routes per window hand_side: left windows are gated
            # on the left-side observation mask instead of the primary right one.
            if entry.get('generator') != 'unified_geometric_grasp':
                side = str(entry.get('hand_side', 'right')).lower()
                if side == 'left':
                    if 'hand_observed_left' not in baseline and 'left_pad_valid' not in baseline:
                        raise ValueError(f"{entry['window_id']}: left anchor gate needs left masks")
                    observed_left = (np.asarray(baseline.get('hand_observed_left',
                                                             baseline.get('left_pad_valid')), bool)
                                     & baseline['object_observed'])
                    if not np.isin(anchors, baseline['src_frames'][observed_left]).all():
                        raise ValueError(f"{entry['window_id']}: expected observed left-hand anchors")
                elif entry.get('hand_side') != 'right' and entry.get('hand_side') is not None:
                    raise ValueError(f"{entry['window_id']}: hand_side must be 'right' or 'left'")
                elif not np.isin(anchors, baseline['src_frames'][observed]).all():
                    raise ValueError(f"{entry['window_id']}: expected observed primary right-hand anchors")
        correction_path = (args.windows.parent / entry['correction']).resolve()
        # geometric windows have no native AGILE triplet; verify only their
        # generator marker and correction SHA (the geometry evidence lives in the
        # sample assets and the window spec hash)
        if entry.get('generator') == 'unified_geometric_grasp':
            native = {}
            if entry.get('native_sha256'):
                raise ValueError(f"{entry['window_id']}: geometric window must not claim native AGILE hashes")
        else:
            native_path = (args.windows.parent / entry['native_aligned']).resolve()
            files = [native_path / name for name in ('object_poses.npz', 'optimized_mano_joints.npz', 'camera_data.npz')]
            native = {f.name: digest(f) for f in files}
            if native != entry['native_sha256']:
                raise ValueError(f"{entry['window_id']}: native AGILE artifact hash mismatch")
        correction_hash = digest(correction_path)
        if (args.stage0 or 'correction_sha256' in entry) and correction_hash != entry.get('correction_sha256'):
            raise ValueError(f"{entry['window_id']}: correction SHA-256 mismatch")
        with np.load(correction_path, allow_pickle=False) as correction:
            sources.append((entry, dict(correction)))
        entry['correction_sha256'] = correction_hash
    if not sources and not (args.stage0 and metadata.get('no_contact_optimization_reason')):
        raise ValueError('There are no verified AGILE windows to merge')

    # corridor-aware path (shared Stage 1 policy)
    policy_path = args.corridor_policy
    transition_zones = []
    # round5 shared geometry evidence (add-only): mesh-centre offsets (the object
    # frame origin is not always the mesh centre) and the A04 drop-test rest
    # heights per support.  Computed unconditionally so the alignment screens
    # (merge summary + Stage 2 runner) share one origin convention.
    center_offsets = {}
    mesh_verts = {}
    _geo_path = args.baseline / "geometry.json"
    if _geo_path.is_file():
        _geo = json.loads(_geo_path.read_text())
        for _oid, _od in (_geo.get("objects", {}) or {}).items():
            _mesh = str(_od.get("mesh", "")) if isinstance(_od, dict) else ""
            if not _mesh:
                continue
            _mp = args.baseline / _mesh
            try:
                import trimesh as _tm
                if _mp.is_file():
                    _m = _tm.load(str(_mp))
                    center_offsets[_oid] = _m.bounds.mean(axis=0)
                    mesh_verts[_oid] = np.asarray(_m.vertices, float)
            except Exception:
                continue
    rest_z = {}
    if args.rest_origin_z:
        for _rp in args.rest_origin_z:
            _rd = json.loads(Path(_rp).read_text())
            rest_z[str(_rd["support"])] = float(_rd["rest_origin_z"])
    _main_center_offset = center_offsets.get(str(baseline['object_ids'][0]))
    if policy_path is not None and metadata.get('no_contact_optimization_reason') is None and sources:
        policy = json.loads(policy_path.read_text())
        if policy.get('enabled', True):
            corridors = corridor_seam.group_corridors(metadata['windows'])
            if corridors:
                corrections = [source for _, source in sources]
                for c in corridors:
                    approach_observed = bool(
                        metadata['windows'][c.indexes[0]].get('approach_from_observed_pad'))
                    corridor_seam.assemble_corridor(c, metadata['windows'], corrections, baseline,
                                                    policy, fps=float(np.asarray(
                                                        baseline['video_fps']).reshape(-1)[0]),
                                                    hand_observed=baseline.get('hand_observed'),
                                                    src_frames=baseline['src_frames'],
                                                    object_center_offset=_main_center_offset,
                                                    approach_from_observed_pad=approach_observed)
                updated, changed, zones = corridor_seam.apply_corridors(
                    baseline, metadata['windows'], corrections, corridors, policy)
                # Shared Stage 1 alignment (new): on every corridor's confirmed
                # (weight==1, grip-closed) rows, replace the pad with a
                # grasp-aligned frame so the frozen object centre sits at
                # pad-local (0.06,0,0) — inside the Stage 2 grasp-alignment bands
                # (lateral |y|<=finger_half+grip/2, vertical |z|<=z_tol, frontal
                # x in [0.02,0.12]).  This is the shared fix for the registered
                # 0-contact root cause (pad-object geometry miss) on both the
                # native-AGILE (456) and the geometric (ep4) corridors; outside/
                # frozen rows and the object/grip are untouched.
                # Shared Stage 1 object-seating (round5, BEFORE pad alignment so the
                # aligned pads target the seated object): rows inside a corridor whose
                # object origin is within the lift margin of (or below) the A04
                # drop-test rest height are pinned to the measured rest height;
                # clearly-lifted rows keep their planned pose.  Outside/frozen rows
                # bit-exact.  The 50 mm margin covers the source track's pre-grasp
                # rise (456 AGILE track already 30 mm up at the close anchor while
                # the physical box is still on the table — the fingers must close on
                # the SEATED box, then the holder anchor carries it).
                _obj_out, _seated, _pdo = corridor_seam.seat_down_objects(
                    updated, corridors, support_rest_z=rest_z)
                updated["T_world_object"] = _obj_out
                updated["T_pad_object"] = _pdo
                if int(_seated) > 0:
                    updated["seated_nonlift_rows"] = int(_seated)
                corridor_seam.normalize_corridor_pads(
                    updated, corridors,
                    max_seam_step_mm=float(policy.get("transition", {}).get(
                        "max_seam_step_mm", 50.0)),
                    object_center_offset=_main_center_offset,
                    observed_pad=[c.observed_approach_dir for c in corridors])
                summary = []
                for c in corridors:
                    frames_all = np.asarray(baseline['src_frames'])
                    # `changed` is row-indexed; entry_start/exit_end are frame
                    # numbers, so map frames -> row offsets (timeline may not
                    # start at frame 0, e.g. ep4 F531..840).
                    row_lo = int(np.searchsorted(frames_all, c.entry_start))
                    row_hi = int(np.searchsorted(frames_all, c.exit_end))
                    ch = frames_all[np.flatnonzero(changed[row_lo:row_hi + 1]) + row_lo]
                    summary.append(dict(corridor=True, window_id='+'.join(
                        metadata['windows'][i]['window_id'] for i in c.indexes),
                        provenance=c.provenance,
                        source_frames=[c.first_frame, c.last_frame],
                        extended_frames=[int(c.entry_start), int(c.exit_end)],
                        changed_source_frames=ch.tolist(),
                        transition_zones=c.transition_zones,
                        notes=c.notes))
                transition_zones = [z for c in corridors for z in c.transition_zones]
                # Shared Stage 1 aperture widening (round5 wiring): the confirmed
                # rows close ONTO the object width along pad +Y (round-4 root
                # cause on 456: frozen AGILE aperture 15 mm vs 44 mm box width —
                # the fingers could never straddle).  Approach rows open to
                # GRIP_MAX so the object can enter the fingers.
                updated = corridor_seam.widen_grasp_aperture(
                    updated, corridors, object_meshes=mesh_verts, open_approach=True)
            else:
                updated, summary = merge(baseline, sources)
        else:
            updated, summary = merge(baseline, sources)
    else:
        updated, summary = merge(baseline, sources)

    frames = updated['src_frames']
    covered = np.zeros(len(frames), dtype=bool)
    for window in summary:
        first, last = window['source_frames']
        covered |= (frames >= first) & (frames <= last)
        # registered transition zones (corridor extensions / explicit zones) are
        # not frozen — the corridor's extended span covers exactly the changed
        # rows (extended_frames is the full corridor span incl. outside rows)
        if 'extended_frames' in window:
            ef0, ef1 = window['extended_frames']
            covered |= (frames >= ef0) & (frames <= ef1)
    outside = ~covered
    if args.output.exists() or args.baseline.resolve() in args.output.resolve().parents:
        raise ValueError('Use a fresh output directory outside the template')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        dest = Path(work) / 'pair'
        if args.stage0:
            copytree(args.baseline, dest, ignore=lambda directory, names:
                     {base_path.name} if Path(directory) == args.baseline else set())
        else:
            dest.mkdir()
            for path in args.baseline.iterdir():
                if path.is_file() and path != base_path:
                    copy2(path, dest / path.name)
        output_path = dest / base_path.name
        np.savez_compressed(output_path, **updated)
        # Shared Stage 1 evidence (add-only): per corridor, the grasp-alignment
        # result on the produced pair's confirmed rows.  Uses the same shared
        # screen (lateral |y|<=finger_half+grip/2, vertical |z|<=z_tol, frontal
        # x in [0.02,0.12]) so the tester can confirm the 0-contact root cause
        # (pad-object geometry miss) is resolved in the merged pair without
        # re-running physics.
        ga = _grasp_alignment_summary(updated, frames,
                                      finger_half=0.017, z_tol=0.030,
                                      object_center_offset=center_offsets.get(
                                          str(updated['object_ids'][0])))
        manifest = dict(**provenance, baseline_sha256=digest(base_path), pair_sha256=digest(output_path),
                        window_spec_sha256=digest(args.windows), windows=summary,
                        outside_frames=int(outside.sum()),
                        no_contact_optimization_reason=metadata.get('no_contact_optimization_reason'))
        if ga is not None:
            manifest['grasp_alignment'] = ga
        if args.corridor_policy is not None:
            manifest['corridor_policy_sha256'] = digest(args.corridor_policy)
        if transition_zones:
            (dest / 'corridor_transitions.json').write_text(
                json.dumps(dict(policy=args.corridor_policy.name if args.corridor_policy else None,
                                transitions=transition_zones), indent=2) + '\n')
            manifest['corridor_transitions_file'] = 'corridor_transitions.json'
        with (dest / 'handoff_frames.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['source_frame','outside_window','pad_delta_mm','pad_delta_deg','object_delta_mm','grip_delta_mm','commands_equal'])
            for i, frame in enumerate(frames):
                equal = all(np.array_equal(updated[k][i], baseline[b][i]) for k,b in (
                    ('T_world_pad','T_world_pad_retarget'), ('grip','grip_retarget'), ('T_world_object','T_world_object')))
                if 'T_world_pad_left' in baseline:
                    # left targets are frozen outside their windows too (NaN rows
                    # compared NaN-equal)
                    equal = equal and np.array_equal(np.asarray(updated['T_world_pad_left'][i], float),
                                                     np.asarray(baseline['T_world_pad_left'][i], float),
                                                     equal_nan=True) and \
                        np.array_equal(np.asarray(updated['grip_left'][i], float),
                                       np.asarray(baseline['grip_left'][i], float), equal_nan=True)
                if outside[i] and not equal:
                    raise ValueError(f'Frozen command changed outside contact window at {frame}')
                p, q = baseline['T_world_pad_retarget'][i], updated['T_world_pad'][i]
                angle = Rotation.from_matrix(p[:3,:3].T @ q[:3,:3]).magnitude()
                writer.writerow([frame, int(outside[i]), 1000*np.linalg.norm(p[:3,3]-q[:3,3]), np.degrees(angle),
                                 1000*np.linalg.norm(updated['T_world_object'][i,:3,3]-baseline['T_world_object'][i,:3,3]),
                                 1000*np.max(abs(updated['grip'][i]-baseline['grip_retarget'][i])), int(equal)])
        (dest / 'agile_pair_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if args.execution_events:
            if not args.stage0 or not args.video:
                raise ValueError('Execution events require source video and Stage 0 trace')
            from execution_handoff import build_execution_handoff
            events = json.loads(args.execution_events.read_text())
            manifest['execution_handoff'] = build_execution_handoff(
                dest, Path(work), args.stage0, args.video, manifest, updated, metadata['windows'], events)
            (dest / 'agile_pair_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        dest.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
