"""Unified Stage 0 / pair / IK / physics trajectory error report.

Writes trajectory_errors.csv (per source frame) and metrics.json (per-stage and
per-segment aggregates with valid-frame counts) for one run.  Errors follow the
project convention: pad translation in mm, orientation as the SO(3) geodesic
angle in degrees.  Same-source errors compare the physics measurement with the
frozen Stage 0 trace (or, when no Stage 0 trace exists, the frozen retarget
pair, which is an annotation and is labelled as such); command-axis errors
compare it with the commands the controller actually issued.

The physics input is read by field from the runner's own trace: the public
multicontact replay writes multicontact_trace.npz while the older runners
write exec_trace.npz.  Only fields physically present in the trace are used;
anything missing (time, coordinates, units, measured channels) is reported in
metrics.json under "missing_fields" and left empty in the CSVs instead of
being substituted by commanded, planned or annotated data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from replay_timing import source_time_map

ORI = Rotation

PHYSICS_TRACE_NAMES = ('multicontact_trace.npz', 'exec_trace.npz')


def load_physics(directory):
    """Read the runner trace from a physics directory, newest layout first."""
    if directory is None:
        return None, None
    for name in PHYSICS_TRACE_NAMES:
        path = directory / name
        if path.is_file():
            # Legacy runner metadata may use pickled Python records. The
            # telemetry report uses numeric rows and the JSON verdict instead.
            metadata = {'released_rest_records', 'interaction_slow_windows', 'interaction_slow_factor_rows'}
            with np.load(path, allow_pickle=False) as data:
                return name, {key: np.asarray(data[key]) for key in data.files if key not in metadata}
    raise FileNotFoundError(f'no {" or ".join(PHYSICS_TRACE_NAMES)} under {directory}')


def pose_column_names(prefix):
    names = [f'{prefix}_R{r}{c}' for r in range(3) for c in range(3)]
    names += [f'{prefix}_t{axis}' for axis in 'xyz']
    return names


def pose_columns(prefix, poses):
    """Flatten (N,4,4) world poses into named CSV columns (row-major 3x4)."""
    poses = np.asarray(poses, float)[:, :3, :]
    return pose_column_names(prefix), poses.reshape(len(poses), -1)


def ori_deg(R_a, R_b):
    rel = np.einsum('nij,nkj->nik', R_a, R_b)
    c = np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def read_pair(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def stats(values, mask=None):
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    if mask is not None:
        finite &= np.asarray(mask, bool)
    if not finite.any():
        return {"valid_frames": 0}
    v = values[finite]
    return {"valid_frames": int(finite.sum()), "median": float(np.median(v)),
            "p95": float(np.quantile(v, .95)), "max": float(v.max())}


def pair_pose_errors(a, b):
    """(position mm, orientation deg) between two (N,4,4) pose arrays."""
    d = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1) * 1000
    o = ori_deg(a[:, :3, :3], b[:, :3, :3])
    return d, o


def block(name, frames, values, extra=None):
    out = {"scope": name, **stats(values), "frames": int(len(frames))}
    if extra:
        out.update(extra)
    return out


def matched_rows(reference, measured, label, allow_fractional=False):
    indices = np.searchsorted(reference, measured - 1e-8)
    in_range = indices < len(reference)
    valid = np.zeros(len(measured), bool)
    valid[in_range] = np.isclose(reference[indices[in_range]], measured[in_range], rtol=0, atol=1e-8)
    if not valid.any() or (not allow_fractional and not valid.all()):
        raise ValueError(f'{label} frames do not map onto the reference timeline')
    return indices[valid], np.flatnonzero(valid)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage0-trace', type=Path, help='stage0_trace.npz; optional when the frozen '
                    'retarget pair itself defines the source timeline')
    ap.add_argument('--stage0-csv', type=Path, help='stage0_frame_errors.csv from the Stage 0 render')
    ap.add_argument('--pair', type=Path, help='optimized paired_targets.npz')
    ap.add_argument('--ik', type=Path, help='ik_plan.npz')
    ap.add_argument('--physics', type=Path, help='directory with multicontact_trace.npz or exec_trace.npz (+ verdict.json)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.stage0_trace is None and args.pair is None:
        ap.error('either --stage0-trace or --pair must define the source timeline')
    missing_fields = {}
    trace = None
    if args.stage0_trace is not None:
        with np.load(args.stage0_trace, allow_pickle=False) as z:
            trace = {k: z[k] for k in z.files}
    trace_name, phys = load_physics(args.physics)
    phys_time_map = source_time_map(phys, phys['source_frames']) if phys is not None else None
    pair = read_pair(args.pair) if args.pair else None

    # Reference timeline: the frozen Stage 0 trace when given, otherwise the
    # frozen retarget pair (an annotation-derived reference, labelled as such).
    if trace is not None:
        timeline_source = str(args.stage0_trace.resolve())
        timeline_label = 'stage0_trace'
        frames = np.asarray(trace['src_frames'])
        video_fps = float(np.asarray(trace['video_fps']).reshape(-1)[0])
        grip_states = np.asarray(trace['grip_states'], int) if 'grip_states' in trace else None
        grip_state_names = trace.get('grip_state_names')
    else:
        timeline_source = str(args.pair.resolve())
        timeline_label = 'pair (no Stage 0 trace given; reference targets are annotation-derived)'
        frames = np.asarray(pair['src_frames'])
        video_fps = float(np.asarray(pair['video_fps']).reshape(-1)[0])
        grip_states = np.asarray(pair['grip_states'], int) if 'grip_states' in pair else None
        grip_state_names = pair.get('grip_state_names')
        missing_fields['stage0_trace'] = ('no frozen Stage 0 trace; the retarget pair defines the '
                                          'reference timeline and the reference pad/object poses')
    n = len(frames)
    metrics = {"scope": "unified trajectory report", "reference_timeline": timeline_source,
               "reference_timeline_label": timeline_label,
               "source_frames": [int(frames[0]), int(frames[-1])], "rows": n,
               "sampled_source_frames": bool(np.any(np.diff(frames) != 1))}
    if trace is not None:
        metrics["stage0_trace"] = str(args.stage0_trace.resolve())
    columns = {'source_frame': frames.astype(int),
               'playback_t_s': frames.astype(float) / video_fps}
    if grip_states is not None:
        names = [str(s) for s in grip_state_names] if grip_state_names is not None else [str(i) for i in range(6)]
        columns['segment'] = [names[int(s)] for s in grip_states]
        segments = grip_states
    else:
        columns['segment'] = ['unsegmented'] * n
        segments = np.zeros(n, int)
        missing_fields['grip_states'] = 'no grip-state segmentation on the reference timeline'
    segment_names = sorted(set(columns['segment']), key=columns['segment'].index)

    validity_keys = ('hand_observed', 'hand_filled', 'object_observed', 'object_filled', 'object_unavailable')
    observed_source = trace if trace is not None else pair
    for key in validity_keys:
        if key in observed_source:
            columns[key] = np.asarray(observed_source[key], bool)
        elif 'source_wrist_observed' in observed_source and key == 'hand_observed':
            columns[key] = np.asarray(observed_source['source_wrist_observed'], bool)
    absent_validity = [key for key in validity_keys if key not in columns]
    if absent_validity:
        missing_fields['validity flags'] = (f'{", ".join(absent_validity)} absent from the '
                                            f'{"stage0 trace" if trace is not None else "pair"}; '
                                            'validity counts and observed-only filtering are unavailable')
    metrics['validity'] = {key: int(np.asarray(columns[key], bool).sum()) for key in validity_keys if key in columns}

    if trace is not None:
        stage0_pad = np.asarray(trace['T_world_pad'], float)
        stage0_obj = np.asarray(trace['T_world_object'], float)
        stage0_base = np.asarray(trace['base_se2'], float) if 'base_se2' in trace else None
        reference_pose_label = 'stage0_trace.T_world_pad'
    else:
        stage0_pad = np.asarray(pair['T_world_pad'], float)
        stage0_obj = np.asarray(pair['T_world_object'], float)
        stage0_base = np.asarray(pair['base_reference_se2'], float) if 'base_reference_se2' in pair else None
        reference_pose_label = ('pair.T_world_pad (frozen retarget reference, annotation-derived, '
                                'not a physical measurement)')
    if stage0_base is None:
        missing_fields['reference base_se2'] = ('no base reference on the timeline; base plan/reference '
                                                'comparison skipped')
    metrics['reference_pose_label'] = reference_pose_label
    plan_grid, plan_time_map = None, None
    if phys_time_map is not None:
        plan_grid, plan_time_map = phys['source_frames'], phys_time_map
        metrics['retiming'] = {'replay_rows': len(phys_time_map),
                               'source_comparison': 'exact original frame matches only'}

    # Stage 0 kinematic FK against the frozen original retarget (from the render).
    if args.stage0_csv and args.stage0_csv.is_file():
        import csv as _csv
        with args.stage0_csv.open() as stream:
            rows = list(_csv.DictReader(stream))
        csv_frames = np.asarray([int(r['source_frame']) for r in rows])
        idx = np.searchsorted(frames, csv_frames)
        if not np.array_equal(frames[idx], csv_frames):
            raise ValueError('stage0 CSV frames do not map onto the trace timeline')
        for col, out_col in (('pad_position_error_mm', 'stage0_fk_pos_mm'),
                             ('pad_orientation_error_deg', 'stage0_fk_ori_deg')):
            columns[out_col] = np.full(n, np.nan)
            columns[out_col][idx] = [float(r[col]) for r in rows]
        seg_labels = np.asarray(columns['segment'])
        metrics['stage0_fk_vs_retarget'] = {}
        for seg in segment_names:
            mask = seg_labels == seg
            metrics['stage0_fk_vs_retarget'][seg] = block(
                f'stage0_fk/{seg}', frames[mask], columns['stage0_fk_pos_mm'][mask],
                {'orientation': stats(columns['stage0_fk_ori_deg'], mask)})
        metrics['stage0_fk_vs_retarget']['all'] = block('stage0_fk/all', frames, columns['stage0_fk_pos_mm'],
                                                       {'orientation': stats(columns['stage0_fk_ori_deg'])})

    pair_rows = slice(None)
    if pair is not None:
        pair_frames = np.asarray(pair['src_frames'])
        pair_time_map = source_time_map(pair, pair_frames)
        if pair_time_map is not None:
            if phys_time_map is not None and (not np.array_equal(pair_frames, plan_grid)
                                               or not np.array_equal(pair_time_map, phys_time_map)):
                raise ValueError('pair and physics do not share the same replay clock')
            plan_grid, plan_time_map = pair_frames, pair_time_map
            source_idx, pair_rows = matched_rows(frames, pair_time_map, 'pair', allow_fractional=True)
            if not np.array_equal(source_idx, np.arange(n)):
                raise ValueError('retimed pair must cover all exact Stage 0 source frames')
        else:
            if not np.array_equal(pair_frames, frames):
                raise ValueError('pair source frames differ from the reference timeline')
            pair_rows = slice(None)
        pair_pad = np.asarray(pair['T_world_pad'], float)[pair_rows]
        if trace is not None:
            d, o = pair_pose_errors(pair_pad, stage0_pad)
            columns['pair_vs_stage0_pos_mm'], columns['pair_vs_stage0_ori_deg'] = d, o
            metrics['optimized_pair_vs_stage0'] = block('pair_vs_stage0/all', frames, d,
                                                        {'orientation': stats(o)})
            if 'T_world_pad_retarget' in pair:
                d, o = pair_pose_errors(pair_pad, np.asarray(pair['T_world_pad_retarget'], float)[pair_rows])
                columns['pair_vs_retarget_pos_mm'], columns['pair_vs_retarget_ori_deg'] = d, o
                metrics['optimized_pair_vs_original_retarget'] = block('pair_vs_retarget/all', frames, d,
                                                                       {'orientation': stats(o)})
        else:
            # The pair is the reference timeline itself, so a pair-vs-reference
            # error would be identically zero; do not present it as a check.
            metrics['optimized_pair_vs_stage0'] = {'scope': 'pair_vs_stage0/all', 'valid_frames': 0,
                                                   'not_applicable': 'the pair defines the reference timeline'}
            if 'T_world_pad_retarget' in pair:
                d, o = pair_pose_errors(pair_pad, np.asarray(pair['T_world_pad_retarget'], float)[pair_rows])
                columns['pair_vs_retarget_pos_mm'], columns['pair_vs_retarget_ori_deg'] = d, o
                metrics['optimized_pair_vs_original_retarget'] = block('pair_vs_retarget/all', frames, d,
                                                                       {'orientation': stats(o)})

    if args.ik and args.ik.is_file():
        ik = read_pair(args.ik)
        ik_frames = np.asarray(ik['source_frames'])
        if plan_time_map is not None:
            grid_idx, _ = matched_rows(plan_grid, ik_frames, 'IK replay')
            ik_source_frames = plan_time_map[grid_idx]
        else:
            ik_source_frames = ik_frames
        idx, ik_rows = matched_rows(frames, ik_source_frames, 'IK', plan_time_map is not None)
        for col, out_col in (('position_error_mm', 'ik_pos_mm'), ('orientation_error_deg', 'ik_ori_deg')):
            columns[out_col] = np.full(n, np.nan)
            columns[out_col][idx] = np.asarray(ik[col], float)[ik_rows]
        metrics['ik_fk_vs_optimized_pair'] = block('ik/all', frames, columns['ik_pos_mm'],
                                                   {'orientation': stats(columns['ik_ori_deg'])})
        ik_fk_label = str(args.ik.resolve())
        if 'base_se2' in ik and stage0_base is not None:
            ik_base = np.asarray(ik['base_se2'], float)[ik_rows]
            if len(ik_base) == n:
                dxy = np.linalg.norm(ik_base[:, :2] - stage0_base[:, :2], axis=1)
                dyaw = np.abs((ik_base[:, 2] - stage0_base[:, 2] + np.pi) % (2 * np.pi) - np.pi)
                columns['base_plan_vs_stage0_xy_m'], columns['base_plan_vs_stage0_yaw_deg'] = dxy, dyaw
                metrics['base_plan_vs_stage0_reference'] = block('base_plan_vs_stage0/all', frames, dxy,
                                                                 {'yaw': stats(dyaw)})
    elif phys is not None and 'plan_position_error_mm' in phys:
        # The multicontact runner records the IK-plan FK error against the pair
        # targets inside its own trace; this is a kinematic FK comparison, not a
        # physical measurement, and is labelled as such.
        idx, phys_rows = matched_rows(frames, phys_time_map if phys_time_map is not None
                                      else np.asarray(phys['source_frames']),
                                      'IK plan FK', phys_time_map is not None)
        columns['ik_pos_mm'] = np.full(n, np.nan)
        columns['ik_ori_deg'] = np.full(n, np.nan)
        columns['ik_pos_mm'][idx] = np.asarray(phys['plan_position_error_mm'], float)[phys_rows]
        columns['ik_ori_deg'][idx] = np.asarray(phys['plan_orientation_error_deg'], float)[phys_rows]
        metrics['ik_fk_vs_optimized_pair'] = block('ik/all', frames, columns['ik_pos_mm'],
                                                   {'orientation': stats(columns['ik_ori_deg']),
                                                    'source': f'{trace_name}: plan FK vs contact-policy pad targets'})
        ik_fk_label = f'{trace_name}: plan_position_error_mm/plan_orientation_error_deg'
    else:
        ik_fk_label = None
        missing_fields['ik FK'] = ('no ik_plan.npz and no plan FK error in the physics trace; '
                                   'ik_fk_vs_optimized_pair unavailable')
    if ik_fk_label is not None:
        metrics['ik_fk_source'] = ik_fk_label + ' (kinematic FK, not a physical measurement)'

    if phys is not None:
        phys_frames = np.asarray(phys['source_frames'])
        phys_source_frames = phys_frames if phys_time_map is None else phys_time_map
        idx, phys_rows = matched_rows(frames, phys_source_frames, 'physics', phys_time_map is not None)
        if phys_time_map is not None:
            columns['replay_frame'] = np.full(n, None, dtype=object)
            columns['replay_frame'][idx] = phys_frames[phys_rows]
        if 'command_frames' in phys:
            command_indices = np.asarray(phys['command_frames'])
            command_label = f'{trace_name}.command_frames'
            if (command_indices.shape != phys_frames.shape or command_indices.dtype.kind not in 'iu'
                    or np.any(command_indices < 0) or np.any(command_indices >= len(phys_frames))):
                raise ValueError('physics command frames must index the source frames in the same trace')
        else:
            # The multicontact runner issues exactly one command per replay row;
            # command_frames is derived, not stored in the trace.
            command_indices = np.arange(len(phys_frames))
            command_label = f'{trace_name}: derived, one issued command per replay row'
        metrics['command_axis_source'] = command_label
        columns['command_source_frame'] = np.full(n, None, dtype=object)
        columns['command_source_frame'][idx] = phys_source_frames[command_indices[phys_rows]]
        if 'sim_time_s' in phys:
            world_times = np.asarray(phys['sim_time_s'], float)
            clock_label = f'{trace_name}.sim_time_s (physical 250 Hz substep clock)'
        elif 'physics_substeps' in phys and 'dt' in phys:
            world_times = np.cumsum(phys['physics_substeps']) * float(phys['dt'])
            clock_label = f'{trace_name}.physics_substeps*dt (physical clock)'
        else:
            world_times, clock_label = None, None
            missing_fields['physical clock'] = ('no sim_time_s and no physics_substeps+dt in the trace; '
                                                'the sim_time_s column stays empty')
        metrics['physical_clock_source'] = clock_label
        columns['sim_time_s'] = np.full(n, np.nan)
        if world_times is not None:
            columns['sim_time_s'][idx] = world_times[phys_rows]
        if 'target_pad' in phys:
            command_pad_key, command_pad_label = 'target_pad', f'{trace_name}.target_pad'
        elif 'commanded_pad' in phys:
            command_pad_key = 'commanded_pad'
            command_pad_label = (f'{trace_name}.commanded_pad (pad command actually issued by the '
                                 'controller; a command, not a physical measurement)')
        else:
            command_pad_key, command_pad_label = None, None
            missing_fields['pad command axis'] = ('no target_pad and no commanded_pad in the trace; '
                                                  'physics_vs_command_axis unavailable')
        actual_pad = np.asarray(phys['actual_pad'], float)[phys_rows] if 'actual_pad' in phys else None
        if actual_pad is None:
            missing_fields['actual_pad'] = 'no measured pad poses in the trace; all physics comparisons unavailable'
        if command_pad_key is not None and actual_pad is not None:
            target_pad = np.asarray(phys[command_pad_key], float)[phys_rows]
            d, o = pair_pose_errors(actual_pad, target_pad)
            columns['phys_cmd_pos_mm'], columns['phys_cmd_ori_deg'] = np.full(n, np.nan), np.full(n, np.nan)
            columns['phys_cmd_pos_mm'][idx], columns['phys_cmd_ori_deg'][idx] = d, o
            metrics['physics_vs_command_axis'] = block('phys_cmd/all', frames, columns['phys_cmd_pos_mm'],
                                                       {'orientation': stats(columns['phys_cmd_ori_deg']),
                                                        'command_source': command_pad_label})
        if actual_pad is not None:
            d, o = pair_pose_errors(actual_pad, stage0_pad[idx])
            columns['phys_vs_stage0_pos_mm'], columns['phys_vs_stage0_ori_deg'] = np.full(n, np.nan), np.full(n, np.nan)
            columns['phys_vs_stage0_pos_mm'][idx], columns['phys_vs_stage0_ori_deg'][idx] = d, o
            metrics['physics_vs_stage0_same_source'] = block('phys_vs_stage0/all', frames,
                                                             columns['phys_vs_stage0_pos_mm'],
                                                             {'orientation': stats(columns['phys_vs_stage0_ori_deg']),
                                                              'reference': reference_pose_label})
        if args.pair and 'T_world_pad' in pair and trace is not None:
            d, o = pair_pose_errors(actual_pad, pair_pad[idx])
            columns['phys_vs_pair_pos_mm'], columns['phys_vs_pair_ori_deg'] = np.full(n, np.nan), np.full(n, np.nan)
            columns['phys_vs_pair_pos_mm'][idx], columns['phys_vs_pair_ori_deg'][idx] = d, o
            metrics['physics_vs_optimized_pair'] = block('phys_vs_pair/all', frames,
                                                         columns['phys_vs_pair_pos_mm'],
                                                         {'orientation': stats(columns['phys_vs_pair_ori_deg']),
                                                          'reference': f'{args.pair}: T_world_pad'})
        obj_t = np.asarray(phys['target_object'], float)[phys_rows] if 'target_object' in phys else None
        obj_a = np.asarray(phys['actual_object'], float)[phys_rows] if 'actual_object' in phys else None
        if obj_a is None:
            missing_fields['actual_object'] = 'no measured object poses in the trace; object physics rows unavailable'
        if obj_t is not None and obj_a is not None:
            d, o = pair_pose_errors(obj_a, obj_t)
            columns['obj_phys_cmd_pos_mm'], columns['obj_phys_cmd_ori_deg'] = np.full(n, np.nan), np.full(n, np.nan)
            columns['obj_phys_cmd_pos_mm'][idx], columns['obj_phys_cmd_ori_deg'][idx] = d, o
            metrics['object_physics_vs_command'] = block('obj_cmd/all', frames, columns['obj_phys_cmd_pos_mm'],
                                                         {'orientation': stats(columns['obj_phys_cmd_ori_deg']),
                                                          'command_source': f'{trace_name}.target_object'})
        elif obj_a is not None:
            missing_fields['object command axis'] = ('no target_object in the trace; the annotated pair '
                                                     'object pose is not a command, so no object command '
                                                     'comparison is reported')
        if obj_a is not None:
            unavailable = np.asarray(observed_source.get('object_unavailable', np.zeros(n, bool)), bool)
            visible_rows = np.asarray(observed_source.get('object_visible', ~unavailable), bool)[idx]
            d, o = pair_pose_errors(obj_a[visible_rows], stage0_obj[idx[visible_rows]])
            columns['obj_phys_vs_stage0_pos_mm'] = np.full(n, np.nan)
            columns['obj_phys_vs_stage0_ori_deg'] = np.full(n, np.nan)
            columns['obj_phys_vs_stage0_pos_mm'][idx[visible_rows]] = d
            columns['obj_phys_vs_stage0_ori_deg'][idx[visible_rows]] = o
            observed = np.asarray(observed_source.get('object_observed', np.zeros(n, bool)), bool)
            metrics['object_physics_vs_stage0'] = block(
                'obj_stage0/all', frames, columns['obj_phys_vs_stage0_pos_mm'],
                {'orientation': stats(columns['obj_phys_vs_stage0_ori_deg']),
                 'reference': 'annotation-derived object pose on the reference timeline '
                              '(stage0_trace.T_world_object or pair.T_world_object), not a physical measurement',
                 'observed_only': {'position': stats(columns['obj_phys_vs_stage0_pos_mm'], observed),
                                   'orientation': stats(columns['obj_phys_vs_stage0_ori_deg'], observed)}})
        base_act = np.asarray(phys['base_se2'], float)[phys_rows] if 'base_se2' in phys else None
        base_tgt = np.asarray(phys['base_se2_target'], float)[phys_rows] if 'base_se2_target' in phys else None
        if base_act is not None and base_tgt is not None and len(base_act) == n:
            dxy = np.linalg.norm(base_act[:, :2] - base_tgt[:, :2], axis=1)
            dyaw = np.abs((base_act[:, 2] - base_tgt[:, 2] + np.pi) % (2 * np.pi) - np.pi)
            columns['base_phys_vs_plan_xy_m'], columns['base_phys_vs_plan_yaw_deg'] = dxy, dyaw
            metrics['base_physics_vs_plan'] = block('base_phys_vs_plan/all', frames, dxy,
                                                    {'yaw': stats(dyaw)})
    elif args.physics is not None:
        raise FileNotFoundError(f'no {" or ".join(PHYSICS_TRACE_NAMES)} under {args.physics}')

    # Per-segment physics aggregates (approach / pick / lift / hold / place / released).
    if 'phys_vs_stage0_pos_mm' in columns:
        metrics['physics_vs_stage0_by_segment'] = {}
        for seg in segment_names:
            mask = np.asarray(columns['segment']) == seg
            metrics['physics_vs_stage0_by_segment'][seg] = {
                'position': stats(columns['phys_vs_stage0_pos_mm'], mask),
                'orientation': stats(columns['phys_vs_stage0_ori_deg'], mask)}
    if 'phys_cmd_pos_mm' in columns:
        metrics['physics_vs_command_by_segment'] = {}
        for seg in segment_names:
            mask = np.asarray(columns['segment']) == seg
            metrics['physics_vs_command_by_segment'][seg] = {
                'position': stats(columns['phys_cmd_pos_mm'], mask),
                'orientation': stats(columns['phys_cmd_ori_deg'], mask)}

    # Deviation attribution summary (which module the large deviations start at).
    chain = ['stage0_fk_vs_retarget', 'optimized_pair_vs_stage0', 'ik_fk_vs_optimized_pair',
             'physics_vs_command_axis']
    metrics['deviation_chain'] = {
        name: (metrics[name]['all'].get('p95') if 'all' in metrics[name] else metrics[name].get('p95'))
        for name in chain if name in metrics}
    if 'stage0_fk_vs_retarget' not in metrics and args.stage0_csv is None:
        missing_fields['stage0_fk_vs_retarget'] = ('no --stage0-csv given; the kinematic-vs-frozen-retarget '
                                                   'link of the deviation chain is unavailable')

    args.out.mkdir(parents=True, exist_ok=True)
    import csv as _csv

    def write_csv(path, header, cols):
        """cols: length-n columns; a (n,k) column consumes k names from header."""
        flat_header, flat_cols = [], []
        names = iter(header)
        for col in cols:
            arr = np.asarray(col)
            if arr.ndim == 2:
                for j in range(arr.shape[1]):
                    flat_header.append(next(names))
                    flat_cols.append(arr[:, j])
            else:
                flat_header.append(next(names))
                flat_cols.append(col)
        with path.open('w', newline='') as stream:
            writer = _csv.writer(stream)
            writer.writerow(flat_header)
            for i in range(n):
                row = []
                for col in flat_cols:
                    v = col[i]
                    if isinstance(v, (bool, np.bool_)):
                        v = int(v)
                    elif v is None:
                        v = ''
                    elif isinstance(v, float) and not np.isfinite(v):
                        v = ''
                    row.append(v)
                writer.writerow(row)

    with (args.out / 'trajectory_errors.csv').open('w', newline='') as stream:
        writer = _csv.writer(stream)
        writer.writerow(list(columns))
        for i in range(n):
            row = []
            for key in columns:
                v = columns[key][i]
                if isinstance(v, (bool, np.bool_)):
                    v = int(v)
                row.append(v)
            writer.writerow(row)

    # Per-frame, source-frame aligned CSVs for the pair targets, the issued
    # commands and the IK FK, so report and video read the same rows.
    per_frame = {}
    if pair is not None or trace is not None:
        src = pair if pair is not None else trace
        pair_hdr = ['source_frame', 'segment']
        pair_cols = [columns['source_frame'], columns['segment']]
        pad_names, pad_vals = pose_columns('pad_target', np.asarray(src['T_world_pad'], float)[pair_rows])
        obj_names, obj_vals = pose_columns('object_target', np.asarray(src['T_world_object'], float)[pair_rows])
        pair_hdr += pad_names + obj_names
        pair_cols += [pad_vals, obj_vals]
        for key, label in (('grip', 'grip'), ('object_ids', 'object_id'), ('support_ids', 'support_id')):
            if key in src:
                values = np.asarray(src[key])
                if values.ndim == 2:
                    for j in range(values.shape[1]):
                        pair_hdr.append(f'{label}_{j}')
                        pair_cols.append(values[:, j])
                else:
                    pair_hdr.append(label)
                    pair_cols.append(values.astype(str))
        write_csv(args.out / 'pair_targets_per_frame.csv', pair_hdr, pair_cols)
        per_frame['pair_targets'] = {'path': 'pair_targets_per_frame.csv',
                                     'source': timeline_label if trace is not None else str(args.pair.resolve()),
                                     'pose_note': 'frozen retarget targets (annotation-derived), not measurements'}
    if phys is not None:
        def scatter(values, out_col):
            out_col[idx] = np.asarray(values, float)[phys_rows]
            return out_col

        cmd_hdr = ['source_frame', 'command_source_frame', 'sim_time_s']
        cmd_cols = [columns['source_frame'],
                    [None if v is None else int(v) for v in columns['command_source_frame']],
                    columns['sim_time_s']]
        if command_pad_key is not None:
            cnames = [f'commanded_pad_m{r}{c}' for r in range(4) for c in range(4)]
            cmd_hdr += cnames
            cmd_cols.append(scatter(phys[command_pad_key].reshape(len(phys_frames), -1),
                                    np.full((n, 16), np.nan)))
        if 'arm_joint_targets' in phys:
            arms = np.asarray(phys['arm_joint_targets'], float)
            for j in range(arms.shape[1]):
                cmd_hdr.append(f'arm_joint_target_{j:02d}')
                cmd_cols.append(scatter(arms[:, j], np.full(n, np.nan)))
        fingers = np.asarray(phys['finger_joint_targets'], float) if 'finger_joint_targets' in phys else \
            (np.asarray(phys['executed_grip'], float) if 'executed_grip' in phys else None)
        if fingers is not None:
            for j in range(fingers.shape[1]):
                cmd_hdr.append(f'finger_joint_target_{j:02d}')
                cmd_cols.append(scatter(fingers[:, j], np.full(n, np.nan)))
        if 'base_se2_target' in phys:
            cmd_hdr += ['base_target_x_m', 'base_target_y_m', 'base_target_yaw_rad']
            cmd_cols.append(scatter(np.asarray(phys['base_se2_target'], float), np.full((n, 3), np.nan)))
        write_csv(args.out / 'issued_commands_per_frame.csv', cmd_hdr, cmd_cols)
        per_frame['issued_commands'] = {'path': 'issued_commands_per_frame.csv',
                                        'source': command_label,
                                        'pad_note': command_pad_label or 'unavailable'}
    if ik_fk_label is not None:
        fk_hdr = ['source_frame', 'sim_time_s', 'ik_fk_pos_err_mm', 'ik_fk_ori_deg']
        fk_cols = [columns['source_frame'], columns['sim_time_s'],
                   columns.get('ik_pos_mm', np.full(n, np.nan)),
                   columns.get('ik_ori_deg', np.full(n, np.nan))]
        write_csv(args.out / 'ik_fk_per_frame.csv', fk_hdr, fk_cols)
        per_frame['ik_fk'] = {'path': 'ik_fk_per_frame.csv', 'source': ik_fk_label,
                              'pose_note': 'kinematic FK of the IK solution vs its targets, not a physical measurement'}
    metrics['per_frame_csv'] = per_frame
    metrics['missing_fields'] = missing_fields
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps({k: metrics[k] for k in ('deviation_chain', 'validity') if k in metrics}, indent=2))
    if missing_fields:
        print(json.dumps({'missing_fields': missing_fields}, indent=2))


if __name__ == '__main__':
    main()
