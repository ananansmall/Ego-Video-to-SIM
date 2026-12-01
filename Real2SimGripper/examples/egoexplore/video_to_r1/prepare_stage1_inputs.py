"""Generate per-sample Stage 1 inputs for round4 (shared, data-driven only).

For every sample the shared Stage 1 pipeline needs:
  * a windows JSON (agile_windows.json) — either reusing verified native AGILE
    windows (456) or synthesizing a geometric window from the frozen object
    evidence (ep4 and any sample without a native triplet);
  * correction npz files (the files the windows JSON points at);
  * the world_registration evidence (already in the sample's round3 directory,
    referenced by relative path so its hash stays stable).

This generator is the reproducible entry: from the frozen Stage 0, template
package and sample geometry, it writes <round4>/<sample>/agile_windows.json and
the correction files.  It only handles the data; thresholds/policies live in
the shared configs.  Sample blocks below are configuration (data-driven), not
per-sample algorithm edits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

import geometric_grasp as gg


def h256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_456(root, windows_ref):
    """Reuse the verified AGILE windows (round3) verbatim — this is the shared
    "reuse verified AGILE" path; no geometric synthesis needed."""
    dst = windows_ref  # the round3 file is the reference itself
    return dst


def run_ep4(root, out, windows_spec):
    """Synthesize a geometric pick window from the frozen ep4 object evidence."""
    s0 = root / 'examples/r1_multicontact/runs/five-case-review/round3/ep4/source_freeze/stage0/stage0_trace.npz'
    with np.load(s0, allow_pickle=False) as d:
        frames = np.asarray(d['src_frames'], dtype=int)
        pad = d['T_world_pad']
        obj = d['T_world_object']
    rows = {int(fr): i for i, fr in enumerate(frames)}
    ext = trimesh.load(
        root / 'examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent/source_pair/small_flask_support_collider.obj'
    ).extents
    first, last = windows_spec['first_frame'], windows_spec['last_frame']
    anchors = windows_spec['contact_evidence_frames']
    obs_rows = {int(fr): pad[rows[fr]] for fr in range(first, last + 1)}
    obj_rows = {int(fr): obj[rows[fr]] for fr in range(first, last + 1)}
    entry = dict(window_id='grasp_pick', object_id=windows_spec['object_id'],
                 first_frame=first, last_frame=last,
                 contact_evidence_frames=anchors, observed_pad_rows=obs_rows)
    fps = 14.985
    corr = gg.plan_episode(entry, obj_rows, ext, fps=fps,
                           grasp_jaw_m=0.010, open_approach_jaw_m=0.045)
    corr_path = out / 'grasp_pick.npz'
    np.savez_compressed(corr_path, **corr)
    return corr_path


def build_windows_ep4(root, out):
    tpl = root / 'examples/r1_multicontact/runs/wbc-20261117/ep4_pose10_confirm/package/paired_targets.npz'
    s0 = root / 'examples/r1_multicontact/runs/five-case-review/round3/ep4/source_freeze/stage0/stage0_trace.npz'
    wreg = root / 'examples/r1_multicontact/runs/five-case-review/round3/ep4/world_registration.json'
    out.mkdir(parents=True, exist_ok=True)
    corr = run_ep4(root, out, dict(
        first_frame=580, last_frame=640, contact_evidence_frames=[595, 606, 620],
        object_id='ep4_small_source_flask'))
    win = {
        "windows": [{
            "window_id": "grasp_pick",
            "object_id": "ep4_small_source_flask",
            "hand_side": "right",
            "first_frame": 580, "last_frame": 640,
            "contact_evidence_frames": [595, 606, 620],
            "source_evidence": ("ep4 has no native AGILE triplet (REPORT.md:126); unified "
                                "geometric grasp solver geometric_grasp.py on frozen object "
                                "rows 580-640 (min pad-object distance F620=26mm, grip closes "
                                "to 0 at F606, object rises). Approach +x points into object "
                                "side face (cos>0.62 in window)."),
            "correction": "grasp_pick.npz",
            "correction_sha256": h256(corr),
            "native_aligned": "__geometric__",
            "native_sha256": {},
            "generator": "unified_geometric_grasp",
            "generator_version": "stage1_geometric_grasp_v1",
        }],
        "no_contact_optimization_reason": None,
        "source_video_sha256": h256(root / 'examples/file-003.mp4'),
        "stage0_sha256": h256(s0),
        "template_pair_sha256": h256(tpl),
        "world_registration_evidence": "world_registration.json",
        "world_registration_sha256": h256(wreg),
        "stage0_base_yaw_convention": "world",
    }
    # The windows JSON is consumed relative to its own directory
    # (merge_agile_contact_windows.py reads `<windows.parent>/<evidence>`), so the
    # world-registration evidence must ship next to it for a from-scratch run to
    # reproduce (data add-only; identical bytes to the round3 reference).
    shutil.copy2(wreg, out / 'world_registration.json')
    (out / 'agile_windows.json').write_text(json.dumps(win, indent=2) + '\n')
    return out / 'agile_windows.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2].parent)
    parser.add_argument('--out', type=Path, required=True,
                        help='round4 samples directory (e.g. .../round4)')
    args = parser.parse_args()
    root = args.root
    out = args.out
    made = {}
    # 456: reuse the verified AGILE reference
    ref = root / 'examples/r1_multicontact/runs/five-case-review/round3/456/agile_windows.json'
    made['456'] = str(run_456(root, ref))
    # ep4: geometric synthesis
    made['ep4'] = str(build_windows_ep4(root, out / 'ep4'))
    print(json.dumps(made, indent=2))


if __name__ == '__main__':
    main()
