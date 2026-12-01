"""Per-window stance reachability evidence writer (Stage 1, shared).

Reads a produced merged pair and, for every corridor/window in its manifest,
runs the shared whole-body stance search over a bounded base sweep and writes
``stance_evidence.json`` next to the pair:

  {
    "pair_sha256", "base_reference_se2",
    "windows": [
      {"window_id", "first_frame", "last_frame",
       "sweep": [ {"base_se2", "pos_p95_mm", "ori_p95_deg", "reachable_rows"} ...],
       "best": {"base_se2", "pos_p95_mm", "ori_p95_deg", "reachable_rows"}}
    ]
  }

This reuses the production whole-body IK (large_range_track) and R1 scene
(cb_large_range_sim) — it is not a second solver — and saves evidence so Stage 1
testers can confirm a reachable stance per confirmed contact window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import stance_search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair', type=Path, help='merged pair directory (paired_targets.npz + manifest)')
    parser.add_argument('--out', type=Path, help='output JSON path (default <pair>/stance_evidence.json)')
    parser.add_argument('--n-grid', type=int, default=5, help='base sweep per axis (default 5)')
    parser.add_argument('--base-range', type=float, default=0.30, help='base sweep radius (m)')
    parser.add_argument('--yaw-max-deg', type=float, default=25.0)
    parser.add_argument('--max-frames', type=int, default=8,
                        help='frame subsample per window (keeps the search fast)')
    args = parser.parse_args()
    pair = args.pair
    manifest = json.loads((pair / 'agile_pair_manifest.json').read_text())
    with np.load(pair / 'paired_targets.npz', allow_pickle=False) as d:
        frames = np.asarray(d['src_frames'], dtype=int)
        pad = d['T_world_pad']
        base_ref = d['base_reference_se2'] if 'base_reference_se2' in d else None
    windows_out = []
    for w in manifest.get('windows', []):
        wid = w['window_id']
        first, last = w['source_frames']
        lo = int(np.searchsorted(frames, first))
        hi = int(np.searchsorted(frames, last)) + 1
        rows = np.linspace(lo, hi - 1, args.max_frames).astype(int)
        rows = np.unique(rows)
        target_frames = pad[rows]
        base_ref_rows = base_ref[rows] if base_ref is not None else None
        table, best = stance_search.search_window_stance(
            None, package=pair, window=w,
            objects_meta={}, supports_meta={},
            target_frames=target_frames, target_pad=target_frames,
            base_reference_se2=base_ref_rows,
            initial_arm_seed=None, base_range=args.base_range,
            yaw_max_deg=args.yaw_max_deg, n_grid=args.n_grid)
        windows_out.append({
            'window_id': wid, 'first_frame': int(first), 'last_frame': int(last),
            'sweep': table, 'best': best, 'evaluated_rows': rows.tolist(),
        })
    evidence = {
        'pair_sha256': manifest['pair_sha256'],
        'base_reference_se2': None if base_ref is None else base_ref.tolist(),
        'windows': windows_out,
    }
    out = args.out if args.out is not None else pair / 'stance_evidence.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({'windows': [{'id': w['window_id'],
                                   'best': w['best']} for w in windows_out]}, indent=2))


if __name__ == '__main__':
    main()
