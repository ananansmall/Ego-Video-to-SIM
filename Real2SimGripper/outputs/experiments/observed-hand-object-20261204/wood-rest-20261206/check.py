"""Check episode identity and report the independent physical observations."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

for run in map(Path, sys.argv[1:]):
    physics = run / "physics"
    trace = physics / "multicontact_trace.npz"
    verdict = json.loads((physics / "verdict.json").read_text())
    override = verdict.get("effective_support_overrides", {})
    with h5py.File(run / "episode/episode.hdf5") as episode:
        assert episode.attrs["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
        if override:
            effective = episode["events/effective_support_ids"].asstr()
            for row, support in override.items():
                assert effective[int(row)] == support
    readback = json.loads((run / "readback.json").read_text())
    assert readback["checks_failed"] == 0
    audit = json.loads((physics / "contact_replay_audit.json").read_text())
    with np.load(trace) as data:
        def frames(field):
            indices = np.flatnonzero(data[field])
            starts = indices[np.r_[True, np.diff(indices) > 1]] if len(indices) else indices
            return data["source_frames"][starts].tolist()

        suffix = data["terminal_hold_rows"]
        forces = data["held_support_impulse"][suffix] * 250 / data["physics_substeps"][suffix]
        for row, support in override.items():
            assert data["support_ids"][int(row)] != support
        for retry in verdict.get("deferred_regrasp", []):
            assert retry["approach_frame"] >= retry["source_frame"]
            assert retry["rest_seconds"] >= 1
            source_frame = data["source_frames"]
            approach = np.flatnonzero(source_frame == retry["approach_frame"])[0]
            clears = np.flatnonzero(data["withdrawal_clear"][:approach])
            assert len(clears), "No measured clearance before regrasp"
            start = clears[-1]
            stable = slice(start, approach)
            assert data["physics_substeps"][stable].sum() * float(data["physics_timestep_s"]) >= 1
            np.testing.assert_array_equal(data["support_only_substeps"][stable], data["physics_substeps"][stable])
            assert not data["support_collision_substeps"][stable].any()
        summary = dict(
            run=run.name,
            checks=readback["checks_passed"],
            loaded_pair=verdict["loaded_pair_sha256"],
            torso=verdict["hard_gates"]["torso_pitch_actual_max_deg"],
            opening=frames("measured_opening"),
            withdrawal=frames("withdrawal_clear"),
            regrasp=frames("regrasp_contact"),
            deferred=verdict.get("deferred_regrasp", []),
            active_support_overrides=len(override),
            terminal_load_max_n=float(forces.max(initial=0)),
            placements=audit.get("placements", []),
        )
        print(json.dumps(summary, ensure_ascii=False))
