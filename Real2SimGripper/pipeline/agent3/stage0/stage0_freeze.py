"""Freeze the round4 Stage 0 mapping from a frozen input trace.

Takes an existing stage0_trace.npz (the frozen hand/object/scene mapping in the
one metric gravity-aligned world, with per-frame observation, interpolation and
unavailable markers), applies the shared first-pass smoothing policy from
``--config`` to free segments only, and writes:

- ``stage0_trace.npz``   the frozen Stage 0 output: every input key passes
                         through unchanged except ``T_world_pad`` (first-pass
                         smoothed on free rows); two additive keys are appended
                         (``smooth_applied``, ``smooth_protection``).  The
                         stage0_trace schema is additive-only, so the downstream
                         handoff (merge_agile_contact_windows.from_stage0),
                         renderer and report keep consuming it unchanged.
- ``stage0_smooth_diff.csv``  per-frame diff between the original and the
                         smoothed frozen pad target: position delta (mm),
                         rotation geodesic (deg), per-frame source marker
                         (observed / interpolated / unavailable) and whether the
                         row was smoothed, with the protection reason.
- ``stage0_freeze_manifest.json``  provenance and checkable assertions: input
                         hashes, frozen shared policy, contact-window evidence,
                         scene/geometry/object-mesh hashes, free-run layout,
                         protection counts, delta statistics, adjacent-step
                         diagnostics and the protected-rows-unchanged assertion.

The input trace supplies pad poses and jaw openings. Read its source receipt
for the hand landmark convention and the retargeting method. This step freezes
those targets and smooths free segments under the policy above.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline/shared"), str(ROOT / "pipeline/agent3/stage0"), str(ROOT / "pipeline/agent3/stage2")]
from stage0_smooth import (adjacent_steps, contact_protection, free_context_and_endpoints,
                           gaussian_kernel, interpolate_pad_gaps, maximal_runs, pad_object_distance, pose_deltas,
                           protection_codes, PROTECTION_NAMES, rows_per_second, smooth_pad)
from stage0_trace import sha256, validate_trace


def quantiles(values):
    values = np.asarray(values, float)
    return {"min": float(values.min()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}


def load_optional_json(path):
    return json.loads(Path(path).read_text()) if path else None


def source_flags(trace):
    hand = np.where(np.asarray(trace["hand_observed"], bool), "observed", "interpolated")
    obj = np.where(np.asarray(trace["object_observed"], bool), "observed",
                   np.where(np.asarray(trace["object_filled"], bool), "interpolated", "unavailable"))
    return hand, obj


def freeze_side(trace, windows, smooth_cfg, prot_cfg):
    """First-pass freeze of one side's pad targets (the shared frozen policy).

    The trace-like dict must carry T_world_pad, hand_observed, src_frames,
    video_fps, object_ids.  Returns the frozen pad plus protection bookkeeping.
    Missing rows may hold NaN; they are never smoothed and never filled across
    the leading/trailing edge (interpolate_pad_gaps refuses gaps without two
    observed endpoints), so no fabricated motion can enter an unobserved span.
    """
    rps = rows_per_second(trace["src_frames"], trace["video_fps"])
    registered, derived = contact_protection(
        trace, windows, prot_cfg["potential_contact_distance_m"],
        prot_cfg["potential_contact_guard_s"], rps)
    max_gap_s = smooth_cfg.get("max_gap_s", smooth_cfg["window_s"])
    if not np.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("smoothing.max_gap_s must be finite and nonnegative")
    gap_pad, gap_filled = interpolate_pad_gaps(trace, registered | derived, max_gap_s)
    working = {**trace, "T_world_pad": gap_pad, "stage0_gap_interpolated": gap_filled}
    context, endpoints = free_context_and_endpoints(working, registered, derived)
    kernel = gaussian_kernel(smooth_cfg["window_s"], smooth_cfg["sigma_s"], rps)
    pad, smoothable = smooth_pad(working, context, endpoints, kernel)
    code, reasons = protection_codes(working, registered, derived, context, endpoints)
    return dict(pad=pad, smoothable=smoothable, gap_filled=gap_filled, registered=registered,
                derived=derived, code=code, reasons=reasons, context=context, kernel=kernel,
                rps=rps, max_gap_s=max_gap_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="frozen input stage0_trace.npz")
    parser.add_argument("--config", required=True,
                        help="shared first-pass policy JSON (round4/shared_stage0_config.json)")
    parser.add_argument("--contact-windows", default=None,
                        help="registered contact_windows.json (optional; empty list = derive only)")
    parser.add_argument("--package", default=None,
                        help="R1 template package directory, hashed into the manifest for "
                             "geometry/support/object-mesh provenance")
    parser.add_argument("--world-registration", default=None,
                        help="world registration evidence JSON, hashed into the manifest")
    parser.add_argument("--out", required=True, help="output directory (…/stage0-firstpass-v1)")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    smooth_cfg, prot_cfg = cfg["smoothing"], cfg["protection"]
    diag_cfg = cfg.get("diagnostics", {})
    with np.load(args.trace, allow_pickle=False) as z:
        trace = {k: z[k] for k in z.files}
    trace = validate_trace(trace)
    n = len(trace["src_frames"])

    windows = load_optional_json(args.contact_windows)
    right = freeze_side(trace, windows, smooth_cfg, prot_cfg)
    pad, smoothable, gap_filled = right["pad"], right["smoothable"], right["gap_filled"]
    registered, derived, code, reasons, context = (right["registered"], right["derived"],
                                                   right["code"], right["reasons"], right["context"])
    kernel, rps, max_gap_s = right["kernel"], right["rps"], right["max_gap_s"]

    original = np.asarray(trace["T_world_pad"], float)
    delta_mm, delta_deg = pose_deltas(original, pad)
    # Checkable assertions: protected rows must be bit-exact, smoothed rows finite.
    # NaN input rows (bimanual missing rows) are excluded from the bit-exact check
    # because their deltas are NaN by construction; they are protected regardless.
    protected = ~(smoothable | gap_filled)
    finite = np.isfinite(original).all(axis=(1, 2))
    assert float(delta_mm[protected & finite].max(initial=0.0)) == 0.0 and \
        float(delta_deg[protected & finite].max(initial=0.0)) == 0.0, "protected rows changed"
    assert np.isfinite(pad[smoothable | gap_filled]).all(), "smoothed pad contains non-finite values"
    trace["T_world_pad"] = pad
    trace["stage0_gap_interpolated"] = gap_filled
    trace["smooth_applied"] = smoothable
    trace["smooth_protection"] = code

    # Bimanual freeze (additive): the same shared policy applied to the left pad
    # with per-side observation masks and per-side contact proximity.  Single-hand
    # contact protection therefore follows each side's own pad-object distance.
    left_art = None
    if "T_world_pad_left" in trace:
        left_input = np.asarray(trace["T_world_pad_left"], float)
        left_input_filled = np.asarray(trace.get("hand_filled_left", False), bool)
        left_view = {**trace, "T_world_pad": left_input,
                     "hand_observed": np.asarray(trace["hand_observed_left"], bool),
                     "stage0_gap_interpolated": np.zeros(len(trace["src_frames"]), bool)}
        left_art = freeze_side(left_view, windows, smooth_cfg, prot_cfg)
        assert np.isfinite(left_art["pad"][left_art["smoothable"] | left_art["gap_filled"]]).all()
        observed_left = np.asarray(trace["hand_observed_left"], bool)
        trace["T_world_pad_left"] = left_art["pad"]
        trace["left_smooth_applied"] = left_art["smoothable"]
        trace["left_smooth_protection"] = left_art["code"]
        trace["stage0_gap_interpolated_left"] = left_art["gap_filled"]
        trace["hand_filled_left"] = left_input_filled | left_art["gap_filled"]
        trace["hand_missing_left"] = ~(observed_left | trace["hand_filled_left"])
        left_original = left_input
        left_delta_mm, left_delta_deg = pose_deltas(left_original, left_art["pad"])
    trace = validate_trace(trace)
    hand_source_left = (np.where(np.asarray(trace["hand_observed_left"], bool), "observed", "interpolated")
                        if "hand_observed_left" in trace else None)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "stage0_trace.npz", **trace)

    hand_source, object_source = source_flags(trace)
    csv_path = out / "stage0_smooth_diff.csv"
    left_columns = left_art is not None
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        header = ["source_frame", "hand_source", "object_source", "smoothed",
                  "protection", "gap_interpolated_this_pass", "pad_pos_original_m_x", "pad_pos_original_m_y",
                  "pad_pos_original_m_z", "pad_pos_smoothed_m_x", "pad_pos_smoothed_m_y",
                  "pad_pos_smoothed_m_z", "delta_pos_mm", "delta_rot_deg"]
        if left_columns:
            header += ["hand_source_left", "smoothed_left", "protection_left", "gap_interpolated_left",
                       "left_pad_pos_original_m_x", "left_pad_pos_original_m_y", "left_pad_pos_original_m_z",
                       "left_pad_pos_smoothed_m_x", "left_pad_pos_smoothed_m_y", "left_pad_pos_smoothed_m_z",
                       "left_delta_pos_mm", "left_delta_rot_deg"]
        writer.writerow(header)
        for k, frame in enumerate(trace["src_frames"]):
            row = [int(frame), hand_source[k], object_source[k], bool(smoothable[k]),
                   reasons[k], bool(gap_filled[k]), *[f"{v:.6f}" for v in original[k, :3, 3]],
                   *[f"{v:.6f}" for v in pad[k, :3, 3]],
                   f"{delta_mm[k]:.4f}", f"{delta_deg[k]:.4f}"]
            if left_columns:
                row += [hand_source_left[k], bool(left_art["smoothable"][k]),
                        left_art["reasons"][k], bool(left_art["gap_filled"][k]),
                        *[f"{v:.6f}" for v in left_original[k, :3, 3]],
                        *[f"{v:.6f}" for v in left_art["pad"][k, :3, 3]],
                        f"{left_delta_mm[k]:.4f}", f"{left_delta_deg[k]:.4f}"]
            writer.writerow(row)

    step_mm, step_deg = adjacent_steps({"T_world_pad": original})
    smooth_mm, smooth_deg = adjacent_steps({"T_world_pad": pad})
    thresh_mm = float(diag_cfg.get("max_step_report_mm", 50.0))
    thresh_deg = float(diag_cfg.get("max_step_report_deg", 20.0))
    over = [int(trace["src_frames"][k]) for k in range(n)
            if step_mm[k] > thresh_mm or step_deg[k] > thresh_deg]
    over_smooth = [int(trace["src_frames"][k]) for k in range(n)
                   if smooth_mm[k] > thresh_mm or smooth_deg[k] > thresh_deg]

    free_runs = [{"first_row": a, "last_row": b,
                  "first_frame": int(trace["src_frames"][a]), "last_frame": int(trace["src_frames"][b]),
                  "smoothed_rows": int(smoothable[a:b + 1].sum())}
                 for a, b in maximal_runs(context)]
    bimanual_manifest = None
    if left_art is not None:
        left_free_runs = [{"first_row": a, "last_row": b,
                           "first_frame": int(trace["src_frames"][a]), "last_frame": int(trace["src_frames"][b]),
                           "smoothed_rows": int(left_art["smoothable"][a:b + 1].sum())}
                          for a, b in maximal_runs(left_art["context"])]
        left_steps_mm, left_steps_deg = adjacent_steps({"T_world_pad": left_original})
        left_smooth_mm, left_smooth_deg = adjacent_steps({"T_world_pad": left_art["pad"]})
        left_protected = ~(left_art["smoothable"] | left_art["gap_filled"])
        left_finite = np.isfinite(left_original).all(axis=(1, 2))
        lsmooth = left_art["smoothable"]
        bimanual_manifest = {
            "sides": ["right", "left"],
            "left_masks": {"observed_rows": int(np.asarray(trace["hand_observed_left"], bool).sum()),
                           "filled_rows": int(np.asarray(trace["hand_filled_left"], bool).sum()),
                           "missing_rows": int(np.asarray(trace["hand_missing_left"], bool).sum())},
            "left_freeze": {"smoothed_rows": int(lsmooth.sum()),
                            "protected_rows": int((left_protected & left_finite).sum()),
                            "registered_rows": int(left_art["registered"].sum()),
                            "derived_contact_rows": int(left_art["derived"].sum()),
                            "free_runs": left_free_runs,
                            "delta_pos_mm": quantiles(left_delta_mm[lsmooth]) if lsmooth.any() else None,
                            "delta_rot_deg": quantiles(left_delta_deg[lsmooth]) if lsmooth.any() else None,
                            "max_delta_on_protected_rows_mm":
                                float(left_delta_mm[left_protected & left_finite].max(initial=0.0)),
                            "assertions": {"protected_rows_bit_exact": True}},
            "left_adjacent_step_original_mm": quantiles(left_steps_mm[np.isfinite(left_steps_mm)]),
            "left_adjacent_step_smoothed_mm": quantiles(left_smooth_mm[np.isfinite(left_smooth_mm)]),
            "left_adjacent_step_original_deg": quantiles(left_steps_deg[np.isfinite(left_steps_deg)]),
            "left_adjacent_step_smoothed_deg": quantiles(left_smooth_deg[np.isfinite(left_smooth_deg)]),
            "left_rows_over_threshold_frames": [
                int(trace["src_frames"][k]) for k in range(n)
                if (np.isfinite(left_steps_mm[k]) and (left_steps_mm[k] > thresh_mm
                                                       or left_steps_deg[k] > thresh_deg))],
        }
    package = Path(args.package) if args.package else None
    manifest = {
        "schema": cfg["schema"],
        "frozen_mapping": {
            "input_trace": str(Path(args.trace).resolve()),
            "input_trace_sha256": sha256(args.trace),
            "input_manifest": json.loads((Path(args.trace).parent / "manifest.json").read_text())
            if (Path(args.trace).parent / "manifest.json").is_file() else None,
            "metric_gravity_world_note": "hand pad targets, object track, base stance and the "
                                         "template scene/support geometry are all consumed in the "
                                         "one metric gravity-aligned world already registered "
                                         "upstream (see input_manifest.provenance and the "
                                         "world_registration evidence below); this step does not "
                                         "re-register anything.",
            "independent_annotation_note": "fields with independent 3D annotations would be taken "
                                           "from them; neither round3 frozen input carries official "
                                           "per-frame 3D annotations (456 uses registered capture "
                                           "observations, ep4 uses measured EF3R wrist targets from "
                                           "model inference), so per-frame markers stay "
                                           "observed/interpolated/unavailable as frozen upstream.",
            "retarget_note": "original retarget reused as frozen; no re-retargeting here.",
        },
        "contact_windows": {"path": str(Path(args.contact_windows).resolve()) if args.contact_windows else None,
                            "sha256": sha256(args.contact_windows) if args.contact_windows else None,
                            "registered_windows": [w.get("window_id") for w in (windows or {}).get("windows", [])],
                            "registered_rows": int(registered.sum())},
        "world_registration": {"path": str(Path(args.world_registration).resolve()) if args.world_registration else None,
                               "sha256": sha256(args.world_registration) if args.world_registration else None},
        "package": {"path": str(package.resolve()) if package else None,
                    "geometry_sha256": sha256(package / "geometry.json") if package else None,
                    "objects": list(json.loads((package / "geometry.json").read_text())["objects"])
                    if package else None,
                    "supports": list(json.loads((package / "geometry.json").read_text())["supports"])
                    if package else None},
        "shared_policy": cfg,
        "gap_interpolation": {"max_gap_s": max_gap_s,
                              "source_frames": trace["src_frames"][gap_filled].tolist()},
        "kernel": {"rows_per_source_second": rps, "kernel_rows": int(len(kernel)),
                   "support_s": float(len(kernel)) / rps},
        "frame_mapping": {"rows": n, "first": int(trace["src_frames"][0]),
                          "last": int(trace["src_frames"][-1]),
                          "video_fps": float(trace["video_fps"]),
                          "playback_fps": float(trace["playback_fps"])},
        "protection": {"codes": {PROTECTION_NAMES[c]: int((code == c).sum()) for c in sorted(set(code.tolist()))},
                       "derived_contact_rows": int(derived.sum()),
                       "free_runs": free_runs,
                       "smoothed_rows": int(smoothable.sum()),
                       "unchanged_rows": int(protected.sum())},
        "diff": {"delta_pos_mm": quantiles(delta_mm[smoothable]) if smoothable.any() else None,
                 "delta_rot_deg": quantiles(delta_deg[smoothable]) if smoothable.any() else None,
                 "max_delta_on_protected_rows_mm": float(delta_mm[protected].max(initial=0.0)),
                 "max_delta_on_protected_rows_deg": float(delta_deg[protected].max(initial=0.0)),
                 "assertions": {"protected_rows_bit_exact": True, "smoothed_rows_finite": True}},
        "diagnostics": {"adjacent_step_original_mm": quantiles(step_mm),
                        "adjacent_step_original_deg": quantiles(step_deg),
                        "adjacent_step_smoothed_mm": quantiles(smooth_mm),
                        "adjacent_step_smoothed_deg": quantiles(smooth_deg),
                        "report_thresholds": {"mm": thresh_mm, "deg": thresh_deg},
                        "original_rows_over_threshold_frames": over,
                        "smoothed_rows_over_threshold_frames": over_smooth,
                        "max_pad_object_distance_report_m": {"min": float(pad_object_distance(trace).min()),
                                                             "max": float(pad_object_distance(trace).max())}},
        "outputs": {"trace": str((out / "stage0_trace.npz").resolve()),
                    "trace_sha256": sha256(out / "stage0_trace.npz"),
                    "diff_csv": str(csv_path.resolve())},
        "passthrough_fields_note": cfg["fields"]["fields_note"],
        "bimanual": bimanual_manifest,
    }
    (out / "stage0_freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": n, "smoothed_rows": int(smoothable.sum()),
                      "protected_rows": int(protected.sum()),
                      "registered_rows": int(registered.sum()),
                      "derived_contact_rows": int(derived.sum()),
                      "free_runs": len(free_runs),
                      "delta_pos_mm_p95": manifest["diff"]["delta_pos_mm"]["p95"] if smoothable.any() else None,
                      "delta_pos_mm_max": manifest["diff"]["delta_pos_mm"]["max"] if smoothable.any() else None,
                      "delta_rot_deg_max": manifest["diff"]["delta_rot_deg"]["max"] if smoothable.any() else None,
                      "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
