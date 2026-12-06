#!/usr/bin/env python3
"""Audit an HDF5 head-camera projection against a same-render visibility CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PIXEL_TOLERANCE_PX = 1.0
FORWARD_TOLERANCE_M = 0.005


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def project_centers(camera_poses, object_poses, intrinsic):
    delta = object_poses[:, :3, 3] - camera_poses[:, :3, 3]
    xyz = np.einsum("nji,nj->ni", camera_poses[:, :3, :3], delta)
    forward, left, up = xyz.T
    homogeneous = np.einsum(
        "ij,nj->ni", intrinsic, np.column_stack((-left, -up, forward))
    )
    uv = np.full((len(xyz), 2), np.nan)
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-12)
    uv[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return uv, forward


def centers_in_view(uv, forward, width, height):
    return (
        (forward > 0) & np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0) & (uv[:, 0] < width)
        & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )


def read_episode(path):
    with h5py.File(path, "r") as h:
        paths = (
            "timeline/replay_row",
            "timeline/execution_frame",
            "timeline/terminal_hold",
            "object/T_world_object",
            "vision/K_head",
            "vision/head_size_wh",
            "vision/T_world_head_sapien",
        )
        missing = [name for name in paths if name not in h]
        if missing:
            raise ValueError("HDF5 is missing required datasets: " + ", ".join(missing))

        rows = h["timeline/replay_row"][:].astype(int)
        frames = h["timeline/execution_frame"][:].astype(int)
        camera = h["vision/T_world_head_sapien"][:]
        objects = h["object/T_world_object"][:]
        intrinsic = h["vision/K_head"][:].astype(float)
        width, height = h["vision/head_size_wh"][:].astype(int)
        n = len(rows)
        if (rows.shape != (n,) or frames.shape != (n,) or len(np.unique(rows)) != n
                or len(np.unique(frames)) != n or camera.shape != (n, 4, 4)
                or objects.shape != (n, 4, 4) or intrinsic.shape != (3, 3)
                or min(width, height) <= 0 or h["timeline/terminal_hold"].shape != (n,)):
            raise ValueError("HDF5 row, pose, camera, or image-size shapes are inconsistent")
        uv, forward = project_centers(camera, objects, intrinsic)
        center_in_view = centers_in_view(uv, forward, width, height)
        event_data = {}
        for name in ("authorized_release", "bilateral_substeps", "regrasp_contact",
                     "transport_confirmed_rows"):
            key = "events/" + name
            if key in h and h[key].shape == (n,):
                event_data[name] = h[key][:]
        terminal = h["timeline/terminal_hold"][:]
        return {
            "rows": rows,
            "frames": frames,
            "uv": uv,
            "forward": forward,
            "center_in_view": center_in_view,
            "width": int(width),
            "height": int(height),
            "terminal": terminal.astype(bool),
            "events": event_data,
            "episode_id": text(h.attrs.get("episode_id", "")),
            "trace_sha256": text(h.attrs.get("trace_sha256", "")),
            "pair_sha256": text(h.attrs.get("pair_sha256", "")),
            "object_id": text(h.attrs.get("object_id", "")),
        }


def parse_bool(value):
    value = str(value).strip().lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    raise ValueError("expected a boolean value")


def validate_visibility(csv_rows, episode):
    n = len(episode["rows"])
    result = {
        "status": "rejected",
        "reason": "",
        "row_count": len(csv_rows),
        "row_binding": "row and execution_frame",
        "convention_values": [],
        "convention_status": "missing",
        "projection_tolerance_px": PIXEL_TOLERANCE_PX,
        "forward_tolerance_m": FORWARD_TOLERANCE_M,
        "matched_rows": 0,
        "max_center_error_px": None,
        "max_forward_error_m": None,
        "first_mismatch": None,
        "visible_pixels_available": False,
        "trace_identity": "CSV has no trace_sha256 column; geometric projection is the association evidence",
        "object_identity": "CSV has no object_id column; HDF5 object pose is projected directly",
        "pixels_by_row": None,
    }
    if len(csv_rows) != n:
        result["reason"] = f"CSV has {len(csv_rows)} rows; HDF5 has {n}"
        return result

    fields = set(csv_rows[0]) if csv_rows else set()
    needed = {"row", "execution_frame", "center_u", "center_v"}
    if not needed.issubset(fields):
        result["reason"] = "CSV is missing required columns: " + ", ".join(sorted(needed - fields))
        return result
    row_index = {int(value): i for i, value in enumerate(episode["rows"])}
    frame_for_row = {int(episode["rows"][i]): int(episode["frames"][i]) for i in range(n)}
    ordered = [None] * n
    errors_px = []
    errors_forward = []
    first_mismatch = None

    def mismatch(row, message):
        nonlocal first_mismatch
        if first_mismatch is None:
            first_mismatch = {"row": row, "reason": message}

    for record in csv_rows:
        try:
            row = int(record["row"])
            frame = int(record["execution_frame"])
        except (TypeError, ValueError):
            result["reason"] = "CSV contains a non-integer row or execution_frame"
            return result
        if row not in row_index:
            result["reason"] = f"CSV row {row} is absent from HDF5 replay_row"
            return result
        i = row_index[row]
        if ordered[i] is not None:
            result["reason"] = f"duplicate CSV row {row}"
            return result
        if frame != frame_for_row[row]:
            mismatch(row, f"execution_frame {frame} != HDF5 {frame_for_row[row]}")
        ordered[i] = record

    if any(record is None for record in ordered):
        result["reason"] = "CSV row ids do not cover every HDF5 replay_row"
        return result

    convention_values = sorted({
        record.get("saved_pose_convention", "").strip() for record in ordered
        if record.get("saved_pose_convention", "").strip()
    })
    result["convention_values"] = convention_values
    if not convention_values:
        result["convention_status"] = "missing; no legacy transform inferred"
    elif any(not record.get("saved_pose_convention", "").strip() for record in ordered):
        result["convention_status"] = "incomplete; no legacy transform inferred"
    elif set(convention_values) == {"optical_mount"}:
        result["convention_status"] = "optical_mount label recorded; coordinates checked directly"
    else:
        result["convention_status"] = "legacy or nonstandard label recorded; no transform inferred"

    csv_trace = {r.get("trace_sha256", "").strip() for r in ordered if r.get("trace_sha256", "").strip()}
    if "trace_sha256" in fields:
        if csv_trace == {episode["trace_sha256"]} and episode["trace_sha256"]:
            result["trace_identity"] = "CSV trace_sha256 matched HDF5"
        elif csv_trace:
            result["trace_identity"] = "CSV trace_sha256 mismatched HDF5"
            mismatch("", "CSV trace_sha256 does not match HDF5")
        else:
            result["trace_identity"] = "CSV trace_sha256 column is empty; geometric projection is the association evidence"
    csv_objects = {r.get("object_id", "").strip() for r in ordered if r.get("object_id", "").strip()}
    if "object_id" in fields:
        if csv_objects == {episode["object_id"]} and episode["object_id"]:
            result["object_identity"] = "CSV object_id matched HDF5"
        elif csv_objects:
            result["object_identity"] = "CSV object_id mismatched HDF5"
            mismatch("", "CSV object_id does not match HDF5")
        else:
            result["object_identity"] = "CSV object_id column is empty; HDF5 object pose is projected directly"

    pixel_values = []
    pixel_measurement_valid = "visible_object_pixels" in fields
    for i, record in enumerate(ordered):
        row = int(record["row"])
        try:
            observed = np.array([float(record["center_u"]), float(record["center_v"])])
        except (TypeError, ValueError):
            mismatch(row, "CSV center_u/center_v is not numeric")
            continue
        expected = episode["uv"][i]
        if np.isfinite(observed).all() != np.isfinite(expected).all():
            mismatch(row, "CSV and HDF5 projection disagree on finite center coordinates")
        elif np.isfinite(expected).all():
            error = np.abs(observed - expected)
            errors_px.extend(error.tolist())
            if float(error.max()) > PIXEL_TOLERANCE_PX:
                mismatch(row, f"projected center differs by {float(error.max()):.3f}px")
        if "center_forward_m" in fields and record.get("center_forward_m", "").strip():
            try:
                error_forward = abs(float(record["center_forward_m"]) - episode["forward"][i])
                errors_forward.append(error_forward)
                if error_forward > FORWARD_TOLERANCE_M:
                    mismatch(row, f"forward depth differs by {error_forward:.4f}m")
            except (TypeError, ValueError):
                mismatch(row, "CSV center_forward_m is not numeric")
        if "center_in_view" in fields and record.get("center_in_view", "").strip():
            try:
                if parse_bool(record["center_in_view"]) != bool(episode["center_in_view"][i]):
                    mismatch(row, "center_in_view disagrees with HDF5 projection")
            except ValueError:
                mismatch(row, "CSV center_in_view is not boolean")
        if pixel_measurement_valid:
            try:
                pixels = int(record["visible_object_pixels"])
                if pixels < 0:
                    raise ValueError
                pixel_values.append(pixels)
            except (TypeError, ValueError):
                pixel_measurement_valid = False
                pixel_values = []

    result["matched_rows"] = sum(record is not None for record in ordered)
    result["max_center_error_px"] = max(errors_px) if errors_px else None
    result["max_forward_error_m"] = max(errors_forward) if errors_forward else None
    result["first_mismatch"] = first_mismatch
    if first_mismatch:
        result["reason"] = first_mismatch["reason"]
        return result
    result["status"] = "matched"
    result["reason"] = "row/frame mapping and HDF5 camera/object projection matched"
    if pixel_measurement_valid and len(pixel_values) == n:
        result["visible_pixels_available"] = True
        result["pixels_by_row"] = pixel_values
    return result


def mask_from_event(events, name, n, positive=False):
    if name not in events:
        return None
    values = np.asarray(events[name])
    if values.shape != (n,):
        return None
    return values > 0 if positive else values.astype(bool)


def phase_masks(episode):
    n = len(episode["rows"])
    events = episode["events"]
    release = mask_from_event(events, "authorized_release", n)
    bilateral = mask_from_event(events, "bilateral_substeps", n, positive=True)
    regrasp = mask_from_event(events, "regrasp_contact", n)
    transport = mask_from_event(events, "transport_confirmed_rows", n)
    contact_parts = [mask for mask in (bilateral, regrasp) if mask is not None]
    return {
        "release": (release, ["events/authorized_release"] if release is not None else []),
        "contact": (
            np.logical_or.reduce(contact_parts) if contact_parts else None,
            [name for name, mask in (
                ("events/bilateral_substeps > 0", bilateral),
                ("events/regrasp_contact", regrasp),
            ) if mask is not None],
        ),
        "transport": (
            transport, ["events/transport_confirmed_rows"] if transport is not None else []
        ),
        "terminal": (episode["terminal"], ["timeline/terminal_hold"]),
    }, {
        "bilateral_contact_rows": int(bilateral.sum()) if bilateral is not None else None,
        "regrasp_contact_rows": int(regrasp.sum()) if regrasp is not None else None,
    }


def coverage(mask, episode, pixels, phase_status="available"):
    selected = np.flatnonzero(mask)
    count = len(selected)
    visible = None
    if pixels is not None:
        values = np.asarray(pixels)[selected]
        visible = {
            "rows_with_pixels": int(np.count_nonzero(values > 0)),
            "rows_with_pixels_fraction": float(np.mean(values > 0)) if count else None,
            "visible_object_pixels_total": int(values.sum()),
            "visible_object_pixels_median": float(np.median(values)) if count else None,
            "visible_object_pixels_p95": float(np.quantile(values, 0.95)) if count else None,
            "center_in_view_but_no_pixels_rows": int(np.count_nonzero(episode["center_in_view"][selected] & (values == 0))),
            "center_outside_but_pixels_rows": int(np.count_nonzero(~episode["center_in_view"][selected] & (values > 0))),
        }
    return {
        "status": phase_status if count or phase_status != "available" else "empty_event_mask",
        "rows": count,
        "first_replay_row": int(episode["rows"][selected[0]]) if count else None,
        "last_replay_row": int(episode["rows"][selected[-1]]) if count else None,
        "first_execution_frame": int(episode["frames"][selected[0]]) if count else None,
        "last_execution_frame": int(episode["frames"][selected[-1]]) if count else None,
        "projected_center_in_view_rows": int(episode["center_in_view"][selected].sum()),
        "projected_center_in_view_fraction": float(np.mean(episode["center_in_view"][selected])) if count else None,
        "visible_pixels": visible,
    }


def audit(episode_path, csv_path, output_path):
    episode = read_episode(episode_path)
    with open(csv_path, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    alignment = validate_visibility(rows, episode)
    pixels = alignment["pixels_by_row"] if alignment["status"] == "matched" and alignment["visible_pixels_available"] else None
    phases, contact_counts = phase_masks(episode)
    all_rows = np.ones(len(episode["rows"]), dtype=bool)
    phase_summaries = {}
    for name, (mask, sources) in phases.items():
        if mask is None:
            phase_summaries[name] = {"status": "unavailable_missing_event_mask", "mask_sources": sources}
            continue
        status = "partial_contact_masks" if name == "contact" and len(sources) < 2 else "available"
        phase_summaries[name] = coverage(mask, episode, pixels, status)

    report = {
        "episode": {
            "episode_id": episode["episode_id"],
            "trace_sha256": episode["trace_sha256"],
            "pair_sha256": episode["pair_sha256"],
            "object_id": episode["object_id"],
            "rows": len(episode["rows"]),
            "execution_frame_first": int(episode["frames"][0]),
            "execution_frame_last": int(episode["frames"][-1]),
        },
        "projection": {
            "camera_pose": "vision/T_world_head_sapien",
            "object_pose": "object/T_world_object",
            "intrinsic": "vision/K_head",
            "image_size_wh": [episode["width"], episode["height"]],
            "projected_center_in_view_rows": int(episode["center_in_view"].sum()),
            "projected_center_in_view_fraction": float(np.mean(episode["center_in_view"])),
            "convention": "Camera-local pose axes treated as [forward,left,up] and projected as [-left,-up,forward]; no missing or legacy extrinsic is inferred",
        },
        "csv_alignment": {key: value for key, value in alignment.items() if key != "pixels_by_row"},
        "contact_event_rows": contact_counts,
        "limitations": [
            "The CSV has no direct trace hash or object id; association relies on replay row, execution frame, projected center, and available depth.",
            "This audit measures recorded-camera scene coverage; it does not validate mount extrinsics, register source video, or establish source tracking.",
        ],
        "coverage": {
            "all_rows": coverage(all_rows, episode, pixels),
            "phases": phase_summaries,
            "overlap": "Phase masks are independent and may overlap.",
            "visible_pixel_source": (
                "visible_object_pixels from CSV, used only after row/frame and projection validation"
                if pixels is not None else "unavailable because CSV was rejected or has no complete visible_object_pixels column"
            ),
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_hdf5", type=Path)
    parser.add_argument("visibility_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.episode_hdf5, args.visibility_csv, args.output_json)
    except (OSError, ValueError, KeyError) as exc:
        print(f"episode view audit failed: {exc}", file=sys.stderr)
        return 1
    alignment = report["csv_alignment"]
    print(json.dumps({
        "output_json": str(args.output_json),
        "episode_id": report["episode"]["episode_id"],
        "csv_status": alignment["status"],
        "csv_reason": alignment["reason"],
        "projected_center_in_view_rows": report["projection"]["projected_center_in_view_rows"],
        "visible_pixels_used": report["coverage"]["all_rows"]["visible_pixels"] is not None,
    }, indent=2))
    return 0 if alignment["status"] == "matched" else 2


if __name__ == "__main__":
    raise SystemExit(main())
