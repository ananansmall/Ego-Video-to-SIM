
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Export EgoFound3R hand provenance by source frame and side.")
    parser.add_argument("inference", type=Path)
    parser.add_argument("valid_export", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    payload = torch.load(args.inference, map_location="cpu", weights_only=True)
    valid = payload["hand_metric_valid_full"].numpy()
    display = payload["hand_display_valid_full"].numpy()
    filled = payload["hand_missing_fill_full"].numpy()
    mode = payload["hand_missing_fill_mode_full"].numpy()
    if not (valid.ndim == 2 and valid.shape[1] == 2 and valid.shape == display.shape == filled.shape == mode.shape):
        raise ValueError("Expected matching [source_frame, (left, right)] metadata arrays")
    if not np.array_equal(valid, np.load(args.valid_export, allow_pickle=False)):
        raise ValueError("Inference metric mask differs from the supplied exported hand mask")

    raw_count = np.zeros(valid.shape, dtype=np.uint16)
    accepted_count = np.zeros_like(raw_count)
    rejection_bits = np.zeros(valid.shape, dtype=np.uint8)
    anchor_record_count = np.zeros(valid.shape[0], dtype=np.uint16)
    provenance = payload["hand_anchor_filter"]
    for clip in provenance["clips"]:
        frames = clip["frame_indices"].numpy()
        if (frames < 0).any() or (frames >= len(valid)).any():
            raise ValueError("Hand anchor outside the inference timeline")
        np.add.at(anchor_record_count, frames, 1)
        np.add.at(raw_count, frames, clip["raw_valid"].numpy())
        np.add.at(accepted_count, frames, clip["accepted"].numpy())
        np.bitwise_or.at(rejection_bits, frames, clip["rejection_reason"].numpy())

    anchors = accepted_count > 0
    left_anchor = np.full(valid.shape, -1, dtype=np.int32)
    right_anchor = np.full_like(left_anchor, -1)
    frame_ids = np.arange(len(valid))
    for side in range(2):
        observed = frame_ids[anchors[:, side]]
        if not len(observed):
            continue
        prev = np.searchsorted(observed, frame_ids, side="right") - 1
        nxt = np.searchsorted(observed, frame_ids)
        before = prev >= 0
        after = nxt < len(observed)
        left_anchor[before, side] = observed[prev[before]]
        right_anchor[after, side] = observed[nxt[after]]

    with args.mapping.open(newline="") as file:
        rows = list(csv.DictReader(file))
    frames = np.array([int(row["source_frame"]) for row in rows])
    if not len(frames) or not np.all(np.diff(frames) == 1) or frames[0] < 0 or frames[-1] >= len(valid):
        raise ValueError("Retarget mapping does not contain consecutive in-range source frames")
    selected = [row for row in rows if row["source_type"] == "ef3r_camera"]
    selected_filled = [int(row["source_frame"]) for row in selected
                       if filled[int(row["source_frame"]), ("left", "right").index(row["human_hand"])]]

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "hand_provenance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("source_frame", "side", "metric_valid", "display_valid", "missing_fill",
                         "fill_mode", "anchor_records", "raw_anchor_valid_count", "accepted_anchor_count",
                         "anchor_rejection_bits", "previous_or_exact_accepted_frame", "next_accepted_frame"))
        for frame in frames:
            for side, name in enumerate(("left", "right")):
                idx = (frame, side)
                writer.writerow((frame, name, int(valid[idx]), int(display[idx]), int(filled[idx]),
                                 mode[idx], anchor_record_count[frame], raw_count[idx], accepted_count[idx],
                                 rejection_bits[idx], left_anchor[idx], right_anchor[idx]))
    np.savez_compressed(
        args.output / "hand_provenance.npz", source_frame=frames, metric_valid=valid[frames],
        display_valid=display[frames], missing_fill=filled[frames], fill_mode=mode[frames],
        anchor_record_count=anchor_record_count[frames], raw_anchor_valid_count=raw_count[frames],
        accepted_anchor_count=accepted_count[frames], rejection_bits=rejection_bits[frames],
        previous_or_exact_accepted_frame=left_anchor[frames], next_accepted_frame=right_anchor[frames],
    )
    ranges = {}
    for first, last in ((427, 427), (499, 520), (577, 584), (686, 720)):
        sl = slice(first, last + 1)
        ranges[f"{first}-{last}"] = {
            "metric_valid_LR": valid[sl].sum(axis=0).tolist(),
            "missing_fill_LR": filled[sl].sum(axis=0).tolist(),
            "accepted_anchor_frames_LR": [frame_ids[sl][anchors[sl, side]].tolist() for side in range(2)],
        }
    summary = dict(
        frame_range=[int(frames[0]), int(frames[-1])],
        side_order=["left", "right"],
        inference_sha256=sha256(args.inference),
        retarget_mapping_sha256=sha256(args.mapping),
        hand_anchor_schema=provenance["schema_version"],
        fill_enabled_by_clip=sorted({bool(clip["options"]["fill_missing"]) for clip in provenance["clips"]}),
        anchor_filter_reason_bits=provenance["clips"][0]["reason_bits"],
        hand_fill_modes={"0": "unflagged", "1": "bracketed", "2": "single_anchor", "3": "cross_chunk", "4": "no_anchor"},
        camera_input_frames=len(selected),
        camera_input_filled_frames=selected_filled,
        ranges=ranges,
        contact_evidence_policy="An unfilled estimate may still be interpolated between H-rate anchors. A filled frame may seed geometry but cannot alone establish physical contact.",
    )
    (args.output / "hand_provenance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Exported {len(frames)} frames; {len(selected_filled)}/{len(selected)} prior selected camera inputs flagged as filled.")


if __name__ == "__main__":
    main()
