"""Embed raw metric 3D hand inputs and source-row provenance in an episode HDF5."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text(value):
    return str(np.asarray(value).item())


def write_value(group, name, value):
    value = np.asarray(value)
    if value.dtype.kind in "US":
        group.create_dataset(name, data=value.astype(object), dtype=h5py.string_dtype("utf-8"))
    else:
        group.create_dataset(name, data=value)


def embed(episode, hand_path, pair_path, generator, source_label, sidecar):
    hand_hash, pair_hash = sha256(hand_path), sha256(pair_path)
    geometry = pair_path.with_name("geometry.json")
    mapping = json.loads(geometry.read_text())["provenance"]["hand_mapping"]
    if mapping["hand_sha256"] != hand_hash:
        raise ValueError("hand archive does not match the package's registered source")
    generator_hash = sha256(generator)
    raw_bytes = hand_path.read_bytes()
    with np.load(hand_path, allow_pickle=False) as archive:
        hand = {key: archive[key] for key in archive.files}
    with np.load(pair_path, allow_pickle=False) as archive:
        pair = {key: archive[key] for key in archive.files}

    required = {"wrist", "middle_mcp", "thumb_mcp", "thumb_tip", "index_tip", "source", "hand_side", "frame", "phase", "video_fps"}
    if not required.issubset(hand) or "T_world_pad" in hand:
        raise ValueError("source must contain 3D hand landmarks and no robot pad targets")
    source = text(hand["source"])
    if "synthetic" not in source.lower():
        raise ValueError("this helper records the synthetic cup hand fixture only")
    source_rows = np.asarray(pair["hand_source_row"], dtype=np.int64)
    source_frames = np.asarray(pair["src_frames"], dtype=np.int64)
    if source_rows.shape != source_frames.shape or len(source_rows) != len(pair["T_world_pad"]):
        raise ValueError("pair row maps do not match paired target rows")
    observed = source_rows[source_rows >= 0]
    if not np.array_equal(observed, np.arange(len(hand["wrist"]))):
        raise ValueError("pair hand-source map must cite every source row in order")

    mapping_hash = hashlib.sha256(source_rows.astype("<i8").tobytes()).hexdigest()
    provenance = {
        "input_kind": "metric_3d_hand_landmarks",
        "source_input_sha256": hand_hash,
        "source_input_path": source_label,
        "input_keys": sorted(hand),
        "source": source,
        "hand_side": text(hand["hand_side"]),
        "coordinate_frame": text(hand["frame"]),
        "video_fps": float(np.asarray(hand["video_fps"]).item()),
        "source_hand_rows": int(len(hand["wrist"])),
        "paired_target_rows": int(len(source_rows)),
        "pair_sha256": pair_hash,
        "hand_source_row_sha256": mapping_hash,
        "generator_path": str(generator),
        "generator_sha256": generator_hash,
        "embedding_script_path": str(Path(__file__).as_posix()),
        "embedding_script_sha256": sha256(Path(__file__)),
        "source_video_sha256": None,
        "stage0_sha256": None,
        "real_observation": False,
        "synthetic": True,
        "physical_hold_claimed": False,
        "conversion_note": "R1 T_world_pad targets are downstream outputs in paired_targets.npz; source hand input contains 3D landmarks and no T_world_pad key.",
    }
    with h5py.File(episode, "r+") as h5:
        if h5.attrs.get("pair_sha256") != pair_hash or h5.attrs.get("geometry_sha256") != sha256(geometry):
            raise ValueError("episode pair or geometry does not match this package")
        if "metadata" not in h5:
            raise ValueError("episode has no Agent 5 metadata group")
        metadata = h5["metadata"]
        for name in ("hand_input", "hand_input_provenance_json"):
            if name in metadata:
                del metadata[name]
        group = metadata.create_group("hand_input")
        for name in ("input_kind", "source_input_sha256", "source_input_path", "source", "hand_side",
                     "coordinate_frame", "video_fps", "source_hand_rows", "paired_target_rows",
                     "pair_sha256", "hand_source_row_sha256", "generator_path", "generator_sha256",
                     "synthetic", "real_observation", "physical_hold_claimed", "conversion_note",
                     "embedding_script_path", "embedding_script_sha256"):
            group.attrs[name] = provenance[name]
        for name, value in hand.items():
            write_value(group, name, value)
        group.create_dataset("raw_npz_bytes", data=np.frombuffer(raw_bytes, dtype=np.uint8), compression="gzip")
        group.create_dataset("paired_target_hand_source_row", data=source_rows)
        group.create_dataset("paired_target_source_frames", data=source_frames)
        metadata.create_dataset("hand_input_provenance_json", data=json.dumps(provenance, indent=2, sort_keys=True),
                                dtype=h5py.string_dtype("utf-8"))
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    with h5py.File(episode, "r") as h5:
        stored = bytes(h5["metadata/hand_input/raw_npz_bytes"][:])
        if hashlib.sha256(stored).hexdigest() != hand_hash:
            raise RuntimeError("embedded hand archive hash mismatch")
    print(json.dumps({"hand_sha256": hand_hash, "pair_sha256": pair_hash,
                      "source_rows": len(hand["wrist"]), "paired_rows": len(source_rows),
                      "sidecar": str(sidecar)}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-hdf5", type=Path, required=True)
    parser.add_argument("--hand-input-npz", type=Path, required=True)
    parser.add_argument("--paired-targets-npz", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    args = parser.parse_args()
    embed(args.episode_hdf5, args.hand_input_npz, args.paired_targets_npz,
          args.generator, args.source_label, args.sidecar)
