"""Measure hand shape and robot scale separately, on the frames with paired observations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
MCP = [1, 5, 9, 13, 17]


def length(v):
    return np.linalg.norm(v, axis=-1)


def mm(v):
    return np.asarray(v) * 1000.0


def summary(values):
    values = np.asarray(values)
    if not len(values):
        return {"n": 0}
    if not np.isfinite(values).all():
        raise ValueError("non-finite measurement on an observed row")
    return dict(
        n=len(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        maximum=float(np.max(values)),
    )


def lengths(joints):
    # OpenPose: each digit has four joints in a chain from the wrist.
    parent = np.arange(20)
    parent[np.asarray(MCP) - 1] = 0
    return {
        "skeleton_length": length(joints[..., 1:, :] - joints[..., parent, :]).sum(-1),
        "palm_breadth": length(joints[..., 5, :] - joints[..., 17, :]),
        "pinch_aperture": length(joints[..., 4, :] - joints[..., 8, :]),
    }


def rows_for_lengths(rows, frames, mask, side, metric, ref, actual):
    for frame, x, y in zip(frames[mask], mm(ref[mask]), mm(actual[mask])):
        if not np.isfinite([x, y]).all() or min(x, y) < 0:
            raise ValueError(f"invalid {metric} at source frame {frame}")
        rows.append(
            dict(
                frame=int(frame),
                side=side,
                metric=metric,
                reference_mm=x,
                compared_mm=y,
                delta_mm=y - x,
                ratio=y / x if x > 0 else None,
            )
        )
    comparable = mask & (ref > 0)
    return dict(
        reference_mm=summary(mm(ref[mask])),
        compared_mm=summary(mm(actual[mask])),
        paired_delta_mm=summary(mm(actual[mask] - ref[mask])),
        absolute_delta_mm=summary(mm(np.abs(actual[mask] - ref[mask]))),
        ratio=summary(actual[comparable] / ref[comparable]),
    )


def hand_shapes(obs, ref, rows):
    for key in ("video_sha256", "source_frames", "hand_side", "joint_order"):
        np.testing.assert_array_equal(obs[key], ref[key], err_msg=key)
    np.testing.assert_array_equal(obs["hand_side"], SIDES)
    np.testing.assert_equal(str(obs["joint_order"]), "openpose")
    f = obs["source_frames"]
    if not len(f) or not np.all(f[1:] > f[:-1]):
        raise ValueError("source timeline must be nonempty and strictly increasing")
    p, g = obs["joints_camera_m"], ref["joints_camera_m"]
    if p.shape != g.shape or p.shape != (len(f), 2, 21, 3):
        raise ValueError("expected same-frame OpenPose hands in camera metres")
    for z in (obs, ref):
        if z["valid"].dtype != bool or z["valid"].shape != (len(f), 2):
            raise ValueError("invalid two-hand observation mask")
    mask = obs["valid"] & ref["valid"]
    predicted, truth = lengths(p), lengths(g)
    result = {}
    for i, side in enumerate(SIDES):
        result[side] = {
            name: rows_for_lengths(
                rows, f, mask[:, i], side, name, truth[name][:, i], v[:, i]
            )
            for name, v in predicted.items()
        }
        result[side]["wrist_z_bias_mm"] = summary(mm((p - g)[mask[:, i], i, 0, 2]))
    result["inter_wrist"] = rows_for_lengths(
        rows,
        f,
        mask.all(1),
        "both",
        "inter_wrist",
        length(g[:, 0, 0] - g[:, 1, 0]),
        length(p[:, 0, 0] - p[:, 1, 0]),
    )
    return result


def stage0(landmarks, trace, axes, debug, rows):
    frames = trace["src_frames"]
    np.testing.assert_array_equal(axes["frames"], frames)
    np.testing.assert_array_equal(landmarks["src_frames"], frames)
    fixture = debug["fixture"]
    r, t = fixture[:3, :3], fixture[:3, 3]
    centers, pads, fk, observed = [], [], [], []
    result = {
        "world_transform_singular_values": np.linalg.svd(r, compute_uv=False).tolist(),
        "world_transform_determinant": float(np.linalg.det(r)),
    }
    for side, suffix in zip(SIDES, ("_left", "")):
        v = landmarks["visible_" + side]
        np.testing.assert_array_equal(v, axes[side + "_valid"])
        np.testing.assert_array_equal(v, trace["hand_observed" + suffix])
        tips = landmarks["J_" + side][:, :2].mean(
            axis=1
        )  # official HOT3D named landmark order
        src, target, actual = [
            axes[side + "_" + key] for key in ("source", "target", "fk")
        ]
        np.testing.assert_allclose(src[v, :3, 3], (tips @ r.T + t)[v], atol=1e-6)
        np.testing.assert_array_equal(target[v], trace["T_world_pad" + suffix][v])
        for name, a, b in (
            ("hand_to_target", src, target),
            ("target_to_fk", target, actual),
        ):
            aa, bb = a[v], b[v]
            pos = mm(length(bb[:, :3, 3] - aa[:, :3, 3]))
            angle = (
                np.rad2deg(
                    Rotation.from_matrix(
                        aa[:, :3, :3].transpose(0, 2, 1) @ bb[:, :3, :3]
                    ).magnitude()
                )
                if len(aa)
                else []
            )
            result.setdefault(side, {})[name] = dict(
                position_mm=summary(pos), orientation_deg=summary(angle)
            )
        centers.append(tips)
        pads.append(target[:, :3, 3])
        fk.append(actual[:, :3, 3])
        observed.append(v)
    common = observed[0] & observed[1]
    span = length(centers[0] - centers[1])
    for name, p in (("target_span", pads), ("fk_span", fk)):
        result[name] = rows_for_lengths(
            rows, frames, common, "both", name, span, length(p[0] - p[1])
        )
    result["object_center_transfer_error_mm"] = summary(
        mm(
            length(
                (fixture @ debug["obj_source"])[:, :3, 3]
                - trace["T_world_object"][:, :3, 3]
            )
        )
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="layer", required=True)
    for mode, names in (
        ("hands", ["obs", "reference"]),
        ("stage0", ["landmarks", "trace", "axes", "debug"]),
    ):
        parser = sub.add_parser(mode)
        for name in names:
            parser.add_argument(name, type=Path)
        parser.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    inputs = {k: v for k, v in vars(a).items() if k not in ("out", "layer")}
    data = []
    receipts = {}
    for key, path in inputs.items():
        receipts[key] = {
            "name": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        with np.load(path, allow_pickle=False) as pack:
            data.append(dict(pack))
    rows = []
    measures = (hand_shapes if a.layer == "hands" else stage0)(*data, rows)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "scale_frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "frame",
                "side",
                "metric",
                "reference_mm",
                "compared_mm",
                "delta_mm",
                "ratio",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    (a.out / "scale.json").write_text(
        json.dumps(
            dict(layer=a.layer, inputs=receipts, metrics=measures),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
