"""Check the numerical handoff on one source timeline, independently of IK or physics."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_vidihand2 import MANO_TO_OPENPOSE, camera_intrinsics
from source_video import sha256_file, verify_source_video


SIDES = ("left", "right")
# Data-review budgets on observed rows. These do not enter the IK or controller.
P95_MM, PEAK_MM = 30., 60.
P95_DEG, PEAK_DEG = 12., 25.


def equal(actual, expected, label, frames=None):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"{label}: expected shape {b.shape}, got {a.shape}")
    match = a == b
    if a.dtype.kind == "f" and b.dtype.kind == "f":
        match |= np.isnan(a) & np.isnan(b)
    if not match.all():
        idx = tuple(np.argwhere(~match)[0])
        where = f" F{frames[idx[0]]}" if idx and frames is not None else ""
        if len(idx) >= 2 and a.shape[1] == 2 and frames is not None:
            where += f" {SIDES[idx[1]]}"
        raise ValueError(f"{label}{where}: expected {b[idx]}, got {a[idx]}")


def ordered(frames):
    if (frames.ndim != 1 or not len(frames) or frames.dtype.kind not in "iu"
            or np.any(frames < 0) or np.any(frames[1:] <= frames[:-1])):
        raise ValueError("source frames must be nonnegative, ordered, unique integers")


def rigid(poses, label):
    if (poses.shape[-2:] != (4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[..., 3, :], [0, 0, 0, 1], atol=1e-5)):
        raise ValueError(f"{label}: invalid homogeneous poses")
    rot = poses[..., :3, :3]
    if (not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(rot), 1, atol=1e-3)):
        raise ValueError(f"{label}: rotation is not proper; check scale, reflection and axes")


def check_observations(obs, digest, raw=None):
    frames, time = obs["source_frames"], obs["timestamps_s"]
    ordered(frames)
    equal(obs["video_sha256"], digest, "source video SHA")
    equal(obs["hand_side"], SIDES, "hand slot order")
    if time.shape != frames.shape or not np.isfinite(time).all() or np.any(time[1:] <= time[:-1]):
        raise ValueError("timestamps must be finite and strictly increasing")
    n = len(frames)
    joints, valid = obs["joints_camera_m"], obs["valid"]
    flags = [valid, obs["contact_valid"], obs["contact_candidate"]]
    if any(x.shape != (n, 2) or x.dtype != bool for x in flags):
        raise ValueError("invalid hand/contact masks")
    if joints.shape != (n, 2, 21, 3) or not np.isfinite(joints[valid]).all():
        raise ValueError("invalid observed camera joints")
    if (flags[2] & ~flags[1]).any():
        raise ValueError("contact candidate without contact observation")
    if raw is not None:
        equal(obs["joint_order"], "openpose", "joint order")
        equal(obs["hand_source"], "ViDiHand2", "hand source")
        equal(obs["contact_source"], "EgoFound3R", "contact source")
        equal(raw["source_frame_ids"], frames, "native frame axis")
        equal(raw["valid"], valid, "native hand validity", frames)
        src = raw["joints3d"]
        if src.shape != joints.shape or raw["valid"].dtype != bool:
            raise ValueError("invalid native hand layout")
        # Missing joints do not assert a physical pose.
        delta = np.linalg.norm(joints - src[:, :, MANO_TO_OPENPOSE], axis=-1)
        mismatch = np.argwhere(valid & ((delta != 0).any(-1)))
        if len(mismatch):
            row, side = mismatch[0]
            raise ValueError(f"native MANO to OpenPose F{frames[row]} {SIDES[side]}: "
                             f"max joint error {delta[row,side].max()*1000:.3f} mm")
    return dict(frames=n, observed_by_side=valid.sum(0).tolist(), contact_candidates_by_side=flags[2].sum(0).tolist())


def check_hand_motion(obs):
    """Flag a large, isolated out-and-back motion on three consecutive observed source frames."""
    frames, times = obs["source_frames"], obs["timestamps_s"]
    joints, valid = obs["joints_camera_m"], obs["valid"]
    if (joints.shape != (len(frames), 2, 21, 3) or valid.shape != (len(frames), 2)
            or valid.dtype != bool or not np.isfinite(joints[valid]).all()):
        raise ValueError("invalid observed source hand geometry")
    # Use the palm (wrist plus four MCPs) so ordinary finger closing does not look like translation.
    palm = joints[:, :, [0, 5, 9, 13, 17]].mean(axis=2)
    step = np.diff(palm, axis=0) * 1000
    contiguous = (np.diff(frames) == 1)
    eligible = valid[:-2] & valid[1:-1] & valid[2:] & (contiguous[:-1] & contiguous[1:])[:, None]
    weight = ((times[1:-1] - times[:-2]) / (times[2:] - times[:-2]))[:, None, None]
    error = np.linalg.norm((1-weight)*step[:-1] - weight*step[1:], axis=-1)
    reversing = (step[:-1] * step[1:]).sum(-1) < 0
    large = (np.linalg.norm(step[:-1], axis=-1) > PEAK_MM) & (np.linalg.norm(step[1:], axis=-1) > PEAK_MM)
    bad = np.argwhere(eligible & reversing & large & (error > PEAK_MM))
    if len(bad):
        i, j = bad[0]
        raise ValueError(f"check source data F{frames[i+1]} {SIDES[j]}: isolated palm excursion "
                         f"{error[i,j]:.1f} mm vs adjacent observed frames; review hand and camera motion")
    return {"observed_triplets": eligible.sum(0).tolist(),
            "max_interpolation_residual_mm": [float(error[:,j][eligible[:,j]].max())
                                              if eligible[:,j].any() else None for j in range(2)]}


def check_reference(obs, ref, digest, result):
    """Compare independently supplied OpenPose camera-space joints at shared, observed source frames."""
    equal(ref["video_sha256"], digest, "reference source video")
    equal(ref["hand_side"], SIDES, "reference hand sides")
    equal(ref["joint_order"], "openpose", "reference joint order")
    name = str(ref["reference_source"].item())
    if not name.strip():
        raise ValueError("identify the independent hand reference")
    f, v, joints = ref["source_frames"], ref["valid"], ref["joints_camera_m"]
    ordered(f)
    if v.shape != (len(f),2) or v.dtype != bool or joints.shape != (len(f),2,21,3) or not np.isfinite(joints[v]).all():
        raise ValueError("invalid independent reference geometry or mask")
    frames, i, k = np.intersect1d(obs["source_frames"], f, return_indices=True)
    mask = obs["valid"][i] & v[k]
    if not mask.any():
        raise ValueError("no common observed hand with reference")
    error = np.linalg.norm(obs["joints_camera_m"][i] - joints[k], axis=-1).mean(-1)*1000
    stats = result["reference"] = {"source": name, "by_side": {}}
    problems = []
    for j, side in enumerate(SIDES):
        rows = mask[:,j]
        values, ids = error[rows,j], frames[rows]
        record = stats["by_side"][side] = {"compared": int(rows.sum()), "available": int(v[:,j].sum())}
        if not len(values):
            if v[:,j].any():
                problems.append(f"{side} has reference observations but no matched observed frames")
            continue
        peak, p95 = np.argmax(values), float(np.quantile(values,.95))
        record.update(mean_mm=float(values.mean()), p95_mm=p95, max_mm=float(values[peak]), worst_frame=int(ids[peak]))
        if p95 > P95_MM or values[peak] > PEAK_MM:
            first = np.flatnonzero(values > (P95_MM if p95 > P95_MM else PEAK_MM))[0]
            problems.append(f"{side} F{ids[first]} mean joint error {values[first]:.1f} mm; worst F{ids[peak]} {values[peak]:.1f} mm")
    if problems:
        raise ValueError("check independent hand reference, axes and units: " + " | ".join(problems))


def verify_scene_source(run, stage, artifact, embedded, digest):
    """Bind reused scene geometry to the video, including old producers that wrote a separate receipt."""
    if embedded is not None:
        equal(embedded, digest, f"{stage} source video")
        return
    receipt = json.loads((run/".pipeline"/(stage+".identity.json")).read_text())
    equal(receipt["stage"], stage, "scene producer")
    equal(receipt["inputs"]["video"]["sha256"], digest, f"{stage} source video")
    equal(receipt["outputs"][artifact.name]["sha256"], sha256_file(artifact), f"{stage} output SHA")


def check_registration(run, obs, ef, contact, digest):
    path = run / "registration"
    report = json.loads((path/"registration.json").read_text())
    limits = np.asarray(report["limits"], float)
    measured = np.array([report["heldout_p95_mm"], report["heldout_p95_deg"]])
    if (report["accepted"] is not True or limits.shape != (2,) or not np.isfinite(limits).all()
            or np.any(limits < 0) or not np.isfinite(measured).all() or np.any(measured > limits)):
        raise ValueError("registration held-out position/orientation was not accepted")
    frames, times = np.asarray(ef["source_frame_indices"]), np.asarray(ef["timestamps_sec"])
    camera = np.asarray(ef["camera_pose_metric_full"], dtype=float)
    mask = np.asarray(ef["camera_pose_metric_valid_full"], bool)
    if mask.shape != frames.shape or camera.shape not in ((len(frames),3,4), (len(frames),4,4)):
        raise ValueError("invalid native camera layout")
    cam_valid = mask & np.isfinite(camera).all(axis=(1, 2))
    ordered(frames)
    source_valid = np.asarray(ef["hand_metric_valid_full"], bool) if obs is None else obs["valid"]
    source_joints = ef["hand_joint_xyz_metric_full"].float().numpy() if obs is None else obs["joints_camera_m"]
    if source_valid.shape != (len(frames),2) or source_joints.shape != (len(frames),2,21,3):
        raise ValueError("invalid native hand layout before registration")
    with np.load(path/"registered_hands.npz", allow_pickle=False) as h, np.load(path/"registered_cameras.npz", allow_pickle=False) as c:
        for pack in (h,c):
            equal(pack["video_sha256"], digest, "registered source video")
            equal(pack["source_frames"], frames, "registered frames")
            equal(pack["timestamps_s"], times, "registered timestamps", frames)
        equal(h["hand_side"], SIDES, "registered hand sides")
        equal(h["joint_order"], "openpose", "registered joint order")
        equal(h["hand_source"], "EgoFound3R" if obs is None else "ViDiHand2", "registered hand source")
        equal(h["contact_source"], "EgoFound3R", "registered contact source")
        equal(c["valid"], cam_valid, "registered camera validity", frames)
        v = source_valid & cam_valid[:, None]
        equal(h["valid"], v, "registered joint validity", frames)
        equal(h["filled"], np.asarray(ef["hand_missing_fill_full"], bool) if obs is None else np.zeros_like(v),
              "registered fill provenance", frames)
        for key, value in contact.items():
            equal(h[key], value, key, frames)
        T = c["T_world_camera"]
        if T.shape != (len(frames),4,4) or not cam_valid.any():
            raise ValueError("missing registered camera poses")
        rigid(T[cam_valid], "registered camera")
        # Independent inverse of EF's world-to-camera composed with the fitted Sim(3) in metres.
        rot = np.asarray(report["R_ef_to_ras"], float)
        scale = float(report["scale_ef_m_to_ras"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid registration scale")
        w = camera[cam_valid, :3, :3]
        expected_rotation = rot @ w.transpose(0, 2, 1)
        expected_center = (-expected_rotation @ camera[cam_valid, :3, 3, None])[..., 0] + np.asarray(report["t_ef_to_ras"])/scale
        # Tie the held-out result to the independent RAS input, not just to its JSON verdict.
        alignment_path = run/"ras/coordinate_alignment.json"
        gravity = json.loads(alignment_path.read_text())
        verify_scene_source(run, "ras_mainv3", alignment_path, gravity.get("source_video_sha256"), digest)
        gravity_pose = np.eye(4)
        gravity_pose[:3,:3], gravity_pose[:3,3] = gravity["R"], gravity["t"]
        rigid(gravity_pose, "RAS gravity alignment")
        map_path = run/"ras_map/ras_raw.npz"
        with np.load(map_path, allow_pickle=False) as ras:
            verify_scene_source(run, "ras_map", map_path, ras.get("source_video_sha256"), digest)
            rf = ras["source_frames"]
            ordered(rf)
            raw = ras["w2c"][:, :3, :4]
        same, ei, ri = np.intersect1d(frames, rf, return_indices=True)
        eligible = cam_valid[ei] & np.isfinite(raw[ri]).all(axis=(1,2))
        if eligible.sum() < 8:
            raise ValueError("registration has fewer than eight shared camera frames")
        equal(report["source_frames"], same[eligible], "registration shared frame axis")
        held = same[eligible][::4]
        equal(report["heldout_frames"], held, "registration held-out frame axis")
        i, j = np.searchsorted(frames,held), np.searchsorted(rf,held)
        world_rot = gravity_pose[:3,:3] @ raw[j,:,:3].transpose(0,2,1)
        world_pos = (-world_rot @ raw[j,:,3,None])[...,0] + gravity_pose[:3,3]
        ras_poses = np.broadcast_to(np.eye(4), (len(held), 4, 4)).copy()
        ras_poses[:,:3,:3], ras_poses[:,:3,3] = world_rot, world_pos
        rigid(ras_poses, "held-out RAS camera")
        dist = np.linalg.norm(world_pos/scale - T[i,:3,3],axis=1)*1000
        rel = world_rot.transpose(0,2,1) @ T[i,:3,:3]
        # Use a rotation magnitude stable for float32 inputs close to identity.
        from scipy.spatial.transform import Rotation
        angle = np.rad2deg(Rotation.from_matrix(rel).magnitude())
        actual = np.quantile(np.c_[dist,angle],.95,axis=0)
        if not np.allclose(measured, actual, atol=.01, rtol=1e-5) or np.any(actual > limits+1e-6):
            raise ValueError(f"RAS holdout disagrees: P95 {actual[0]:.3f} mm / {actual[1]:.3f} deg, worst position F{held[np.argmax(dist)]}")
        if (not np.allclose(T[cam_valid, :3, :3], expected_rotation, atol=1e-5, rtol=0)
                or not np.allclose(T[cam_valid, :3, 3], expected_center, atol=1e-5, rtol=0)):
            raise ValueError("registered camera differs from same-frame EgoFound3R extrinsics and fitted transform")
        expected = np.einsum("fij,fhkj->fhki", T[:, :3, :3], source_joints) + T[:, None, None, :3, 3]
        joints = h["world_joints"]
        if joints.shape != expected.shape: raise ValueError("registered world joint layout changed")
        err = np.linalg.norm(joints - expected, axis=-1).max(axis=-1) * 1000
        bad = np.argwhere(v & (~np.isfinite(err) | (err > .01)))
        if len(bad):
            i,j = bad[0]
            raise ValueError(f"world joint round-trip F{frames[i]} {SIDES[j]}: {err[i,j]:.3f} mm (serialization tolerance 0.01 mm)")
        return dict(heldout_p95_mm=float(measured[0]), heldout_p95_deg=float(measured[1]), registered_by_side=v.sum(0).tolist(),
                    max_joint_residual_mm=float(err[v].max()) if v.any() else None)


def check_stage0(h, t, digest, result):
    frames, src = t["src_frames"], h["source_frames"]
    ordered(src)
    ordered(frames)
    equal(h["video_sha256"], digest, "registered source video")
    equal(h["hand_side"], SIDES, "registered hand sides")
    equal(h["joint_order"], "openpose", "registered joint order")
    idx = np.searchsorted(src, frames)
    if np.any(idx == len(src)) or not np.array_equal(src[idx], frames):
        raise ValueError("Stage 0 contains source frames outside registered hands")
    factor = float(t.get("spatial_scale_factor", 1.))
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("invalid Stage 0 spatial scale")
    result["by_side"] = {}
    problems = []
    for j,(side,suffix) in enumerate((("left","_left"),("right",""))):
        observed = h["valid"][idx, j]
        if "T_world_pad"+suffix not in t and not observed.any():
            result["by_side"][side] = {"observed": 0}
            continue
        if "T_world_pad"+suffix not in t:
            raise ValueError(f"{side} F{frames[observed][0]}: observed hand missing from Stage 0")
        equal(t["hand_observed"+suffix], observed, f"{side} observed mask", frames)
        if not observed.any():
            result["by_side"][side] = {"observed": 0}
            continue
        if side == "left" and "left_pad_valid" in t and np.any(observed & ~t["left_pad_valid"]):
            raise ValueError(f"left F{frames[observed & ~t['left_pad_valid']][0]}: observed hand has no valid pad")
        pads = t["T_world_pad"+suffix][observed]
        rigid(pads, f"{side} pad")
        f = frames[observed]
        joints = h["world_joints"][idx[observed],j] * factor
        tips = (joints[:,4]+joints[:,8])/2  # OpenPose thumb and index tips, R1 internal pad centre
        y = (joints[:,8]-joints[:,4]) * (-1 if side=="left" else 1)
        x = tips-joints[:,0]
        # Closure-priority anatomical basis for auditing the frozen SVD target.
        z = np.cross(x,y)
        ylen, zlen = np.linalg.norm(y,axis=1), np.linalg.norm(z,axis=1)
        good = (ylen > 1e-8) & (zlen > 1e-10) & np.isfinite(ylen) & np.isfinite(zlen)
        if not good.all():
            raise ValueError(f"{side} F{f[~good][0]}: degenerate observed pinch axes")
        y, z = y/ylen[:,None], z/zlen[:,None]
        source = np.stack((np.cross(y,z),y,z),axis=-1)
        relative = source.transpose(0,2,1) @ pads[:,:3,:3]
        angle = np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)))
        distance = np.linalg.norm(tips-pads[:,:3,3],axis=1)*1000
        stats = {"observed": len(f)}
        result["by_side"][side] = stats
        for name, values, p95_limit, peak_limit in (("position_mm",distance,P95_MM,PEAK_MM),("orientation_deg",angle,P95_DEG,PEAK_DEG)):
            p95 = float(np.quantile(values,.95)); worst = np.argmax(values)
            stats[name] = dict(p95=p95, maximum=float(values[worst]), worst_frame=int(f[worst]))
            if p95 > p95_limit or values[worst] > peak_limit:
                limit = p95_limit if p95 > p95_limit else peak_limit
                first = np.flatnonzero(values > limit)[0]
                problems.append(f"{side} {name} F{f[first]}: {values[first]:.2f}; P95 {p95:.2f}, worst F{f[worst]} {values[worst]:.2f}")
    if not any(s["observed"] for s in result["by_side"].values()):
        raise ValueError("no observed registered hand to compare against Stage 0")
    if problems:
        raise ValueError("check source/world/tool mapping: " + " | ".join(problems))


def check_windows(h, windows):
    frames = h["source_frames"]
    confirmed = h["valid"] & h["contact_valid"] & h["contact_candidate"]
    audited = []
    for window in windows:
        name, side = window["window_id"], window["hand_side"]
        if side not in SIDES:
            raise ValueError(f"{name}: invalid hand side {side}")
        anchors = np.asarray(window["contact_evidence_frames"])
        ordered(anchors)
        supported = frames[confirmed[:,SIDES.index(side)]]
        missing = anchors[~np.isin(anchors,supported)]
        if len(missing):
            raise ValueError(f"{name} {side} F{missing[0]}: contact anchor lacks same-side hand and contact evidence")
        audited.append(dict(window_id=name, hand_side=side, object_id=window["object_id"], anchors=anchors.tolist()))
    return audited


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stage", choices=["contacts","observation","registration","stage0","windows"], required=True)
    ap.add_argument("--reference", type=Path, help="Independent same-video 3D hand labels in camera metres")
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--windows", type=Path)
    ap.add_argument("--report-dir", type=Path)
    ap.add_argument("--hand-source", choices=["egofound3r","vidihand2"], default="vidihand2")
    a = ap.parse_args()
    out = a.report_dir or a.run/".pipeline"/"hand_checks"
    out.mkdir(parents=True,exist_ok=True)
    result = dict(stage=a.stage, status="failed", first_failed_stage="contacts")
    try:
        import torch
        ef_path = a.run/"ef3r/inference_output.pt"
        ef = torch.load(ef_path, map_location="cpu", weights_only=True)
        digest = verify_source_video(a.video, ef, ef_path, require_digest=True)
        result["video_sha256"] = digest
        frames = np.asarray(ef["source_frame_indices"])
        ordered(frames)
        logits = ef["joint_contact_logits"].float().numpy()
        valid = np.asarray(ef["hand_metric_valid_full"], bool)
        if logits.shape != (len(frames),2,21) or valid.shape != (len(frames),2):
            raise ValueError("EgoFound3R hand/contact layout")
        valid = valid & np.isfinite(logits).all(-1)
        contact = dict(contact_logits=logits,contact_valid=valid,contact_candidate=valid & (logits>=0).any(-1))
        times = np.asarray(ef["timestamps_sec"])
        if times.shape != frames.shape or not np.isfinite(times).all() or np.any(times[1:] <= times[:-1]):
            raise ValueError("invalid contact timeline")
        result["contacts"] = dict(frames=len(frames), valid_by_side=valid.sum(0).tolist(),
                                  candidates_by_side=contact["contact_candidate"].sum(0).tolist())
        obs = None
        if a.hand_source == "vidihand2" and a.stage != "contacts":
            result["first_failed_stage"] = "observation"
            src = a.run/"vidihand2"
            with np.load(src/"hand_observations.npz",allow_pickle=False) as h, np.load(src/"prediction.npz",allow_pickle=False) as raw:
                obs = dict(h)
                result["observation"] = check_observations(obs, digest, raw)
                equal(obs["source_frames"], frames, "EgoFound3R frames")
                equal(obs["timestamps_s"], np.asarray(ef["timestamps_sec"]), "EgoFound3R timestamps", frames)
                import cv2
                cap = cv2.VideoCapture(str(a.video))
                try:
                    width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if count > 0 and int(frames[-1]) >= count:
                        raise ValueError(f"source F{frames[-1]} is outside the decoded video frame count {count}")
                finally:
                    cap.release()
                if min(width,height) <= 0:
                    raise ValueError("cannot read source image dimensions")
                K, _ = camera_intrinsics(ef, frames, height, width)
                equal(obs["K"], K, "same-source camera intrinsics", frames)
                for key,value in contact.items():
                    equal(obs[key], value, key, frames)
        if a.stage != "contacts":
            result["first_failed_stage"] = "observation"
            hand_geometry = obs if obs is not None else dict(source_frames=frames, timestamps_s=times,
                valid=ef["hand_metric_valid_full"].bool().numpy(), joints_camera_m=ef["hand_joint_xyz_metric_full"].float().numpy())
            result["hand_motion"] = check_hand_motion(hand_geometry)
            if a.reference is not None:
                with np.load(a.reference, allow_pickle=False) as ref:
                    check_reference(hand_geometry, ref, digest, result)
            else:
                result["reference"] = {"status": "not_supplied"}
        if a.stage in ("registration","stage0","windows"):
            result["first_failed_stage"] = "registration"
            result["registration"] = check_registration(a.run, obs, ef, contact, digest)
        if a.stage in ("stage0","windows"):
            result["first_failed_stage"] = "stage0"
            trace_path = a.trace or a.run/"stage0/stage0_trace.npz"
            with np.load(a.run/"registration/registered_hands.npz",allow_pickle=False) as h, np.load(trace_path,allow_pickle=False) as t:
                if "source_video_sha256" in t:
                    equal(t["source_video_sha256"],digest,"Stage 0 source video")
                elif a.windows and a.windows.is_file():
                    receipt = json.loads(a.windows.read_text())
                    equal(receipt["source_video_sha256"],digest,"Stage 0 window source video")
                    equal(receipt["stage0_sha256"],sha256_file(trace_path),"legacy Stage 0 trace SHA")
                else:
                    raise ValueError("Stage 0 source identity missing; provide a bound window receipt for historical traces")
                check_stage0(h,t,digest,result)
                if a.stage == "windows":
                    result["first_failed_stage"] = "windows"
                    if a.windows is None:
                        raise ValueError("missing contact-window manifest")
                    windows = json.loads(a.windows.read_text())
                    equal(windows["stage0_sha256"],sha256_file(trace_path),"window Stage 0 SHA")
                    equal(windows["source_video_sha256"], digest, "window source video")
                    result["windows"] = check_windows(h,windows["windows"])
        result["status"] = "passed"
        result["first_failed_stage"] = None
    except FileNotFoundError as exc:
        result["status"] = "blocked"
        path = Path(exc.filename) if exc.filename else None
        result["reason"] = f"missing input: {path.relative_to(a.run) if path and path.is_relative_to(a.run) else path}"
    except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, RuntimeError, ImportError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    (out/(a.stage+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False))
    return {"passed": 0, "failed": 1, "blocked": 3}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
