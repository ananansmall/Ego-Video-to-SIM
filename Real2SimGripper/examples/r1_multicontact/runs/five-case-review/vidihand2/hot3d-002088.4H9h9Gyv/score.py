from pathlib import Path
import csv, hashlib, json
import numpy as np

FC = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/five-case-review")
RUN = FC / "vidihand2/hot3d-002088.4H9h9Gyv"
CLIP = FC / "round3/hot3d"
PRED = RUN / "prediction.npz"
CONTACT = FC / "vidihand2/ef3r-contact-002088.wEDPwWKE/contact_candidates.npz"

def stats(x, mask):
    v = np.asarray(x, float)[np.asarray(mask, bool)]
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0, mean=None, median=None, p95=None, max=None)
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                p95=float(np.quantile(v, .95)), max=float(v.max()))

def project(K, points):
    h = np.einsum("fij,fsnj->fsni", K, points)
    uv = h[..., :2] / h[..., 2, None]
    good = np.isfinite(uv).all(-1) & (h[..., 2] > 0)
    return uv, good

def transform(T, points):
    return np.einsum("fij,fsnj->fsni", T[:, :3, :3], points) + T[:, None, None, :3, 3]

cal = np.load(CLIP / "calibration_gt.npz")
identity = json.loads((CLIP / "source_identity.json").read_text())
source = np.asarray(cal["src_frames"], np.int64)
assert np.array_equal(source, np.arange(150))
assert np.array_equal(cal["source_timestamp_ns"].shape, (150,))
order = np.asarray(identity["ordered_mano_raw_indices"], np.int64)
assert sorted(order.tolist()) == list(range(21))
video = CLIP / "002088_rgb_rectified.mp4"
video_sha = hashlib.sha256(video.read_bytes()).hexdigest()
assert video_sha == identity["video_sha256"]

with np.load(PRED) as d:
    assert {"source_frame_ids", "joints3d", "valid"} <= set(d.files)
    ids = np.asarray(d["source_frame_ids"], np.int64)
    v2_raw = np.asarray(d["joints3d"], np.float64)
    v2_valid = np.asarray(d["valid"], bool)
assert np.array_equal(ids, source), "prediction source-frame IDs differ from the annotated clip"
assert v2_raw.shape == (150, 2, 21, 3) and v2_valid.shape == (150, 2)
assert np.isfinite(v2_raw[v2_valid]).all()
v2 = v2_raw[:, :, order]

ef = np.asarray(np.load(CLIP / "ef3r/hands/joint_xyz_cam.npy"), np.float64)
ef_valid = np.asarray(np.load(CLIP / "ef3r/hands/valid.npy"), bool)
assert ef.shape == v2.shape and ef_valid.shape == v2_valid.shape
assert np.isfinite(ef[ef_valid]).all()

K = np.asarray(cal["K"], np.float64)
c2w = np.asarray(cal["upright_cam_to_world"], np.float64)
gt_world = np.asarray(cal["gt_world"], np.float64)
gt_vis = np.asarray(cal["gt_visibility"], np.float64)
assert K.shape == (150, 3, 3) and c2w.shape == (150, 4, 4)
assert gt_world.shape == (150, 2, 21, 3) and gt_vis.shape == (150, 2)
w2c = np.linalg.inv(c2w)
gt = transform(w2c, gt_world)
np.testing.assert_allclose(transform(c2w, gt), gt_world, rtol=1e-6, atol=1e-6)

uv_gt, projectable = project(K, gt)
in_view = projectable & (uv_gt[..., 0] >= 0) & (uv_gt[..., 0] < 512) & (uv_gt[..., 1] >= 0) & (uv_gt[..., 1] < 512)
visible_hand = (gt_vis > 0) & in_view.any(-1)
common = visible_hand & v2_valid & ef_valid
joint_support = np.broadcast_to(common[..., None], in_view.shape).copy()
wrist_support = common

v2_err = np.linalg.norm(v2 - gt, axis=-1)
ef_err = np.linalg.norm(ef - gt, axis=-1)
v2_rel = np.linalg.norm((v2 - v2[:, :, :1]) - (gt - gt[:, :, :1]), axis=-1)
ef_rel = np.linalg.norm((ef - ef[:, :, :1]) - (gt - gt[:, :, :1]), axis=-1)
uv_v2, v2_projectable = project(K, v2)
uv_ef, ef_projectable = project(K, ef)
v2_px = np.linalg.norm(uv_v2 - uv_gt, axis=-1)
ef_px = np.linalg.norm(uv_ef - uv_gt, axis=-1)
reprojection_support = common[..., None] & in_view & v2_projectable & ef_projectable

v2_frame_mpjpe = v2_err.mean(-1)
ef_frame_mpjpe = ef_err.mean(-1)
v2_frame_rel = v2_rel.mean(-1)
ef_frame_rel = ef_rel.mean(-1)
reprojection_support = in_view & v2_projectable & ef_projectable
reprojection_count = reprojection_support.sum(-1)
v2_frame_px = np.divide(np.where(reprojection_support, v2_px, 0).sum(-1), reprojection_count,
                         out=np.full((150, 2), np.nan), where=reprojection_count > 0)
ef_frame_px = np.divide(np.where(reprojection_support, ef_px, 0).sum(-1), reprojection_count,
                         out=np.full((150, 2), np.nan), where=reprojection_count > 0)
v2_wrist = v2_err[:, :, 0]
ef_wrist = ef_err[:, :, 0]

def metric_summary(mask):
    jm = joint_support & mask[..., None]
    wm = wrist_support & mask
    return dict(
        frames=int(mask.sum()),
        annotated_joint_observations=int(jm.sum()),
        in_view_gt_joint_observations=int((in_view & mask[..., None]).sum()),
        wrist_observations=int(wm.sum()),
        vidihand2=dict(
            mpjpe21_frame_mean_mm=stats(v2_frame_mpjpe * 1000, mask),
            wrist_mm=stats(v2_wrist * 1000, wm),
            root_relative_mpjpe21_frame_mean_mm=stats(v2_frame_rel * 1000, mask),
            reprojection21_frame_mean_px=stats(v2_frame_px, mask),
            per_annotated_joint_error_mm=stats(v2_err * 1000, jm)),
        egofound3r=dict(
            mpjpe21_frame_mean_mm=stats(ef_frame_mpjpe * 1000, mask),
            wrist_mm=stats(ef_wrist * 1000, wm),
            root_relative_mpjpe21_frame_mean_mm=stats(ef_frame_rel * 1000, mask),
            reprojection21_frame_mean_px=stats(ef_frame_px, mask),
            per_annotated_joint_error_mm=stats(ef_err * 1000, jm)),
        paired_delta_vidihand2_minus_ef3r=dict(
            mpjpe21_frame_mean_mm=stats((v2_frame_mpjpe - ef_frame_mpjpe) * 1000, mask),
            wrist_mm=stats((v2_wrist - ef_wrist) * 1000, wm),
            root_relative_mpjpe21_frame_mean_mm=stats((v2_frame_rel - ef_frame_rel) * 1000, mask),
            reprojection21_frame_mean_px=stats(v2_frame_px - ef_frame_px, mask)))

sides = {}
for s, side in enumerate(("left", "right")):
    obs = visible_hand[:, s]
    cm = common[:, s]
    sides[side] = dict(
        coverage=dict(gt_visible_frames=int(obs.sum()), ef3r_valid_of_visible=int((obs & ef_valid[:, s]).sum()),
                      vidihand2_valid_of_visible=int((obs & v2_valid[:, s]).sum()),
                      both_valid_visible_frames=int(cm.sum()),
                      ef3r_valid_all=int(ef_valid[:, s].sum()), vidihand2_valid_all=int(v2_valid[:, s].sum()),
                      lost_when_ef3r_invalid=int((obs & ~ef_valid[:, s]).sum()),
                      lost_when_vidihand2_invalid=int((obs & ~v2_valid[:, s]).sum())),
        common_support_metrics=metric_summary(cm[:, None] if False else np.eye(2, dtype=bool)[s][None, :] & cm[:, None]))

# Pooled side/frame summary.
pooled_mask = common
pooled = metric_summary(pooled_mask)

ct = np.load(CONTACT)
contact_src = np.asarray(ct["source_frames"], np.int64)
contact_ts = np.asarray(ct["source_timestamp_ns"], np.int64)
contact_valid = np.asarray(ct["valid"], bool)
contact_prob = np.asarray(ct["joint_contact_probability"], np.float64)
candidate = np.asarray(ct["candidate"], bool)
assert np.array_equal(contact_src, source)
assert np.array_equal(contact_ts, cal["source_timestamp_ns"])
assert contact_prob.shape == (150, 2, 21) and candidate.shape == contact_valid.shape == (150, 2)
candidate_score = np.nanmax(contact_prob, axis=-1)
candidate_recomputed = contact_valid & (candidate_score >= .5)
threshold_matches = bool(np.array_equal(candidate, candidate_recomputed))
candidate_rows = []
for f, s in np.argwhere(candidate):
    shared = bool(common[f, s])
    candidate_rows.append(dict(source_frame=int(source[f]), source_timestamp_ns=int(contact_ts[f]),
        side=("left", "right")[s], max_joint_contact_probability=float(candidate_score[f, s]),
        contact_valid=bool(contact_valid[f, s]), gt_visible_hand=bool(visible_hand[f, s]),
        ef3r_valid=bool(ef_valid[f, s]), vidihand2_valid=bool(v2_valid[f, s]),
        common_visible_both_valid=shared, in_view_gt_joints=int(in_view[f, s].sum()),
        ef3r_mpjpe21_mm=float(ef_frame_mpjpe[f, s] * 1000) if shared else None,
        vidihand2_mpjpe21_mm=float(v2_frame_mpjpe[f, s] * 1000) if shared else None,
        ef3r_wrist_mm=float(ef_wrist[f, s] * 1000) if shared and in_view[f, s, 0] else None,
        vidihand2_wrist_mm=float(v2_wrist[f, s] * 1000) if shared and in_view[f, s, 0] else None))
candidate_support = np.zeros_like(common)
candidate_support[candidate] = common[candidate]

def pooled_candidate_summary(mask):
    return metric_summary(mask)

candidate_summary = pooled_candidate_summary(candidate_support)
candidate_side_counts = {side: int(candidate[:, s].sum()) for s, side in enumerate(("left", "right"))}
candidate_side_summary = {}
for s, side in enumerate(("left", "right")):
    side_mask = np.zeros_like(candidate_support)
    side_mask[:, s] = candidate_support[:, s]
    candidate_side_summary[side] = metric_summary(side_mask)

report = dict(
    inputs=dict(run_dir=str(RUN), video=str(video), video_sha256=video_sha,
                calibration=str(CLIP / "calibration_gt.npz"),
                prediction=str(PRED), egofound3r_prediction=str(CLIP / "ef3r/hands/joint_xyz_cam.npy"),
                contact_candidates=str(CONTACT), frames=int(len(source)), source_frame_range=[int(source[0]), int(source[-1])]),
    inference_contract=dict(model="ViDiHand2", checkpoint_dir="/cto_studio/linzhengan/mano_ws/ViDiHand/checkpoints/vidihand_v2",
        mode="autoregressive", decode="clip", resize_short_side_px=480,
        output="raw MANO16+tips, [frame, hand(left/right), joint, xyz], metres, input camera; no pose/scale fitting"),
    alignment=dict(joint_reorder_from_raw_mano_to_gt_openpose=order.tolist(),
        gt_order_provenance="source_identity.json; MANO joint list from utils/mano.py",
        gt_transform="per-frame inverse upright_cam_to_world applied to gt_world",
        no_fit_or_alignment=True, gt_hand_visibility_rule="gt_visibility > 0 and at least one GT joint projects inside 512x512 with positive depth",
        joint_metric_rule="All 21 annotated GT joints on common visible+valid hand-frames; 2D reprojection uses in-view GT joints; predictions are unaligned and unscaled."),
    coverage=dict(
        left=sides["left"]["coverage"], right=sides["right"]["coverage"],
        pooled=dict(gt_visible_frames=int(visible_hand.sum()), ef3r_valid_of_visible=int((visible_hand & ef_valid).sum()),
                    vidihand2_valid_of_visible=int((visible_hand & v2_valid).sum()),
                    both_valid_visible_frames=int(common.sum()),
                    ef3r_valid_all=int(ef_valid.sum()), vidihand2_valid_all=int(v2_valid.sum()),
                    common_visible_annotated_joint_observations=int(joint_support.sum()),
                    common_visible_in_view_joint_observations=int((common[..., None] & in_view).sum()))),
    common_support_metrics=dict(left=sides["left"]["common_support_metrics"],
        right=sides["right"]["common_support_metrics"], pooled=pooled),
    ef3r_contact_candidates=dict(definition="candidate mask from supplied contact artifact; any calibrated joint-contact probability >= 0.5 with contact validity. This is a candidate score, not GT contact or a physics outcome.",
        candidate_count=int(candidate.sum()), candidate_count_by_side=candidate_side_counts,
        max_joint_probability_threshold_0_5_reproduces_mask=threshold_matches,
        candidate_frames=candidate_rows, common_visible_both_valid_candidate_support=int(candidate_support.sum()),
        common_support_metrics_by_side=candidate_side_summary, common_support_metrics=candidate_summary))

(RUN / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
fields = ["source_frame", "source_timestamp_ns", "side", "gt_visibility", "gt_visible_hand", "gt_in_view_joints",
          "ef3r_valid", "vidihand2_valid", "common_visible_both_valid", "ef3r_mpjpe21_mm", "vidihand2_mpjpe21_mm",
          "delta_vidihand2_minus_ef3r_mpjpe21_mm", "ef3r_wrist_mm", "vidihand2_wrist_mm",
          "delta_vidihand2_minus_ef3r_wrist_mm", "ef3r_root_relative_mpjpe21_mm", "vidihand2_root_relative_mpjpe21_mm",
          "ef3r_mean_reprojection_px", "vidihand2_mean_reprojection_px", "contact_candidate", "max_joint_contact_probability"]
with (RUN / "per_frame.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
    for i, fr in enumerate(source):
        for s, side in enumerate(("left", "right")):
            shared = bool(common[i, s])
            row = dict(source_frame=int(fr), source_timestamp_ns=int(cal["source_timestamp_ns"][i]), side=side,
                gt_visibility=float(gt_vis[i, s]), gt_visible_hand=bool(visible_hand[i, s]),
                gt_in_view_joints=int(in_view[i, s].sum()), ef3r_valid=bool(ef_valid[i, s]),
                vidihand2_valid=bool(v2_valid[i, s]), common_visible_both_valid=shared,
                contact_candidate=bool(candidate[i, s]),
                max_joint_contact_probability=float(candidate_score[i, s]))
            if shared:
                row.update(ef3r_mpjpe21_mm=float(ef_frame_mpjpe[i, s] * 1000),
                    vidihand2_mpjpe21_mm=float(v2_frame_mpjpe[i, s] * 1000),
                    delta_vidihand2_minus_ef3r_mpjpe21_mm=float((v2_frame_mpjpe[i, s] - ef_frame_mpjpe[i, s]) * 1000),
                    ef3r_root_relative_mpjpe21_mm=float(ef_frame_rel[i, s] * 1000),
                    vidihand2_root_relative_mpjpe21_mm=float(v2_frame_rel[i, s] * 1000),
                    ef3r_mean_reprojection_px=float(ef_frame_px[i, s]), vidihand2_mean_reprojection_px=float(v2_frame_px[i, s]))
            if shared and in_view[i, s, 0]:
                row.update(ef3r_wrist_mm=float(ef_wrist[i, s] * 1000), vidihand2_wrist_mm=float(v2_wrist[i, s] * 1000),
                    delta_vidihand2_minus_ef3r_wrist_mm=float((v2_wrist[i, s] - ef_wrist[i, s]) * 1000))
            writer.writerow(row)
print(json.dumps(dict(coverage=report["coverage"]["pooled"],
    pooled_common=report["common_support_metrics"]["pooled"],
    per_side={k: v["common_support_metrics"] for k,v in sides.items()},
    contact_candidates=report["ef3r_contact_candidates"]), indent=2, allow_nan=False))
