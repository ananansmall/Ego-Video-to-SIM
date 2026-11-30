"""Shared pair-construction primitives fixed by the round2 divergence forensics.

Two defect classes fixed here (divergence-456 / divergence-ep4):

1. Hand dense tracks (build_paired_scene bridge).  The sample bridge
   interpolated hand joints in the *object local frame* between AGILE anchors
   (`build_paired_scene.py:141-146`), so every inter-frame hand position swung
   with the (possibly drifted) object anchors — measured as W10Hz thumb
   p95 115 px vs ≤62 px at anchors.  `dense_hand_world` interpolates the hand
   in the *camera frame* and composes with the interpolated camera pose, so
   the hand track depends only on hand observations.

2. ep4-style pad/object tracks (build_source_pair).  The sample builder
   * composed carry orientation as a pure relative wrist rotation
     (`Rotation.from_rotvec(angle)`), missing the grasp base orientation — a
     constant ~168° rotation error against the retarget pad
     (`build_source_pair.py:63-64`);
   * used the identity matrix as the prepick/approach orientation;
   * set `T_world_object = pad @ solve(hold0, init)`, letting the object fully
     ride the pad anchor, so the EF3R amplified wrist displacement (~5x the
     flask's real dz) elevated the carried object by 0.36-0.46 m
     (`build_source_pair.py:81-83`);
   * the pad therefore sat at a fixed ~0.37 m anchor from the wrist instead of
     the calibrated wrist tool offset used by the retarget track.

`fixed_pad_object_track` composes the grasp base orientation with the relative
wrist rotation, keeps the observed (corrective) prepick approach, and anchors
the carried pad and object to the observed object trajectory (mask+depth
back-projection at RAS depth keyframes, interpolated between observed
anchors) through the pick-time object-relative grasp pose; the wrist
observation drives orientation only.
"""
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp


# ---------------------------------------------------------------------------
# 1. dense hand tracks in the camera frame (456 bridge fix)
# ---------------------------------------------------------------------------

def interp_frames(frames, values, timeline):
    values = np.asarray(values)
    flat = values.reshape(len(frames), -1)
    out = np.stack([np.interp(timeline, frames, col) for col in flat.T], 1)
    return out.reshape(len(timeline), *values.shape[1:])


def rotation_interp(frames, values, timeline):
    return Slerp(np.asarray(frames, int), Rotation.from_matrix(values))(timeline).as_matrix()


def dense_hand_world(source_frames, joints_cam, R_wc_map, C_wc_map, map_frames, timeline):
    """Hand joints (camera frame, metric) -> world-frame dense track.

    Interpolates the hand *in the camera frame* between AGILE anchors and
    composes each frame with the interpolated camera-to-world pose from the
    RAS map frames.  Unlike the object-local interpolation it replaces, the
    result does not depend on any object anchor.
    """
    jcam_dense = interp_frames(source_frames, joints_cam, timeline)
    R_dense = rotation_interp(map_frames, R_wc_map, timeline)
    C_dense = interp_frames(map_frames, C_wc_map, timeline)
    return np.einsum('fij,fkj->fki', R_dense, jcam_dense) + C_dense[:, None, :]


# ---------------------------------------------------------------------------
# 2. ep4-style pad/object tracks (tool offset / orientation / object anchor)
# ---------------------------------------------------------------------------

def smooth_wrist_track(valid_ids, known_pad, timeline):
    """Retarget pad track: linear interp + savgol(11,2) on positions, SO(3)
    Slerp clipped to the observed span on rotations.

    Same smoothing as the sample builder (`build_source_pair.py:17-20`) so the
    frozen retarget track stays reproducible from the observations.
    """
    raw_p = np.column_stack([np.interp(timeline, valid_ids, known_pad[:, k, 3]) for k in range(3)])
    raw_p = savgol_filter(raw_p, 11, 2, axis=0)
    raw_R = Slerp(valid_ids, Rotation.from_matrix(known_pad[:, :3, :3]))(
        np.clip(timeline, valid_ids[0], valid_ids[-1]))
    return raw_p, raw_R


def ramp(x):
    z = np.clip(x, 0., 1.)
    return z*z*(3-2*z)


def fixed_pad_object_track(frame, tt, pick, release, pick_t, drop_t,
                           raw_p, raw_R, hold0, lower, init, land,
                           observed_centroid_track, mesh_centroid_local):
    """Pad + object world tracks with the grasp-base orientation fix.

    Parameters mirror `build_source_pair.poses()`:
      frame/tt     source frames and their seconds
      pick/release indices of the observed pick and release anchors
      pick_t/drop_t their times in seconds
      raw_p/raw_R  smoothed retarget pad track (position + rotation)
      hold0/lower  pick-time and release-time pad anchors (4x4; support pose
                   raised to the grasp height)
      init/land    object poses at the pick support and release anchor (4x4)
      observed_centroid_track  (n,3) observed object visible-surface centroid
                   in world per frame (mask+depth back-projection), NaN where
                   unobserved
      mesh_centroid_local      mesh centroid in the object frame (3,)

    Returns (pad, obj) as (n,4,4) arrays.
    """
    n = len(frame)
    pad = np.repeat(np.eye(4)[None], n, axis=0)
    obj = np.repeat(np.eye(4)[None], n, axis=0)
    relative = (raw_R*raw_R[pick].inv()).as_rotvec()
    angle = savgol_filter(relative, 13, 2, axis=0)
    angle -= angle[pick]
    base = raw_R[pick].as_matrix()          # FIX: grasp base orientation
    # Grasp-relative pose built from the ACTUAL pick-time pad pose (hold0
    # position with the grasp base orientation), so the object pose at the
    # pick anchor reproduces `init` exactly while the pad carries `base`.
    pad_pick = hold0.copy()
    pad_pick[:3, :3] = base
    t_po = np.linalg.solve(pad_pick, init)  # pad -> object at the pick anchor
    R_po, t_po_p = t_po[:3, :3], t_po[:3, 3]
    mesh_c = np.asarray(mesh_centroid_local, float)

    # ---- pad rotation per frame (independent of the object track) ----
    # angle[i] is the WORLD-frame wrist rotation relative to the pick anchor
    # (R_i R_pick^-1 as rotvec), so it composes on the LEFT of the grasp base:
    # pad_R = Rot(angle) @ base reproduces the retarget orientation R_i exactly
    # (up to savgol), whereas base @ Rot(angle) would apply the delta in the
    # pad-local frame and leave a constant ~base-angle error (the measured
    # ~168 deg bias of the sample pair).
    pad_R = np.repeat(np.eye(3)[None], n, axis=0)
    for i, t in enumerate(tt):
        if t <= pick_t:
            pad_R[i] = base                              # FIX: not identity
        elif t <= pick_t+.18:
            pad_R[i] = Rotation.from_rotvec(ramp((t-pick_t)/.18)*angle[i]).as_matrix() @ base
        else:
            u = ramp((t-(drop_t-.7))/.6)
            pad_R[i] = Rotation.from_rotvec((1-u)*angle[i]).as_matrix() @ base
    obj_R = pad_R @ R_po                                 # grasp-locked rotation
    # The object keeps its placed orientation until the grasp takes over and
    # returns to the observed release pose from the release anchor on.
    release_idx = int(release)
    pre_grasp = np.array([t <= pick_t+.18 for t in tt])
    obj_R[pre_grasp] = init[:3, :3]
    post = np.arange(release_idx, n)
    blend_r = np.clip((tt[post]-(drop_t-.7))/.6, 0., 1.)
    for k, i in enumerate(post):
        w = blend_r[k]*blend_r[k]*(3-2*blend_r[k])
        delta = Rotation.from_matrix(obj_R[i].T @ land[:3, :3]).as_rotvec()
        obj_R[i] = obj_R[i] @ Rotation.from_rotvec(w*delta).as_matrix()

    # ---- object world position: observed anchors interpolated, ends pinned ----
    centroid = np.asarray(observed_centroid_track, float)
    obs = np.isfinite(centroid).all(1)
    # observed anchors map the visible-surface centroid onto the object origin
    # through the grasp-locked rotation (only meaningful after the pick).
    obs_anchor = np.flatnonzero(obs & (frame > frame[pick]) & (frame < frame[release]))
    anchor_i = [0, pick] + obs_anchor.tolist() + [release, n-1]
    anchor_p = [init[:3, 3], init[:3, 3]] \
        + [centroid[k] - obj_R[k] @ mesh_c for k in obs_anchor] \
        + [land[:3, 3], land[:3, 3]]
    anchor_i = np.asarray(anchor_i)
    anchor_p = np.asarray(anchor_p, float)
    keep = np.ones(len(anchor_i), bool)
    keep[1:] = anchor_i[1:] > anchor_i[:-1]              # np.interp needs rising x
    anchor_i, anchor_p = anchor_i[keep], anchor_p[keep]
    obj_track = np.column_stack([np.interp(np.arange(n), anchor_i, anchor_p[:, k])
                                 for k in range(3)])

    for i, t in enumerate(tt):
        pad[i, :3, :3] = pad_R[i]
        if t <= pick_t:
            u = ramp(t/max(.01, pick_t))
            pad[i, :3, 3] = hold0[:3, 3] + (1-u)*np.array([-.085, 0., .033])
        elif t <= pick_t+.18:
            u = ramp((t-pick_t)/.18)
            free = hold0[:3, 3] + raw_p[i] - raw_p[pick]
            pad[i, :3, 3] = (1-u)*hold0[:3, 3] + u*free
        else:
            # FIX: contact-anchored carry - the pad rides the observed object
            # through the pick-time grasp-relative pose, not the wrist ride.
            pos_i = obj_track[i] - pad_R[i] @ t_po_p
            u = ramp((t-(drop_t-.7))/.6)
            if u > 0:
                pos_i = (1-u)*pos_i + u*lower[:3, 3]
            if t >= drop_t+.12:
                v = ramp((t-drop_t+.0-.12)/.26)
                pos_i = lower[:3, 3] + v*np.array([-.065, 0., .025])
            pad[i, :3, 3] = pos_i
        obj[i, :3, :3] = obj_R[i]
        obj[i, :3, 3] = obj_track[i]
    return pad, obj
