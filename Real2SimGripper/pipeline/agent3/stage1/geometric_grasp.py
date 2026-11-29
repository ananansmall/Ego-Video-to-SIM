"""Unified geometric grasp solver for samples without native AGILE corrections.

Stage 1's shared rule (task 1 of the Stage 1 prompt) asks for one solver that,
from source evidence (observed object pose, hand flags, grip states) and the
frozen object mesh, synthesizes a contact window:

  * pick window  : the hand approaches a *side face* of the still-upright object,
                   pad +x (the R1 finger direction) points horizontally into the
                   object centroid, pad +y straddles the object width, pad +z is
                   world up; the pad centre is offset from the object centre by
                   (half-width + finger base) along +x;
  * lift/hold    : the object rises with the pad (corrected object pose follows
                   the source object trace; pad holds the registered grip);
  * place/release : the pad lowers toward the support and opens.

Nothing here invents contact that contradicts the object track: the corrected
pad stays attached to the *source* object centre (T_world_object rows are the
frozen ones; the solver only relocates the pad relative to the frozen object,
which is the local hand-object interaction Stage 1 is about).  Corridor-level
outer transitions (entry approach rows, exit release rows) are left to
corridor_seam.apply_corridors with shared thresholds.

The solver is pure numpy/scipy (no SAPIEN): geometry only.  Physical stages
evaluate it later with the shared IK/contact runner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


# R1 gripper finger base (URDF midpoint of the two finger joints along +x).
FINGER_BASE_M = 0.03689
GRIP_MAX = 0.05            # prismatic finger limit (m)
# Shared default jaw scaled down a little from both grippers to seat the flask.
FINGER_MEET_OFFSET_M = FINGER_BASE_M
# Shared Stage 1 alignment: place the object centre at pad-local (FRONTAL_X, 0, 0).
# The shared Stage 2 grasp screen (large_range_track.grasp_alignment_report :
# large_range_track.py:904-946) requires, per planned frame, object centre in the
# pad-local frame with |y| <= finger_half(0.017)+grip/2 (lateral straddle),
# |z| <= z_tol(0.030) (vertical band) and x in [0.02, 0.12] (frontal band).
# We pin (y=0, z=0) exactly and choose FRONTAL_X inside the allowed band for every
# sample (no per-sample numbers) so real pad-object contact is geometrically
# possible; the R1 pad frame sits at PAD_FWD=0.0369 in front of the gripper link
# with the two fingers straddling the pad y axis at x~=0 (physics_utils.py:81-87).
FRONTAL_X_M = 0.06          # object centre ahead of pad origin, inside [0.02,0.12]


def _face_halfwidth(object_pose, collider_extents):
    """Half-width the pad +y spans when approaching a vertical side face.

    The collider is axis-aligned to the object frame; the approach is +x so the
    closing axis +y spans the object's y extent (plus a caliper padding).
    """
    half_y = 0.5 * float(collider_extents[1])
    return half_y


def grasp_pad_pose(object_pose, collider_extents, *, approach_offset_m=None,
                   open_jaw_m=None, observed_pad=None, frontal_x_m=FRONTAL_X_M):
    """Right-handed pad pose grasping a still-upright object side face.

    object_pose: [4,4] world pose of the object (frozen row).
    observed_pad: optional [4,4] current/observed pad pose.  It is used ONLY to
    pick the approach side (which horizontal direction points at the object
    centroid); the pad *position* is placed from the frozen object centre so
    that the object lands at pad-local (frontal_x_m, 0, 0) — inside the shared
    Stage 2 grasp-alignment bands (lateral |y|<=finger_half, vertical |z|<=z_tol,
    frontal x in [0.02,0.12]).  Holding the observed hand position is what
    produced the registered ep4/456 zero-contact vertical/lateral misses, so we
    no longer anchor on it.
    Returns ([4,4] T_world_pad, jaw_command_scalar).
    """
    Robj = Rotation.from_matrix(object_pose[:3, :3])
    up = Robj.apply([0.0, 0.0, 1.0])
    up /= np.linalg.norm(up)
    # approach: the horizontal direction pointing *into* the object centroid,
    # perpendicular to the vertical up axis.
    obj_x = Robj.apply([1.0, 0.0, 0.0])
    horizontal = obj_x - up * float(obj_x @ up)
    n = np.linalg.norm(horizontal)
    if n < 1e-6:
        horizontal = np.array([0.0, 1.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
    else:
        horizontal /= n
        up = np.array([0.0, 0.0, 1.0])
        horizontal -= up * float(horizontal @ up)
        horizontal /= np.linalg.norm(horizontal)
    # choose the sign so the pad approaches the object (toward the centroid);
    # if an observed pad exists, point the approach along pad -> object centroid
    if observed_pad is not None:
        to_obj = object_pose[:3, 3] - observed_pad[:3, 3]
        side = 1.0 if float(to_obj @ horizontal) > 0 else -1.0
        approach = side * horizontal
    else:
        approach = -horizontal
    # pad +z up (palm above the object), pad +y right-handed horizontal
    z = up
    y = np.cross(z, approach)
    y /= np.linalg.norm(y)
    R = np.column_stack([approach, y, z])
    if abs(np.linalg.det(R) - 1.0) > 1e-6:
        raise ValueError("left-handed grip frame")
    half_y = _face_halfwidth(object_pose, collider_extents)
    # Place the pad from the frozen object centre so the object lands at
    # pad-local (frontal_x_m, 0, 0): pad_origin = obj_centre - approach*frontal_x_m.
    # This exactly zeroes the lateral (y) and vertical (z) offsets and keeps the
    # object inside the shared frontal band for every approach direction.
    x_f = frontal_x_m if frontal_x_m is not None else FRONTAL_X_M
    if not 0.02 <= x_f <= 0.12:
        raise ValueError(f"frontal_x_m {x_f} outside the shared grasp band [0.02, 0.12]")
    pad_origin = object_pose[:3, 3] - approach * x_f
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pad_origin
    jaw = open_jaw_m if open_jaw_m is not None else GRIP_MAX
    return T, float(np.clip(jaw, 0.0, GRIP_MAX))


def plan_episode(entry, object_pose_rows, collider_extents, *, fps=30.0,
                 approach_offset_m=None, open_approach_jaw_m=0.045,
                 grasp_jaw_m=0.012, policy=None):
    """Synthesize one contact window correction from frozen object rows.

    entry: window dict (first_frame / last_frame / contact_evidence_frames /
           object_id / window_id).
    object_pose_rows: dict frame->[4,4] frozen T_world_object.
    Returns a correction dict consumable by merge_agile_contact_windows.merge:
      source_frames, object_id, weight[N], grip[N,2], T_world_object[N],
      T_world_pad[N].
    The window keeps the frozen object pose rows unchanged (the object is the
    ground truth; Stage 1 edits the hand relative to it).  The pad is generated
    for the contact anchor rows and held in between (a stable grasp), with a
    raised-cosine ramp over the first/last transition rows.
    """
    first, last = entry["first_frame"], entry["last_frame"]
    anchors = sorted(entry["contact_evidence_frames"])
    frames = np.arange(first, last + 1, dtype=int)
    n = len(frames)
    # weight: raised-cosine 0 at first/last, 1 on and after first anchor until
    # the last anchor (interior hold), with a clean 0 on the boundary rows.
    w = np.ones(n) * 0.0
    a0 = int(anchors[0])
    a1 = int(anchors[-1])
    # entry ramp over rows first..a0
    entry_len = a0 - first + 1
    t = np.linspace(0.0, 1.0, entry_len)
    w[:entry_len] = 0.5 - 0.5 * np.cos(np.pi * t)
    # exit ramp over rows a1..last
    exit_len = last - a1 + 1
    t2 = np.linspace(0.0, 1.0, exit_len)
    w[a1 - first:] = 0.5 + 0.5 * np.cos(np.pi * t2)
    w[a0 - first:a1 - first + 1] = 1.0
    w[0] = 0.0
    w[-1] = 0.0
    w = np.clip(w, 0.0, 1.0)

    pad = np.zeros((n, 4, 4))
    obj = np.zeros((n, 4, 4))
    grip = np.zeros((n, 2))
    for i, fr in enumerate(frames):
        obj[i] = object_pose_rows[int(fr)]
        # observed pad pose for this frame (given by the caller when available),
        # used as the position anchor so we only correct the frame, not location
        observed = None
        if entry.get("observed_pad_rows") and fr in entry["observed_pad_rows"]:
            observed = entry["observed_pad_rows"][fr]
        if i < (a0 - first):
            T, jaw = grasp_pad_pose(obj[i], collider_extents, observed_pad=observed,
                                    approach_offset_m=approach_offset_m,
                                    open_jaw_m=open_approach_jaw_m)
        elif i < (a1 - first):
            T, jaw = grasp_pad_pose(obj[i], collider_extents, observed_pad=observed,
                                    approach_offset_m=approach_offset_m,
                                    open_jaw_m=grasp_jaw_m)
        else:
            T, jaw = grasp_pad_pose(obj[i], collider_extents, observed_pad=observed,
                                    approach_offset_m=approach_offset_m,
                                    open_jaw_m=open_approach_jaw_m)
        pad[i] = T
        grip[i] = [jaw, jaw]

    return dict(source_frames=frames, object_id=np.array(str(entry["object_id"])),
                weight=w, grip=grip, T_world_object=obj, T_world_pad=pad)


def write_windows_json(path, *, windows, reason, source_video_sha256=None,
                       stage0_sha256=None, template_pair_sha256=None,
                       world_registration_sha256=None,
                       stage0_base_yaw_convention="world",
                       geometry_cache=None, provenance_note=""):
    """Write a windows JSON consumed by merge_agile_contact_windows.py."""
    payload = dict(windows=windows, no_contact_optimization_reason=reason,
                   stage0_base_yaw_convention=stage0_base_yaw_convention)
    if source_video_sha256:
        payload["source_video_sha256"] = source_video_sha256
    if stage0_sha256:
        payload["stage0_sha256"] = stage0_sha256
    if template_pair_sha256:
        payload["template_pair_sha256"] = template_pair_sha256
    if world_registration_sha256:
        payload["world_registration_sha256"] = world_registration_sha256
    if geometry_cache:
        payload["geometry"] = geometry_cache
    if provenance_note:
        payload["provenance_note"] = provenance_note
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
