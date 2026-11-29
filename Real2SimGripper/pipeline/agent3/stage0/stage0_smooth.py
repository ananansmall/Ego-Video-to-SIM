"""First-pass smoothing primitives for the frozen Stage 0 mapping.

Shared policy (frozen in examples/r1_multicontact/runs/five-case-review/
round4/shared_stage0_config.json, one policy for every sample):

- Smoothing touches only observed or newly interpolated hand rows that lie
  outside registered contact windows and outside contact-proximal zones derived
  from a shared pad-to-object distance threshold.
- The window length is set in source seconds and converts to rows with the
  trace's own source-frame step, so sampled timelines get the same seconds.
  Translation and rotation are smoothed separately: per-axis gaussian for
  translation, sign-aligned quaternion gaussian for rotation, both zero-phase
  with the kernel renormalized inside each free run.
- Contact-candidate rows and the two endpoint rows of every free run keep their
  original pose bit-exactly. Taper the smoothing correction near fixed seams.
- Short free-motion gaps may be interpolated from observed endpoints before smoothing.
  Preserve contact rows and mark newly interpolated rows separately from observations.

Retarget artifacts (block 180-degree rotation flips, outlier jumps) are NOT
silently repaired here: scripts/large_range_track.clean_pose_sequence stays the
owner of that behaviour and is deliberately not called in this path, because it
holds frames instead of protecting contact evidence.  Such artifacts surface as
large deltas in the per-frame diff (scripts/stage0_freeze.py) and in the
adjacent-step diagnostics instead of disappearing into a smoothed trajectory.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp

PROTECTION_ORDER = ("registered_window", "derived_contact", "hand_not_observed",
                    "free_run_endpoint")
PROTECTION_CODES = {"free": 0, "registered_window": 1, "derived_contact": 2,
                    "hand_not_observed": 3, "free_run_endpoint": 4}
PROTECTION_NAMES = {v: k for k, v in PROTECTION_CODES.items()}


def rows_per_second(src_frames, video_fps):
    """Rows per source second, honouring sampled timelines (stride > 1)."""
    frames = np.asarray(src_frames)
    steps = np.diff(frames)
    if len(steps) and (steps <= 0).any():
        raise ValueError("src_frames must be strictly increasing")
    step = float(np.median(steps)) if len(steps) else 1.0
    if step <= 0:
        raise ValueError("invalid source frame step")
    return float(video_fps) / step


def gaussian_kernel(window_s, sigma_s, rps):
    """Truncated gaussian kernel over ``window_s`` of source seconds."""
    if window_s <= 0 or sigma_s <= 0:
        raise ValueError("window_s and sigma_s must be positive")
    half = int(round(window_s * 0.5 * rps))
    if half < 1:
        raise ValueError("window_s is shorter than one trace row at this frame rate")
    offsets = np.arange(-half, half + 1, dtype=float)
    weights = np.exp(-0.5 * (offsets / (sigma_s * rps)) ** 2)
    return weights / weights.sum()


def maximal_runs(mask):
    """Maximal contiguous [start, end] row runs where ``mask`` is True."""
    mask = np.asarray(mask, bool)
    runs, start = [], None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _weighted_run(values, kernel, protect_ends):
    """Zero-phase weighted average of one run, kernel renormalized at run edges."""
    half = (len(kernel) - 1) // 2
    length = len(values)
    out = np.empty_like(values)
    for i in range(length):
        lo, hi = max(0, i - half), min(length - 1, i + half)
        weights = kernel[np.arange(lo - i, hi - i + 1) + half]
        out[i] = weights @ values[lo:hi + 1] / weights.sum()
    if protect_ends and half:
        rows = np.arange(length)
        distance = np.minimum(rows, length - 1 - rows)
        # Taper the correction, not the trajectory, into each fixed endpoint.
        blend = np.minimum(distance / half, 1.)[:, None]
        out = values + blend * (out - values)
    return out


def smooth_translation(values, context_mask, kernel, protect_ends=True):
    """Per-axis gaussian smoothing of (n, 3) translations inside free runs."""
    out = np.array(values, float, copy=True)
    for a, b in maximal_runs(context_mask):
        segment = out[a:b + 1]
        smoothed = _weighted_run(segment, kernel, protect_ends)
        if protect_ends:
            if b - a < 2:
                continue  # run is only endpoints: nothing may change
            smoothed[0], smoothed[-1] = segment[0], segment[-1]
        out[a:b + 1] = smoothed
    return out


def smooth_rotation(rotations, context_mask, kernel, protect_ends=True):
    """Sign-aligned quaternion gaussian smoothing of (n, 3, 3) rotations."""
    out = np.array(rotations, float, copy=True)
    for a, b in maximal_runs(context_mask):
        quats = Rotation.from_matrix(out[a:b + 1]).as_quat()
        for i in range(1, len(quats)):  # sign-align within the run for smoothing
            if np.dot(quats[i], quats[i - 1]) < 0:
                quats[i] = -quats[i]
        smoothed = _weighted_run(quats, kernel, protect_ends)
        if protect_ends:
            if b - a < 2:
                continue
            smoothed[0], smoothed[-1] = quats[0], quats[-1]
        smoothed = smoothed / np.linalg.norm(smoothed, axis=1, keepdims=True)
        out[a:b + 1] = Rotation.from_quat(smoothed).as_matrix()
    return out


def pad_object_distance(trace):
    """Pad-centre to object-origin distance per row (metres)."""
    return np.linalg.norm(np.asarray(trace["T_world_pad"])[:, :3, 3]
                          - np.asarray(trace["T_world_object"])[:, :3, 3], axis=1)


def contact_protection(trace, windows, distance_m, guard_s, rps):
    """Rows protected as contact candidates: registered windows plus shared
    pad-object distance zones dilated by ``guard_s`` on both sides.

    ``windows`` is a parsed contact_windows.json (may be None or hold an empty
    window list); frame bounds are mapped onto the trace axis and must exist.
    """
    n = len(trace["src_frames"])
    frames = np.asarray(trace["src_frames"])
    near = pad_object_distance(trace) <= float(distance_m)
    radius = max(0, int(round(float(guard_s) * rps)))
    derived = maximum_filter1d(near.astype(np.uint8), size=2 * radius + 1,
                               mode="nearest").astype(bool) if radius else near.copy()
    registered = np.zeros(n, bool)
    for window in (windows or {}).get("windows", []):
        first, last = int(window["first_frame"]), int(window["last_frame"])
        lo, hi = np.searchsorted(frames, first), np.searchsorted(frames, last)
        if lo >= n or hi >= n or frames[lo] != first or frames[hi] != last:
            raise ValueError(f"window {window.get('window_id')}: frames {first}-{last} "
                             "are not on the frozen trace axis")
        registered[lo:hi + 1] = True
    return registered, derived


def protection_codes(trace, registered, derived, context_mask, endpoints):
    """Per-row protection code (priority order) and readable reason strings."""
    n = len(trace["src_frames"])
    observed = np.asarray(trace["hand_observed"], bool)
    usable = observed | trace.get("stage0_gap_interpolated", False)
    code = np.zeros(n, np.uint8)
    reasons = []
    for i in range(n):
        labels = []
        if registered[i]:
            labels.append("registered_window")
        if derived[i]:
            labels.append("derived_contact")
        if not usable[i]:
            labels.append("hand_not_observed")
        if endpoints[i]:
            labels.append("free_run_endpoint")
        reasons.append("+".join(labels) if labels else "free")
        for label in labels:
            code[i] = max(code[i], PROTECTION_CODES[label])
    return code, reasons


def interpolate_pad_gaps(trace, protected, max_gap_s):
    """Fill bounded free-motion pose gaps from their original source-time endpoints."""
    pad = np.array(trace["T_world_pad"], float, copy=True)
    observed = np.asarray(trace["hand_observed"], bool)
    frames = np.asarray(trace["src_frames"])
    ids = trace.get("object_ids")
    filled = np.zeros(len(frames), dtype=bool)
    for first, last in maximal_runs(~observed):
        left, right = first - 1, last + 1
        if left < 0 or right == len(frames) or protected[left:right + 1].any():
            continue
        if (frames[right] - frames[left]) / float(trace["video_fps"]) > max_gap_s:
            continue
        if ids is not None and np.any(ids[left:right + 1] != ids[left]):
            continue
        rows = slice(first, last + 1)
        fraction = (frames[rows] - frames[left]) / (frames[right] - frames[left])
        pad[rows, :3, 3] = pad[left, :3, 3] + fraction[:, None] * (pad[right, :3, 3] - pad[left, :3, 3])
        rotation = Rotation.from_matrix(pad[[left, right], :3, :3])
        pad[rows, :3, :3] = Slerp([0., 1.], rotation)(fraction).as_matrix()
        filled[rows] = True
    return pad, filled


def free_context_and_endpoints(trace, registered, derived):
    """Rows a free run may smooth (observed or newly interpolated) and the
    endpoint rows of every free run that must keep the original observation."""
    usable = np.asarray(trace["hand_observed"], bool) | trace.get("stage0_gap_interpolated", False)
    context = usable & ~(registered | derived)
    endpoints = np.zeros(len(context), bool)
    for a, b in maximal_runs(context):
        endpoints[a], endpoints[b] = True, True
    return context, endpoints


def smooth_pad(trace, context_mask, endpoints, kernel):
    """Apply the first pass to ``T_world_pad``: translation and rotation are
    smoothed separately.  Each free run is smoothed with its endpoint rows kept
    in the kernel context (so the interior blends toward the untouched seam
    rows), and afterwards every row that must not change — contact candidates,
    unobserved rows and free-run endpoints — is restored bit-exactly from the
    input (the explicit restore also absorbs quaternion round-trip noise)."""
    pad = np.array(trace["T_world_pad"], float, copy=True)
    translation = smooth_translation(pad[:, :3, 3], context_mask, kernel, protect_ends=True)
    rotation = smooth_rotation(pad[:, :3, :3], context_mask, kernel, protect_ends=True)
    pad[:, :3, 3], pad[:, :3, :3] = translation, rotation
    smoothable = context_mask & ~endpoints
    pad[~smoothable] = trace["T_world_pad"][~smoothable]  # protected rows, bit-exact
    return pad, smoothable


def pose_deltas(original, smoothed):
    """Per-row position delta (mm) and rotation geodesic (deg).

    Rotation deltas are computed from the matrix geodesic, but rows whose stored
    rotation block is bit-identical get exactly 0: the frozen rotation matrices
    are float32-rounded and therefore not perfectly orthonormal, so the naive
    ``trace(R0^T @ R1)`` product of two bit-equal matrices can read a tiny
    nonzero angle (observed ~3e-6 deg).  Bit-equal rows must report an exact 0
    so that "protected rows unchanged" is checkable and the per-frame diff never
    mislabels a bit-unchanged row.
    """
    original = np.asarray(original, float)
    smoothed = np.asarray(smoothed, float)
    delta_pos_mm = np.linalg.norm(smoothed[:, :3, 3] - original[:, :3, 3], axis=1) * 1000.0
    same_rot = np.all(smoothed[:, :3, :3] == original[:, :3, :3], axis=(1, 2))
    traces = np.trace(original[:, :3, :3].transpose(0, 2, 1)
                      @ smoothed[:, :3, :3], axis1=1, axis2=2)
    delta_rot_deg = np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))
    delta_rot_deg = np.where(same_rot, 0.0, delta_rot_deg)
    return delta_pos_mm, delta_rot_deg


def adjacent_steps(trace):
    """Adjacent-row pad steps (mm, deg) for the time-misalignment / rotation-jump scan."""
    pad = np.asarray(trace["T_world_pad"], float)
    step_mm = np.concatenate(([0.0], np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1) * 1000.0))
    traces = np.trace(pad[:, :3, :3][:-1].transpose(0, 2, 1) @ pad[:, :3, :3][1:], axis1=1, axis2=2)
    step_deg = np.concatenate(([0.0], np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))))
    return step_mm, step_deg
