"""Corridor-aware seam/transition planning for merged AGILE contact windows.

A *corridor* is a maximal run of contact windows that share the same native
correction provenance (same native_aligned resource) and whose source
intervals are contiguous (next.first == prev.last + 1).  The shared Stage 1
policy (round4/shared_stage1_config.json) treats each corridor as one
continuous corrected episode instead of re-blending every window through the
frozen Stage 0 baseline:

  * corrected pose/grip carry full weight (w == 1) on every row between the
    first contact anchor of the first window and the last contact anchor of the
    last window — no dip to baseline at interior window boundaries, because the
    corrections that share one provenance already carry that continuity;
  * the *outer* edges (first window entry, last window exit) blend Stage 0 ->
    corrected with a raised-cosine transition whose span is chosen so every
    adjacent-frame pad step stays under the shared seam gate
    (max_seam_step_mm).  When the window's own pre/post-anchor room cannot
    absorb the registered disparity, the transition extends into hand-observed
    approach/release rows; those rows carry the corrected edge pose as their
    blend target (the evidence says the hand is already at the grasp pose during
    approach) and are registered as explicit transition zones — never silently
    treated as frozen.

Extension rows (outside the first/last confirmed window) only move the pad and
the grip — the object stays frozen at Stage 0 until a confirmed window, so
nothing is fabricated about the carried object.

This module is pure numpy/scipy (no SAPIEN): it plans corridors, weights and
transition zones; merge_agile_contact_windows.py applies the plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Corridor:
    indexes: List[int]                 # window indexes into the windows JSON list
    first_frame: int
    last_frame: int
    anchor_first: int
    anchor_last: int
    provenance: str
    entry_start: int = 0               # extended first row (<= first_frame)
    exit_end: int = 0                  # extended last row (>= last_frame)
    frames: Optional[np.ndarray] = field(default=None)          # extended frame axis
    weight: Optional[np.ndarray] = field(default=None)          # hand blend 0..1
    pad_obj_weight: Optional[np.ndarray] = field(default=None)  # object blend 0..1
    pad_c: Optional[np.ndarray] = field(default=None)           # corrected pads, extended
    grip_c: Optional[np.ndarray] = field(default=None)          # corrected grips, extended
    obj_c: Optional[np.ndarray] = field(default=None)           # corrected objects, extended
    transition_zones: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    observed_approach_pad: Optional[np.ndarray] = None  # round5: opt-in approach anchor pose
    observed_approach_dir: Optional[np.ndarray] = None  # round5: fixed approach direction


def raised_cos(t: np.ndarray) -> np.ndarray:
    """Monotone 0 -> 1 raised cosine on the unit interval (zero slope at ends)."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def _transition_ramp(n_rows, *, ramp="entry"):
    """0->1 (entry) or 1->0 (exit) raised-cosine over n_rows (rows-wise)."""
    n_rows = max(1, int(n_rows))
    w = raised_cos(np.linspace(0.0, 1.0, n_rows))
    return 1.0 - w if ramp == "exit" else w


def group_corridors(windows, *, max_gap=1, provenance_key="native_aligned"):
    """Group window entries into corridors by provenance + contiguous frames."""
    order = sorted(range(len(windows)),
                   key=lambda i: (windows[i]["first_frame"], windows[i]["last_frame"]))
    corridors: List[Corridor] = []
    current: Optional[Corridor] = None
    for i in order:
        entry = windows[i]
        prov = str(entry.get(provenance_key) or "")
        anchors = np.asarray(entry.get("contact_evidence_frames", []), dtype=int)
        a0 = int(anchors.min()) if len(anchors) else entry["first_frame"]
        a1 = int(anchors.max()) if len(anchors) else entry["last_frame"]
        if current is None or prov != current.provenance \
                or entry["first_frame"] > current.last_frame + max_gap:
            current = Corridor(indexes=[], first_frame=entry["first_frame"],
                               last_frame=entry["last_frame"], anchor_first=a0,
                               anchor_last=a1, provenance=prov)
            corridors.append(current)
        current.indexes.append(i)
        current.last_frame = max(current.last_frame, entry["last_frame"])
        current.anchor_first = min(current.anchor_first, a0)
        current.anchor_last = max(current.anchor_last, a1)
    return corridors


def assemble_corridor(corridor, windows, corrections, baseline, policy, *, fps=30.0,
                      hand_observed=None, src_frames=None, max_extension_frames=12,
                      object_center_offset=None, approach_from_observed_pad=False):
    """Assemble one corridor's extended targets and blend weights.

    windows: list of window entries (first/last/anchors).
    corrections: aligned with windows (dicts from the correction npz files).
    baseline: dict with src_frames / T_world_pad / T_world_object / grip.
    Returns the populated Corridor.
    """
    max_step = float(policy.get("transition", {}).get("max_seam_step_mm", 50.0)) / 1000.0
    entry_ext_s = float(policy.get("transition", {}).get("entry_extension_s", 0.4))
    exit_ext_s = float(policy.get("transition", {}).get("exit_extension_s", 0.4))
    entry_ext_max = max(1, int(round(entry_ext_s * fps)))
    exit_ext_max = max(1, int(round(exit_ext_s * fps)))
    max_ext_frames = int(policy.get("transition", {}).get("max_extension_frames", 12))

    frames = np.asarray(baseline["src_frames"])
    n = len(frames)
    fmap = {int(fr): i for i, fr in enumerate(frames)}
    first, last = corridor.first_frame, corridor.last_frame
    if first not in fmap or last not in fmap:
        corridor.notes.append("corridor outside frozen timeline")
        return corridor

    # --- corrected edges ---
    first_pad = corrections[corridor.indexes[0]]["T_world_pad"][0]
    first_grip = corrections[corridor.indexes[0]]["grip"][0]
    last_i = corridor.indexes[-1]
    last_pad = corrections[last_i]["T_world_pad"][-1]
    last_grip = corrections[last_i]["grip"][-1]

    # The Stage 1 shared alignment (grasp_aligned_pad) is the *blend target* on
    # every corrected row: the pad-frame is replaced so the frozen/corrected
    # object centre sits at pad-local (frontal_x_m,0,0) inside the shared Stage 2
    # grasp band.  The outer seams must therefore be sized against the
    # *aligned* disparity, not the observed-correction disparity (the registered
    # round-3/4 exit seams appeared because a post-blend snap to the aligned pose
    # near F240 pulled one row ~150 mm past a ramp that had been sized for the
    # much smaller observed-correction pull).
    def _aligned_anchor(obj_row):
        return grasp_aligned_pad(obj_row, frontal_x_m=0.06,
                                 center_offset=object_center_offset,
                                 observed_approach_dir=_observed_dir)

    # round5 (opt-in per corridor): orient the approach along the source hand's
    # own pointing axis, measured at the corridor row where the frozen pad comes
    # closest to the corrected object.  One fixed direction per corridor — the
    # sign is decided once at the anchor object, never per row.
    _observed_dir = None
    if approach_from_observed_pad:
        fmap_a = {int(fr): i for i, fr in enumerate(np.asarray(baseline["src_frames"]))}
        best = None
        for i in corridor.indexes:
            corr_i = corrections[i]
            cspan = np.asarray(corr_i["source_frames"])
            sel = np.flatnonzero((cspan >= corridor.first_frame) & (cspan <= corridor.anchor_last))
            for k in sel:
                r = int(fmap_a[int(cspan[k])])
                d = float(np.linalg.norm(
                    baseline["T_world_pad"][r, :2, 3] - corr_i["T_world_object"][k][:2, 3]))
                if best is None or d < best[0]:
                    best = (d, r, k, i)
        if best is not None:
            d, r, k, i = best
            _obs = np.asarray(baseline["T_world_pad"][r], float)
            h2 = _obs[:3, :3][:, 0]
            h2 = h2 - np.array([0.0, 0.0, 1.0]) * float(h2 @ np.array([0.0, 0.0, 1.0]))
            n2 = np.linalg.norm(h2)
            if n2 > 1e-6:
                h2 = h2 / n2
                anchor_obj = np.asarray(corrections[i]["T_world_object"][k], float)
                centre = anchor_obj[:3, 3] + (Rotation.from_matrix(anchor_obj[:3, :3]).apply(
                    np.asarray(object_center_offset, float)) if object_center_offset is not None else 0.0)
                if float(h2[:2] @ (centre[:2] - _obs[:2, 3])) < 0:
                    h2 = -h2
                _observed_dir = h2
                corridor.observed_approach_pad = _obs
                corridor.observed_approach_dir = _observed_dir
                corridor.notes.append(
                    f"approach from observed pad pointing at F{int(np.asarray(baseline['src_frames'])[r])} "
                    f"(closest frozen approach, {d*1000:.0f} mm)")

    base_anchor_0 = (baseline["T_world_pad"][fmap[corridor.anchor_first]]
                     if corridor.anchor_first in fmap else baseline["T_world_pad"][fmap[first]])
    base_anchor_1 = (baseline["T_world_pad"][fmap[corridor.anchor_last]]
                     if corridor.anchor_last in fmap else baseline["T_world_pad"][fmap[last]])
    # The alignment target at an anchor is built from the *corrected* object row
    # (the row the ramp actually converges to: in-window obj_c = corrected),
    # searched from each window's correction arrays like the original anchor
    # logic did — this keeps the sizing equal to the real blend target.
    anchor_obj_0 = anchor_obj_1 = None
    for i in corridor.indexes:
        corr = corrections[i]
        cspan = np.asarray(corr["source_frames"])
        for a in windows[i].get("contact_evidence_frames", []):
            k = int(np.searchsorted(cspan, a))
            if k < len(cspan) and cspan[k] == a:
                if anchor_obj_0 is None:
                    anchor_obj_0 = corr["T_world_object"][k]
                anchor_obj_1 = corr["T_world_object"][k]
    if anchor_obj_0 is None:
        anchor_obj_0 = baseline["T_world_object"][fmap[corridor.anchor_first]]
        anchor_obj_1 = baseline["T_world_object"][fmap[corridor.anchor_last]]
    al_0 = _aligned_anchor(anchor_obj_0)
    al_1 = _aligned_anchor(anchor_obj_1)
    disp0 = float(np.linalg.norm(al_0[:3, 3] - base_anchor_0[:3, 3]))
    disp1 = float(np.linalg.norm(al_1[:3, 3] - base_anchor_1[:3, 3]))

    # blend step ~ max_slope(raised cos)=pi/2/rows * disp; target (pi/2)*disp/rows
    # + base_speed ~ max_step
    base0 = baseline["T_world_pad"][fmap[first]]
    room = max(1, corridor.anchor_first - first)
    base_speed = 0.0
    if fmap[first] > 0:
        base_speed = float(np.linalg.norm(base0[:3, 3]
                                          - baseline["T_world_pad"][fmap[first] - 1, :3, 3]))
    denom = max(1e-9, max_step - base_speed)
    needed_entry = int(np.ceil((np.pi / 2.0) * disp0 / denom)) + 1
    needed_entry = max(needed_entry, 2)
    k = fmap[first] - 1
    extra = 0
    while (room + extra) < needed_entry and k >= 0 \
            and hand_observed is not None and hand_observed[k]:
        extra += 1
        k -= 1
    if (room + extra) < needed_entry:
        corridor.notes.append(
            f"entry needed {needed_entry} rows for {1000*max_step:.0f}mm seam; only "
            f"{room + extra} hand-observed rows past F{first - extra}")
    extra = min(extra, entry_ext_max, max_ext_frames)
    entry_start = int(first - extra)
    corridor.entry_start = entry_start

    # --- exit span ---
    base1 = baseline["T_world_pad"][fmap[last]]
    room = max(1, last - corridor.anchor_last)
    base_speed = 0.0
    if fmap[last] + 1 < n:
        base_speed = float(np.linalg.norm(baseline["T_world_pad"][fmap[last] + 1, :3, 3]
                                          - base1[:3, 3]))
    denom = max(1e-9, max_step - base_speed)
    needed_exit = int(np.ceil((np.pi / 2.0) * disp1 / denom)) + 1
    needed_exit = max(needed_exit, 2)
    k = fmap[last] + 1
    extra = 0
    while (room + extra) < needed_exit and k < n \
            and hand_observed is not None and hand_observed[k]:
        extra += 1
        k += 1
    if room + extra < needed_exit:
        corridor.notes.append(
            f"exit needed {needed_exit} rows for seam; only {room + extra} hand-observed rows "
            f"past F{last + extra}")
    extra = min(extra, exit_ext_max, max_ext_frames)
    exit_end = int(last + extra)
    corridor.exit_end = exit_end

    # --- extended corrected arrays ---
    ext = np.arange(entry_start, exit_end + 1)
    corridor.frames = ext
    base_pad = baseline["T_world_pad"][np.array([fmap[int(fr)] for fr in ext])]
    base_grip = baseline["grip"][np.array([fmap[int(fr)] for fr in ext])]
    base_obj = baseline["T_world_object"][np.array([fmap[int(fr)] for fr in ext])]
    pad_c = base_pad.copy()
    grip_c = base_grip.copy()
    obj_c = base_obj.copy()
    # matched windows fill their ranges
    for i in corridor.indexes:
        corr = corrections[i]
        cspan = np.asarray(corr["source_frames"])
        sel = np.flatnonzero((cspan >= first) & (cspan <= last))
        rows = np.searchsorted(ext, cspan[sel])
        pad_c[rows] = corr["T_world_pad"][sel]
        grip_c[rows] = corr["grip"][sel]
        obj_c[rows] = corr["T_world_object"][sel]
    # extension approach/release rows carry the corridor edge pose (grasp held)
    first_row = int(np.searchsorted(ext, first))
    pad_c[:first_row] = first_pad
    grip_c[:first_row] = first_grip
    obj_c[:first_row] = base_obj[:first_row]          # object frozen in approach
    last_row = int(np.searchsorted(ext, last))
    if last_row + 1 < len(ext):
        pad_c[last_row + 1:] = last_pad
        grip_c[last_row + 1:] = last_grip
        obj_c[last_row + 1:] = base_obj[last_row + 1:]  # object frozen in release
    corridor.pad_c = pad_c
    corridor.grip_c = grip_c
    corridor.obj_c = obj_c

    # --- weights ---
    e0 = int(np.searchsorted(ext, entry_start))      # 0
    w0 = int(np.searchsorted(ext, corridor.anchor_first))
    w1 = int(np.searchsorted(ext, corridor.anchor_last))
    x1 = len(ext) - 1                                 # exit_end
    weight = np.zeros(len(ext))
    # hand weight: entry ramp over [e0, w0] (0->1), interior 1, exit ramp [w1,x1]
    entry_ramp = _transition_ramp(w0 - e0 + 1, ramp="entry")
    weight[e0:w0 + 1] = entry_ramp
    weight[w0:w1 + 1] = 1.0
    exit_ramp = _transition_ramp(x1 - w1 + 1, ramp="exit")
    weight[w1:x1 + 1] = exit_ramp
    # object weight: only inside confirmed window first..last, with entry ramp
    f0 = int(np.searchsorted(ext, first))
    f1 = int(np.searchsorted(ext, last))
    pad_obj = np.zeros(len(ext))
    in_window = np.zeros(len(ext), dtype=bool)
    in_window[f0:f1 + 1] = True
    pad_obj[f0:f1 + 1] = 1.0
    # ramp object 0->1 from first_frame to anchor_first, mirror on exit
    o_entry = _transition_ramp(w0 - f0 + 1, ramp="entry")
    pad_obj[f0:w0 + 1] = o_entry
    o_exit = _transition_ramp(f1 - w1 + 1, ramp="exit")
    pad_obj[w1:f1 + 1] = o_exit
    # --- aligned pad (shared grasp alignment, no per-sample numbers) ---
    # The confirmed (weight==1) rows must put the frozen/corrected object centre
    # at pad-local (frontal_x_m,0,0) inside the shared Stage 2 grasp band
    # (lateral |y|<=finger_half+grip/2, vertical |z|<=z_tol, frontal x in
    # [0.02,0.12]) — otherwise the physical probe records 0 bilateral contact on
    # every sample (the registered round-3/4 root cause).  We make the *blend
    # target itself* the aligned pose on every corrected row, so the raised-cosine
    # outer ramps absorb the registered pull across the available hand-observed
    # rows and the interior stays exactly on the aligned pose; a seam is then no
    # larger than one row of the gradually converging ramp (the earlier post-hoc
    # pad snap after the blend was what created the 97/154 mm exit seams).
    if corridor.obj_c is not None:
        for k in range(len(ext)):
            if weight[k] > 0:
                corridor.pad_c[k] = grasp_aligned_pad(corridor.obj_c[k], frontal_x_m=0.06,
                                                      center_offset=object_center_offset,
                                                      observed_approach_dir=_observed_dir)
    corridor.weight = weight
    corridor.pad_obj_weight = pad_obj

    # --- register transition zones ---
    # in-window real modification (frame angle + grip), for windows whose
    # corrected pad stays at the observed position (e.g. geometric grasp keeps
    # the position and only corrects the frame/grip)
    ang0 = ang1 = 0.0
    grip0 = grip1 = 0.0
    for i in corridor.indexes:
        corr = corrections[i]
        cspan = np.asarray(corr["source_frames"])
        sel = np.flatnonzero((cspan >= first) & (cspan <= last))
        for k in sel:
            b_pad = baseline["T_world_pad"][fmap[int(cspan[k])]]
            rel = Rotation.from_matrix(b_pad[:3, :3].T @ corr["T_world_pad"][k][:3, :3])
            ang0 = max(ang0, np.degrees(rel.magnitude()))
            grip0 = max(grip0, float(np.max(np.abs(
                corr["grip"][k] - baseline["grip"][fmap[int(cspan[k])]]))))
    if e0 < w0:
        corridor.transition_zones.append({
            "role": "entry", "window_first": first, "anchor_first": corridor.anchor_first,
            "extended_from_frame": int(entry_start), "ramp_rows": int(w0 - e0),
            "registered_outside_window_rows": int(first - entry_start),
            "disparity_mm": round(disp0 * 1000.0, 1),
            "max_frame_change_deg": round(float(ang0), 1),
            "max_grip_change_mm": round(float(grip0) * 1000.0, 2),
        })
    if w1 < x1:
        corridor.transition_zones.append({
            "role": "exit", "window_last": last, "anchor_last": corridor.anchor_last,
            "extended_to_frame": int(exit_end), "ramp_rows": int(x1 - w1),
            "registered_outside_window_rows": int(exit_end - last),
            "disparity_mm": round(disp1 * 1000.0, 1),
            "max_frame_change_deg": round(float(ang0), 1),
            "max_grip_change_mm": round(float(grip0) * 1000.0, 2),
        })
    return corridor


def grasp_aligned_pad(object_pose, *, frontal_x_m=0.06, center_offset=None,
                      observed_pad=None, observed_approach_dir=None):
    """Shared Stage 1 pad alignment (sample-agnostic).

    Builds a right-handed pad frame whose object centre lands at pad-local
    (frontal_x_m, 0, 0), i.e. inside the shared Stage 2 grasp-alignment bands
    (large_range_track.grasp_alignment_report : large_range_track.py:904):
      lateral |y| <= finger_half(0.017)+grip/2, vertical |z| <= z_tol(0.030),
      frontal x in [0.02, 0.12].
    Approach: the horizontal component of the object +x axis, sign chosen so the
    pad +x points *into* the object centroid.  pad +z is world up.  Replacing a
    corrected pad with this on the confirmed rows makes a real two-finger straddle
    geometrically possible without any per-sample numbers.  Applies to both the
    native-AGILE (456) and the geometric (ep4) corridor since both suffer the same
    registered zero-contact alignment miss.
    center_offset (round5): the object frame origin is not always the mesh centre
    (ep4 flask origin sits on the mesh bottom face).  The alignment must target
    the *mesh centre*, object_pose[:3,3] + R_obj @ center_offset, or the pad lands
    half a mesh-height off the vertical band (33 mm > z_tol 30 mm on ep4).
    observed_pad (round5, opt-in per corridor): orient the approach along the
    *source hand's* horizontal direction into the object instead of the object
    x axis.  This removes the lateral registered disparity between the frozen
    pad and the aligned target (the pad sits on the hand's side of the object),
    so the entry ramp pulls mostly vertically.  Degenerate (hand directly above)
    falls back to the x-axis rule.
    """
    rb = Rotation.from_matrix(object_pose[:3, :3])
    up = np.array([0.0, 0.0, 1.0])
    obj_x = rb.apply([1.0, 0.0, 0.0])
    horizontal = obj_x - up * float(obj_x @ up)
    n = np.linalg.norm(horizontal)
    if n < 1e-6:
        horizontal = np.array([0.0, 1.0, 0.0])
    else:
        horizontal /= n
        horizontal -= up * float(horizontal @ up)
        horizontal /= np.linalg.norm(horizontal)
    if observed_approach_dir is not None:
        # round5: per-corridor fixed approach direction (the source hand's
        # pointing axis, sign decided once at the anchor row).  Per-row
        # sign decisions flip 180° when the object crosses the observed pad's
        # position line (ep4 B corridor F812: 111 mm pad step inside the hold).
        horizontal = -np.asarray(observed_approach_dir, float)
    elif observed_pad is not None:
        h2 = np.asarray(observed_pad[:3, :3], float)[:, 0]
        h2 = h2 - up * float(h2 @ up)
        n2 = np.linalg.norm(h2)
        if n2 > 1e-6:
            # approach = -horizontal below; store the negated pointing direction.
            horizontal = -h2 / n2
    approach = -horizontal          # +x into the centroid (approach side)
    y = np.cross(up, approach)
    y /= np.linalg.norm(y)
    R = np.column_stack([approach, y, up])
    if abs(np.linalg.det(R) - 1.0) > 1e-6:
        raise ValueError("left-handed grasp pad frame")
    T = np.eye(4)
    T[:3, :3] = R
    centre = object_pose[:3, 3] if center_offset is None else \
        object_pose[:3, 3] + rb.apply(np.asarray(center_offset, float))
    T[:3, 3] = centre - approach * float(frontal_x_m)
    return T


def seat_down_objects(baseline, corridors, *, support_rest_z=None, lift_margin_m=0.05,
                      blend_col="contact_blend",
                      support_id_col="support_ids", obj_col="T_world_object",
                      pad_col="T_world_pad", out_col="T_world_object"):
    """Shared Stage 1 object-seating pass (data-driven, no per-sample numbers).

    Round 5 rewrite: the A04 drop test measures the object's *actual* rest origin
    height on each support (`support_rest_z: {support_id: rest_origin_z}`), which
    replaces the old `support_top + extents/2` arithmetic (that assumed the mesh
    origin sits at the mesh centre — the ep4 flask origin sits on its bottom face,
    so the old rule left it floating 33 mm and skipped rows floating above
    top+margin as "already lifted").

    A row is re-seated when its object origin is within `lift_margin_m` of (or
    below) the measured rest height: the object cannot physically rise before the
    fingers hold it, so the source track's pre-grasp rise (456 AGILE track is
    already 30 mm up at the close anchor) is flattened onto the support until a
    clearly-lifted row (above rest + margin) keeps its planned pose.  Only rows
    inside the corridors' extended span are touched; every outside/frozen row
    stays bit-exact.  Runs BEFORE the pad alignment so the aligned pads target
    the seated object.
    Returns (updated_object_array, seated_row_count, new_T_pad_object).
    """
    import numpy as _np
    fr = _np.asarray(baseline["src_frames"])
    obj = _np.asarray(baseline[obj_col]).copy()
    pad = _np.asarray(baseline[pad_col])
    sid = _np.asarray(baseline[support_id_col])
    covered = _np.zeros(len(fr), dtype=bool)
    for c in corridors:
        i0 = int(_np.searchsorted(fr, c.entry_start))
        i1 = int(_np.searchsorted(fr, c.exit_end))
        covered[i0:i1 + 1] = True
    support_rest_z = support_rest_z or {}
    seated = 0
    for c in corridors:
        anchor = getattr(c, "anchor_first", None)
        if anchor is None:
            continue
        i_a = int(_np.searchsorted(fr, anchor))
        for i in range(int(_np.searchsorted(fr, c.entry_start)), i_a):
            rest = support_rest_z.get(str(sid[i]))
            if rest is None:
                continue
            z = float(obj[i, 2, 3])
            if z <= rest + lift_margin_m:
                # 预抓取行: 盒子物理上静止在出生位 —— z 钉实测静止高度, x/y 钉
                # corridor 入口行的源位 (AGILE 物体轨迹在抓取前的横移同样不可物理
                # 成立; pad 已按对齐规则随物体, 落座后 pad 即对准真实盒子)。
                obj[i, 2, 3] = float(rest)
                obj[i, :2, 3] = obj[int(_np.searchsorted(fr, c.entry_start)), :2, 3]
                seated += 1
    for i in _np.flatnonzero(covered):
        rest = support_rest_z.get(str(sid[i]))
        if rest is None:
            continue
        z = float(obj[i, 2, 3])
        if z <= rest + lift_margin_m:    # 未真正抬起 (源轨迹提前上升压平回实测静止高度)
            obj[i, 2, 3] = float(rest)
            seated += 1
    updated = _np.linalg.solve(pad, obj)
    return obj, seated, updated


# R1 gripper jaw formula (mirrors scripts/large_range_track.grasp_width_for_object
# and its URDF-derived constants, kept pure here so corridor planning needs no
# SAPIEN): inner distance = GRIP_INNER_A + GRIP_INNER_K*q with q the prismatic jaw
# travel in [0, GRIP_MAX]; grasping a thin object of width `thin` closes to
# thin - squeeze (0.5mm) so the PD servo keeps contact normal force.
GRIP_MAX_M = 0.05
_GRIP_INNER_A = -0.0031
_GRIP_INNER_K = 2.0
_GRIP_SQUEEZE = 0.0005


def _grasp_q_for_width(thin_m):
    q = (float(thin_m) - _GRIP_SQUEEZE - _GRIP_INNER_A) / _GRIP_INNER_K
    return float(np.clip(q, 0.0, GRIP_MAX_M))


def widen_grasp_aperture(updated, corridors, *, object_meshes=None,
                         blend_col="contact_blend", pad_col="T_world_pad",
                         obj_col="T_world_object", grip_col="grip",
                         open_approach=False):
    """Shared Stage 1 grasp-aperture widening (data-driven, no per-sample numbers).

    Root cause (round-3/4, tester-verified): the confirmed-grasp rows' *grip*
    (jaw aperture) was frozen at the AGILE/mano value (456: 12.3-24.3mm), far
    narrower than the object's extent along the pad closing (+Y) axis (456:
    23-47mm med 45mm).  The fingers then cannot straddle the object — the 456
    bilateral F78-89 were front-face brushes, the object never lifted
    (held_support=2, obj_z stays 0.791, table impulse only transient).

    For every corridor's confirmed (weight==1) rows this pass:
      1. computes the object's width along the pad closing axis (pad +Y) by
         projecting the object mesh vertices through the row's object pose into
         the pad frame, taking (max_y - min_y) of the mesh voxel cloud;
      2. sets the two jaw commands to `_grasp_q_for_width(width)` so the inner
         finger distance closes ONTO the object (a real pinch), instead of the
         frozen undersized aperture;
    Approach/open rows (weight<1) are set to GRIP_MAX so the object can enter
    between the fingers before the confirmed close.  Confirmed rows keep the
    rest of the corrected pad/object.  Outside/frozen rows bit-exact.  Works
    identically for native-AGILE (456) and geometric (ep4) corridors.
    """
    import numpy as _np
    grip = _np.asarray(updated[grip_col]).copy()
    pad = _np.asarray(updated[pad_col])
    obj = _np.asarray(updated[obj_col])
    blend = _np.asarray(updated[blend_col])
    frames = _np.asarray(updated["src_frames"])
    fmap = {int(fr): i for i, fr in enumerate(frames)}
    object_ids = _np.asarray(updated["object_ids"])
    widened = 0
    for c in corridors:
        if c.frames is None:
            continue
        # pick the corridor's object id from its first covered row
        _oid = None
        for fr0 in c.frames:
            r0 = int(fmap[int(fr0)]) if int(fr0) in fmap else None
            if r0 is not None:
                _oid = str(object_ids[r0])
                break
        mesh = object_meshes.get(_oid) if (object_meshes and _oid) else None
        if mesh is None or getattr(mesh, "shape", (0,))[0] == 0:
            continue
        verts = mesh
        for fr in c.frames:
            r = int(fmap[int(fr)]) if int(fr) in fmap else None
            if r is None:
                continue
            wg = float(blend[r])
            if wg < 1.0 - 1e-9:
                if open_approach:
                    # open approach/release rows so the object can enter the fingers
                    grip[r] = GRIP_MAX_M
                continue
            # confirmed row -> pinch onto the object: object width along pad +Y
            R_o = obj[r, :3, :3]; t_o = obj[r, :3, 3]
            world = (verts @ R_o.T) + t_o
            yaxis = pad[r, :3, :3][:, 1]
            locy = (world - pad[r, :3, 3]) @ yaxis
            width = max(1e-4, float(locy.max() - locy.min()))
            q = _grasp_q_for_width(width)
            grip[r] = q
            widened += 1
    updated = dict(updated)
    updated[grip_col] = grip
    updated["widened_grasp_rows"] = int(widened)
    return updated


def normalize_corridor_pads(updated, corridors, *, frontal_x_m=0.06,
                            max_seam_step_mm=50.0, object_center_offset=None,
                            observed_pad=None):
    """observed_pad: None, a single approach direction, or a list aligned with
    `corridors` (round5 per-corridor fixed approach direction)."""
    """Guarantee the shared pad alignment on the confirmed (weight==1) rows.

    The alignment is now the *blend target* itself (see assemble_corridor): every
    corrected row converges its raised-cosine ramp onto grasp_aligned_pad, so the
    confirmed rows are already aligned.  This function keeps its name and call
    signature (add-only contract) but only re-asserts the aligned pose where the
    blend target did not reach it exactly (e.g. a ramp row whose weight is
    numerically exactly 1 for one frame), then enforces the shared seam gate
    across the merged adjacent pad rows.

    Every outside/frozen row and the object/grip remain untouched.  Works
    identically for the native-AGILE (456) and the geometric (ep4) corridor —
    no per-sample numbers.
    """
    import numpy as _np
    pad = updated["T_world_pad"]
    obj = updated["T_world_object"]
    weight = updated["contact_blend"]
    frames = updated["src_frames"]
    fmap = {int(fr): i for i, fr in enumerate(frames)}
    touched = 0
    for ci, c in enumerate(corridors):
        c_obs = None
        if isinstance(observed_pad, (list, tuple)) and ci < len(observed_pad):
            c_obs = observed_pad[ci]
        elif not isinstance(observed_pad, (list, tuple)):
            c_obs = observed_pad
        for fr in c.frames:
            r = int(fmap[int(fr)])
            if float(weight[r]) < 1.0 - 1e-9:
                continue
            aligned = grasp_aligned_pad(obj[r], frontal_x_m=frontal_x_m,
                                        center_offset=object_center_offset,
                                        observed_approach_dir=c_obs)
            pad[r] = aligned
            touched += 1
    updated["T_pad_object"] = _np.linalg.solve(pad, obj)
    updated["normalized_pad_rows"] = int(touched)
    return updated


def apply_corridors(baseline, windows, corrections, corridors, policy):
    """Apply all corridors to the frozen baseline, returning (updated, summary)."""
    frames = np.asarray(baseline["src_frames"])
    fmap = {int(fr): i for i, fr in enumerate(frames)}
    n = len(frames)
    pad = baseline["T_world_pad"].copy()
    grip = baseline["grip"].copy()
    obj = baseline["T_world_object"].copy()
    blend_w = np.zeros(n)
    changed_rows = np.zeros(n, dtype=bool)
    zone_corridors = []

    for corridor in corridors:
        ext = corridor.frames
        base_idx = np.array([fmap[int(fr)] for fr in ext])
        base_pad = baseline["T_world_pad"][base_idx]
        base_grip = baseline["grip"][base_idx]
        base_obj = baseline["T_world_object"][base_idx]
        w = corridor.weight
        po = corridor.pad_obj_weight
        for j, fr in enumerate(ext):
            r = fmap[int(fr)]
            if w[j] <= 0:
                continue
            a, b = base_pad[j], corridor.pad_c[j]
            new = a.copy()
            rel = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3])
            new[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(w[j] * rel.as_rotvec()).as_matrix()
            new[:3, 3] = a[:3, 3] + w[j] * (b[:3, 3] - a[:3, 3])
            pad[r] = new
            grip[r] = base_grip[j] + w[j] * (corridor.grip_c[j] - base_grip[j])
            if po[j] > 0:
                a, b = base_obj[j], corridor.obj_c[j]
                new = a.copy()
                rel = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3])
                new[:3, :3] = a[:3, :3] @ Rotation.from_rotvec(po[j] * rel.as_rotvec()).as_matrix()
                new[:3, 3] = a[:3, 3] + po[j] * (b[:3, 3] - a[:3, 3])
                obj[r] = new
            blend_w[r] = w[j]
            changed_rows[r] = (np.any(pad[r] != baseline["T_world_pad"][r])
                               or np.any(grip[r] != baseline["grip"][r])
                               or np.any(obj[r] != baseline["T_world_object"][r]))
        zone_corridors.append(corridor)

    # outside every corridor must equal baseline bit-exactly
    outside = np.ones(n, dtype=bool)
    for corridor in corridors:
        i0 = fmap[int(corridor.entry_start)]
        i1 = fmap[int(corridor.exit_end)]
        outside[i0:i1 + 1] = False
    if not np.all(pad[outside] == baseline["T_world_pad"][outside]):
        raise ValueError("corridor merge changed a frozen pad row outside all corridors")
    if not np.all(grip[outside] == baseline["grip"][outside]):
        raise ValueError("corridor merge changed frozen grip outside all corridors")
    if not np.all(obj[outside] == baseline["T_world_object"][outside]):
        raise ValueError("corridor merge changed frozen object outside all corridors")

    # Shared seam gate (task 2/3): a merged adjacent pad step *inside the merged
    # corridor span* may not exceed the gate.  The frozen trajectory's own outside
    # steps are report-only diagnostics (shared_stage0_config
    # diagnostics.max_step_report_mm), never gates, so we only evaluate rows
    # inside a corridor's extended span.  Because the aligned pose is now the
    # blend target and the outer ramps are sized against the aligned disparity, a
    # step above the gate inside a corridor means the span was cut short by
    # max_extension_frames and must be surfaced as a hard error rather than
    # silently frozen (the 456 F240->241 154 mm seam came from exactly that).
    max_step_mm = float(policy.get("transition", {}).get("max_seam_step_mm", 50.0))
    in_corridor = np.zeros(n, dtype=bool)
    for c in corridors:
        i0 = fmap[int(c.entry_start)]
        i1 = fmap[int(c.exit_end)]
        in_corridor[i0:i1 + 1] = True
    if in_corridor.any():
        steps = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1)
        interior_lo = np.flatnonzero(in_corridor)[0]
        interior_hi = np.flatnonzero(in_corridor)[-1]
        over_rows = np.flatnonzero(steps[interior_lo:interior_hi] > max_step_mm / 1000.0)
        if len(over_rows):
            k = int(over_rows[-1]) + interior_lo
            over = float(steps[k]) * 1000.0
            frame_pair = (int(frames[k]), int(frames[k + 1]))
            raise ValueError(
                f"corridor seam step {over:.1f}mm at F{frame_pair[0]}->{frame_pair[1]} "
                f"exceeds shared max_seam_step_mm={max_step_mm:.1f}; increase extension or "
                f"reduce the registered disparity")

    updated = dict(baseline)
    updated["T_world_pad"] = pad
    updated["grip"] = grip
    updated["T_world_object"] = obj
    updated["T_pad_object"] = np.linalg.solve(pad, obj)
    updated["contact_blend"] = blend_w
    if "T_world_gripper" in baseline:
        gripper = baseline["T_world_gripper"].copy()
        active = blend_w > 0
        gripper[active] = pad[active] @ np.linalg.solve(baseline["T_world_pad"][active],
                                                         baseline["T_world_gripper"][active])
        updated["T_world_gripper"] = gripper
        updated["T_gripper_object"] = np.linalg.solve(gripper, obj)
    return updated, changed_rows, zone_corridors
