#!/usr/bin/env python3
"""Offline checks for event-derived protected overlapping windows."""
import numpy as np

from window_optimizer import event_q_derivatives_unchanged, overlapping_windows, phase_masks


def run():
    n = 80
    frames = np.arange(137, 137 + n, dtype=np.int64)
    contact = np.zeros(n, dtype=bool)
    contact[20:60] = True
    held = np.zeros(n, dtype=bool)
    held[25:56] = True
    seat = np.zeros(n, dtype=bool)
    seat[50:63] = True
    release = np.zeros(n, dtype=bool)
    release[60:62] = True
    opening = np.zeros(n, dtype=bool)
    opening[61] = True
    bilateral = np.where(contact, 5, 0)
    trace = {
        "source_frames": frames,
        "physics_substeps": np.full(n, 8),
        "bilateral_substeps": bilateral,
        "held_plan_right": held,
        "seat_hold_rows": seat,
        "authorized_release": release,
        "measured_opening": opening,
    }
    masks = phase_masks(trace, guard=3)
    active = masks["active_carry_mask"]
    free = masks["optimized_mask"]
    assert active.sum() == 31
    assert masks["knots"]["acquire_start"] == frames[20]
    assert masks["knots"]["carry_start"] == frames[25]
    assert masks["knots"]["seat_start"] == frames[50]
    assert masks["knots"]["release_start"] == frames[60]
    assert np.all(masks["protected_transition_mask"][seat])
    assert masks["protected_transition_mask"][20]
    windows = overlapping_windows(free, 8, 4)
    covered = np.zeros(n, dtype=bool)
    for start, stop in windows:
        covered[start:stop] = True
    assert len(windows) > 1
    assert np.all(covered[free])
    assert any(a < d and c < b for (a, b), (c, d) in zip(windows, windows[1:]))
    baseline = np.arange(n * 13, dtype=float).reshape(n, 13)
    candidate = baseline.copy()
    candidate[free] += 1.
    assert np.array_equal(candidate[masks["protected_transition_mask"]],
                          baseline[masks["protected_transition_mask"]])
    assert event_q_derivatives_unchanged(candidate, baseline, masks["event_rows"], guard=3)
    print("event-derived phase masks, protected knots, and overlapping coverage passed")


if __name__ == "__main__":
    run()

