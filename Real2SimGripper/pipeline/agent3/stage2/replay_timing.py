"""Validation for optional source-time metadata on a replay row grid."""

import numpy as np


def source_time_map(data, rows):
    """Original video frame coordinates, optionally fractional, for replay rows."""
    if 'source_time_frames' not in data:
        return None
    times = np.asarray(data['source_time_frames'], dtype=float)
    if (times.shape != np.shape(rows) or times.ndim != 1 or not len(times)
            or not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError('source_time_frames must give one strictly increasing source frame coordinate per replay row')
    return times



def replay_source_rows(trace, source_frames):
    """Return frozen input row indices for the source prefix and physical tail."""
    frames = np.asarray(trace["source_frames"])
    source = np.asarray(source_frames)
    if np.array_equal(frames, source):
        return np.arange(len(source))
    n = len(source)
    tail = np.arange(len(frames)) >= n
    times = source_time_map(trace, frames)
    if (not n or len(frames) <= n or not np.array_equal(frames[:n], source)
            or "terminal_hold_rows" not in trace or not np.array_equal(trace["terminal_hold_rows"], tail)
            or times is None or not np.array_equal(times[:n], source)
            or not np.all(np.floor(times[n:]) == source[-1])
            or not np.array_equal(frames[n:], source[-1] + np.arange(1, tail.sum() + 1))):
        raise ValueError("Replay rows do not match the frozen input and declared terminal hold")
    return np.minimum(np.arange(len(frames)), n - 1)
