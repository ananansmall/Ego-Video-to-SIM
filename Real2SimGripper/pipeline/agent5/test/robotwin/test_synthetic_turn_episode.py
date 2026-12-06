#!/usr/bin/env python3
"""Tiny negative: a static cup with no contacts is not transport."""
import numpy as np
from synthetic_turn_episode import transport_summary


def main():
    identity = np.eye(4)
    trace = dict(initial_object=identity,
                 T_world_object=np.repeat(identity[None], 3, axis=0),
                 timing_and_contact=np.zeros((3, 8), dtype=float))
    geometry = {"supports": {
        "table_front": {"center": [0., 0., .7], "half_extents": [.5, .5], "yaw": 0.},
        "table_rear": {"center": [0., 2., .7], "half_extents": [.5, .5], "yaw": 0.},
    }}
    result = {"initial_support": "table_front", "final_support": "table_rear"}
    summary = transport_summary(trace, result, geometry)
    assert summary["initial_object_in_support"]
    assert not summary["final_object_in_support"]
    assert not summary["transport_observed"]
    print("PASS: 3-row transportless negative is not classified as transport")


if __name__ == "__main__":
    main()
