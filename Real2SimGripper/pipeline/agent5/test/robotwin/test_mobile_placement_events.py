import unittest

import numpy as np

from check_mobile_episode import placement_events


class PlacementEvents(unittest.TestCase):
    def test_only_attach_events_from_the_same_support_visit(self):
        trace = {
            "support_ids": np.array(["wood"] * 4 + ["white"] * 5),
            "release_event_indices": np.array([0, 2, 5]),
            "measured_opening": np.array([0, 0, 1, 0, 0, 0, 1, 0, 0]),
            "withdrawal_clear": np.array([0, 0, 0, 0, 1, 1, 0, 0, 1]),
            "regrasp_contact": np.zeros(9, dtype=bool),
        }
        visits = placement_events(trace)
        self.assertEqual([(v["measured_open_row"], v["withdrawal_clear_row"]) for v in visits],
                         [(None, None), (2, None), (6, 8)])
        trace["regrasp_contact"][7] = True
        self.assertIsNone(placement_events(trace)[2]["withdrawal_clear_row"])
