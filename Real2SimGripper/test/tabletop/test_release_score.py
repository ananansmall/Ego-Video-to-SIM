"""Offline regression on the published tabletop 7 PhysX evidence."""
import json
from pathlib import Path
import unittest

from audit_pickplace_trace import audit_event, read_trace


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/experiments/tabletop7-friction.nnzytu46/tabletop-7/7"


class TestReleaseScore(unittest.TestCase):
    def score(self, variant, min_height):
        run = RUN / variant
        verdict = json.loads((run / "verdict.json").read_text())
        trace, furniture = read_trace(run, verdict["trace_sha256"], read_bottom=True)
        event = dict(lift=verdict["first_lift_with_bilateral_source_frame"],
                     request=verdict["reference_release_source_frame"],
                     authorized=verdict["release_authorized_source_frame"], end=verdict["source_last"])
        geometry = json.loads((ROOT / "inputs/tabletop/7/frozen/package/geometry.json").read_text())
        surface_z = geometry["supports"]["table"]["center"][2]
        return audit_event(trace, furniture, event, drift_limit=3, minimum_support=1, slip_limit=10,
                           pickup_surface_z_m=surface_z, min_lift_mm=min_height)

    def test_height_threshold_changes_only_its_own_check(self):
        baseline = self.score("baseline", None)
        height = baseline["airborne_bottom_above_pickup_surface_max_mm"]
        self.assertAlmostEqual(height, 115.55, places=2)
        for limit, expected in ((height, True), (height + 0.01, False)):
            scored = self.score("baseline", limit)
            self.assertEqual(scored["checks"].pop("airborne_bottom_reaches_min_lift"), expected)
            self.assertEqual(scored["checks"], baseline["checks"])

    def test_liftoff_without_release(self):
        scored = self.score("perturbed", 20)
        self.assertTrue(scored["checks"]["airborne_bottom_reaches_min_lift"])
        self.assertIsNone(scored["measured_open_frame"])
        self.assertIsNone(scored["last_15_frame_drift_mm"])
        self.assertFalse(scored["all_audited_checks_pass"])


if __name__ == "__main__":
    unittest.main()
