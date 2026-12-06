"""CPU fixtures for the optional body-prior comparison."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.agent2.hand.source_video import sha256_file
from pipeline.agent2.test.checks.audit_body_wrist import audit


class BodyWristAudit(unittest.TestCase):
    def test_same_frames_masks_and_truth(self):
        with tempfile.TemporaryDirectory() as root:
            base, body, truth = (Path(root) / name for name in ("base.npz", "body.npz", "truth.npz"))
            frames = np.array([10, 11, 13, 14, 15])
            joints = np.zeros((5, 2, 21, 3))
            joints[..., 2] = 1
            joints[:, 0, 0, 0] = [.00, .01, .50, .51, .52]
            joints[:, 1, 0, 1] = .20
            valid = np.ones((5, 2), bool)
            filled = np.zeros_like(valid)
            filled[4, 0] = True
            valid[:, 1] = False
            identity = {"video_sha256": "a" * 64, "hand_side": ["left", "right"]}
            np.savez(base, **identity, source_frames=frames, joint_order="openpose",
                     world_joints=joints, valid=valid, filled=filled)
            anchored = {**identity, "registered_hands_sha256": sha256_file(base)}
            wrists = joints[:, :, 0].copy()
            wrists[2, 0, 2] += .10
            np.savez(body, **anchored, source_frames=frames[1:], wrist_world_m=wrists[1:],
                     valid=np.ones((4, 2), bool))
            np.savez(truth, **anchored, source_frames=frames, wrist_world_m=joints[:, :, 0],
                     valid=np.ones_like(valid))
            result = audit(base, body, truth)
            left = result["hands"]["left"]
            self.assertEqual(left["comparable_frames"], [11, 13, 14])
            self.assertEqual(left["body_vs_baseline_mm"]["max_source_frame"], 13)
            self.assertAlmostEqual(left["body_vs_reference_mm"]["max"], 100.0)
            self.assertEqual(left["baseline_vs_reference_mm"]["max"], 0.0)
            self.assertAlmostEqual(left["body_step_mm"]["p95"], np.hypot(10.0, 100.0))
            right = result["hands"]["right"]
            self.assertEqual(right["comparable_frames"], [])
            self.assertIsNone(right["body_vs_reference_mm"]["p95"])
            self.assertNotIn("body_vs_reference_mm", audit(base, body)["hands"]["left"])

            invalid = {"source_frames": frames[1:], "wrist_world_m": wrists[1:],
                       "valid": np.ones((4, 2), bool)}
            for override, error in (
                ({"registered_hands_sha256": "0" * 64}, "baseline SHA"),
                ({"video_sha256": "b" * 64}, "video SHA"),
                ({"hand_side": ["right", "left"]}, "hand_side"),
                ({}, "outside the baseline"),
            ):
                with self.subTest(error=error):
                    payload = {**anchored, **invalid, **override}
                    if not override:
                        payload["source_frames"] = [11, 12, 13, 14]
                    np.savez(body, **payload)
                    with self.assertRaisesRegex(ValueError, error):
                        audit(base, body)
