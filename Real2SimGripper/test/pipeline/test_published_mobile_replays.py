"""Recompute the published five-case results using only files in this checkout."""
import hashlib
import json
from pathlib import Path
import unittest

from pipeline.agent3.test.checks.compare_geometry_replays import compare_physics

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "outputs/experiments/mobile-iteration-20261203/five"


class PublishedMobileReplays(unittest.TestCase):
    def test_readback_matches_frozen_inputs_and_published_results(self):
        manifest = json.loads((ROOT / "configs/mobile/mobile_suite.json").read_text())["cases"]
        published = json.loads((EVIDENCE / "summary.json").read_text())
        self.assertEqual(set(published), set(manifest))
        for case, spec in manifest.items():
            with self.subTest(case=case):
                modes = ("default", "always", "mesh")
                result = compare_physics([EVIDENCE / case / mode for mode in modes])
                expected = published[case]
                self.assertEqual(result["selected"], expected["selected"])
                self.assertEqual(result["equal"], expected["equal"])
                self.assertTrue(all(result["equal"].values()))
                pair = ROOT / spec["package"] / "paired_targets.npz"
                pair_sha = hashlib.sha256(pair.read_bytes()).hexdigest()
                self.assertEqual(pair_sha, spec["sha256"]["pair"])
                for mode in modes:
                    record = result[mode]
                    self.assertEqual(record["pair_sha256"], pair_sha)
                    for key, value in expected[mode].items():
                        if isinstance(value, float):
                            self.assertAlmostEqual(record[key], value, places=8)
                        else:
                            self.assertEqual(record[key], value)
                    self.assertEqual(record.keys(), expected[mode].keys())


if __name__ == "__main__":
    unittest.main()
