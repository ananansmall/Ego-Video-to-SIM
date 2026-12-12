"""Offline regression tests for Stage1 relation batching; no API/GPU imports."""
import json
import unittest
from collections import defaultdict

from tools.stage1_relationship_batch import (
    build_relationship_batch_prompt,
    parse_relationship_batch_response,
    record_relationship_votes,
    relation_batch_size,
)


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    return text[start:end + 1] if start >= 0 and end > start else None


def fix_json(text):
    return text


class RelationshipBatchTests(unittest.TestCase):
    def test_prompt_keeps_each_frame_and_visibility_list_separate(self):
        prompt = build_relationship_batch_prompt([
            (41, ["cup", "table"], "FLOOR is VISIBLE; objects: cup, table"),
            (89, ["chair"], "FLOOR is NOT visible; object: chair"),
        ])
        self.assertIn("IMAGE 0 corresponds to source video frame #41", prompt)
        self.assertIn('["cup", "table"]', prompt)
        self.assertIn("IMAGE 1 corresponds to source video frame #89", prompt)
        self.assertIn('["chair"]', prompt)
        self.assertIn("FLOOR is VISIBLE; objects: cup, table", prompt)
        self.assertIn("FLOOR is NOT visible; object: chair", prompt)
        self.assertIn("Analyze every image independently", prompt)
        self.assertIn("standalone output-format instructions are replaced", prompt)

    def test_response_is_bound_by_request_order(self):
        raw = json.dumps({
            "0": {"relationships": {"cup": "supported by other objects"}},
            "1": {"relationships": {"chair": "supported by floor"}},
        })
        payloads = parse_relationship_batch_response(raw, 2, extract_json, fix_json)
        self.assertEqual(payloads, [
            {"cup": "supported by other objects"},
            {"chair": "supported by floor"},
        ])

    def test_missing_extra_or_empty_slots_are_rejected(self):
        cases = [
            {"0": {"relationships": {"cup": "supported by floor"}}},
            {
                "0": {"relationships": {"cup": "supported by floor"}},
                "1": {"relationships": {}},
            },
            {
                "0": {"relationships": {"cup": "supported by floor"}},
                "1": {"relationships": {"chair": "supported by floor"}},
                "2": {"relationships": {"lamp": "supported by floor"}},
            },
        ]
        for obj in cases:
            with self.subTest(obj=obj):
                self.assertIsNone(
                    parse_relationship_batch_response(
                        json.dumps(obj), 2, extract_json, fix_json
                    )
                )

    def test_votes_match_per_frame_plurality_counting(self):
        votes = defaultdict(lambda: defaultdict(int))
        valid = [
            "supported by floor",
            "supported by other objects",
            "attached to wall",
            "embedded in wall",
        ]
        record_relationship_votes(votes, {
            "cup": "supported by other objects",
            "chair": "supported by floor",
            "bad": "unknown",
        }, valid)
        record_relationship_votes(votes, {
            "cup": "supported by other objects",
        }, valid)
        self.assertEqual(dict(votes["cup"]), {"supported by other objects": 2})
        self.assertEqual(dict(votes["chair"]), {"supported by floor": 1})
        self.assertNotIn("bad", votes)

    def test_batch_size_default_override_and_disable(self):
        self.assertEqual(relation_batch_size("5"), 5)
        self.assertEqual(relation_batch_size("1"), 1)
        for value in ("0", "6", "invalid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                relation_batch_size(value)


if __name__ == "__main__":
    unittest.main()
