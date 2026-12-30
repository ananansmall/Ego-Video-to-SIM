"""Offline checks for the shared RAS viewer registry."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from view import render_case as rc


class RegistrationTest(unittest.TestCase):
    def test_stage_slots_and_run_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rc.subprocess, "run"):
            root = Path(tmp)
            registry = root / "cases.json"
            registry.write_text("[]")
            with patch.object(rc, "VIEW", root):
                for stage in ("stage3", "stage5", "mobrt_layout"):
                    media = root / (stage + ".gif")
                    media.write_bytes(b"fixture")
                    rc.register_case("trial", root / "first", None, {"mesh"},
                                     {"mesh": media}, stage, media)
                second = rc.register_case("trial", root / "second", None, set(), {})
            self.assertNotEqual(second, "trial")
            cases = json.loads(registry.read_text())
            self.assertEqual(len(cases), 2)
            self.assertEqual(set(cases["trial"]["media_sources"]),
                             {"stage3", "stage5", "mobrt_layout"})

    def test_reuse_miss_keeps_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "source.mp4"
            video.touch()
            cmd = ["render_case", "--case-id", "trial", "--run-dir", tmp,
                   "--source-video", str(video), "--mode", "mesh", "--reuse-existing"]
            with patch("sys.argv", cmd), patch.object(rc, "VIEW", root), \
                    patch.object(rc, "preflight_source", return_value=("test", {})), \
                    patch.object(rc, "register_case") as register:
                self.assertEqual(rc.main(), 0)
                register.assert_not_called()
            self.assertEqual(json.loads((root / "view/render_case.json").read_text())["status"],
                             "reuse_miss")
