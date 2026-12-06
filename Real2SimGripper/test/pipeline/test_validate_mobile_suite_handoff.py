import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pipeline.validate_mobile_suite as validator


class HandoffGateTests(unittest.TestCase):
    def make_case(self, root):
        root = Path(root)
        stage0 = root / "stage0.npz"
        np.savez(stage0, src_frames=np.array([31, 33], dtype=np.int64))
        video = root / "source.mp4"
        package = root / "package"
        video.write_bytes(b"video")
        package.mkdir()
        (package / "paired_targets.npz").write_bytes(b"pair")
        (package / "geometry.json").write_text("{}")
        return {"stage0": str(stage0), "package": str(package), "video": str(video)}

    def test_input_check_reports_cases_after_a_missing_video(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            spec = self.make_case(root)
            (root / "package/geometry.json").write_text('{"objects": {}, "supports": {}}')
            manifest = root / "suite.json"
            manifest.write_text(json.dumps({"cases": {
                "missing": dict(spec, video=str(root / "missing.mp4")), "ready": spec}}))
            cmd = [sys.executable, validator.__file__, str(manifest)]
            checked = subprocess.run(cmd + ["--check-inputs"], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 2)
            self.assertIn("missing: FAIL: missing video", checked.stderr)
            self.assertIn("ready: 0 geometry asset files checked", checked.stdout)
            out = root / "output"
            entry = Path(validator.__file__).with_name("run_mobile_suite.sh")
            env = dict(os.environ, R1_SUITE_MANIFEST=str(manifest), R1_RUN_ROOT=str(out),
                       R1_PY=sys.executable)
            run = subprocess.run(["bash", str(entry), "physics", "1"], env=env,
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertFalse(out.exists())

    def args(self, out, **overrides):
        values = dict(phase="both", out=Path(out), plan_camera_stance=False,
                      follow_camera=False, runner_args="", regression_replay=False)
        values.update(overrides)
        return SimpleNamespace(**values)

    def make_promotion_evidence(self, root):
        root = Path(root)
        spec = self.make_case(root)
        package = Path(spec["package"])
        stage0, video = Path(spec["stage0"]), Path(spec["video"])
        case = root / "case"
        preflight = case / "preflight"
        preflight.mkdir(parents=True)
        windows_dir = root / "windows"
        windows_dir.mkdir()
        world = windows_dir / "world.json"
        world.write_text(json.dumps({"object_id_aliases": {"c": "carton"}}))
        windows_path = windows_dir / "windows.json"
        events_path = root / "events.json"
        stations_path = root / "contact_stations.json"
        approval_path = root / "station_approval.json"
        qkeys = [f"{group}_joint_{i}_rad" for group, count in (("right_arm", 6), ("torso", 4))
                 for i in range(1, count + 1)]
        basekeys = ["base_fk_x_m", "base_fk_y_m", "base_fk_yaw_rad"]
        csv_path = preflight / "stage0_0_frame_errors.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_frame", *basekeys, *qkeys])
            writer.writeheader()
            for frame in (31, 33):
                writer.writerow({"source_frame": frame, "base_fk_x_m": 0.25,
                                 "base_fk_y_m": -0.5, "base_fk_yaw_rad": 0.3,
                                 **{key: 0.0 for key in qkeys}})
        stations = [{"ranges": [[31, 33]], "base": [0.25, -0.5, 0.3],
                     "evidence": [{"source_frame": 31, "in_frustum": False, "gap_mm": 5.0}]}]
        stations_path.write_text(json.dumps(stations))
        windows = {"source_video_sha256": validator.digest(video),
                   "stage0_sha256": validator.digest(stage0),
                   "template_pair_sha256": validator.digest(package / "paired_targets.npz"),
                   "world_registration_evidence": "world.json",
                   "world_registration_sha256": validator.digest(world),
                   "object_id_aliases": {"c": "carton"},
                   "windows": [{"window_id": "pick", "object_id": "carton",
                                "hand_side": "right", "source_frames": [31, 33]}]}
        windows_path.write_text(json.dumps(windows))
        events_path.write_text(json.dumps({"source_video_sha256": validator.digest(video)}))
        metrics = {"mode": "kinematic_only", "stage": "0.0",
                   "trace_sha256": validator.digest(stage0),
                   "package_sha256": validator.digest(package / "paired_targets.npz"),
                   "source_frames_are_sampled": False, "frames_requested": 2,
                   "frames_rendered": 2, "source_frame_first_last": [31, 33],
                   "pad_fk_position_error_mm": {"p95": 4.6, "max": 4.9},
                   "pad_fk_orientation_error_deg": {"p95": 6.7, "max": 6.9},
                   "preflight": {"negative_body_proxy_clearance_rows": 0}}
        metrics_path = preflight / "stage0_0_render_metrics.json"
        metrics_path.write_text(json.dumps(metrics))
        approval = {"status": "accepted", "approved_station_indices": [0],
                    "initial": {"station_id": "initial", "source_frame": 31,
                                "base_world_se2": [0.25, -0.5, 0.3],
                                "arm_joints_rad": [0.0] * 10}}
        approval["sha256"] = {
            "source_video": validator.digest(video),
            "stage0_trace": validator.digest(stage0),
            "preflight_metrics": validator.digest(metrics_path),
            "stage0_0_csv": validator.digest(csv_path),
            "contact_stations": validator.digest(stations_path),
            "stage1_template_pair": validator.digest(package / "paired_targets.npz"),
            "contact_windows": validator.digest(windows_path),
            "execution_events": validator.digest(events_path),
        }
        approval_path.write_text(json.dumps(approval))
        spec["promotion"] = {"retarget_package": str(package),
                              "contact_windows": str(windows_path),
                              "execution_events": str(events_path),
                              "station_approval": str(approval_path),
                              "contact_stations": str(stations_path)}
        return spec, case, metrics, metrics_path, approval, approval_path, csv_path, stations_path

    def test_preflight_camera_is_opt_in_and_uses_registered_track(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.make_case(root)
            spec["registered_cameras"] = str(root / "registered.npz")
            out = root / "out"
            out.mkdir()
            for active in (False, True):
                with patch.object(validator, "run_command", return_value=0) as run:
                    validator.validate_case(str(active), spec, self.args(out, phase="preflight", follow_camera=active))
                command = run.call_args.args[0]
                self.assertEqual(str(command[command.index("--source-cameras") + 1]), spec["registered_cameras"])
                self.assertEqual("--follow-camera" in command, active)

    def test_both_never_falls_through_to_frozen_pair_after_pass_or_failure(self):
        for preflight_exit in (0, 1):
            with self.subTest(preflight_exit=preflight_exit), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                spec = self.make_case(root)
                out = root / "out"
                out.mkdir()
                calls = []
                with patch.object(validator, "run_command",
                                  side_effect=lambda command, log: calls.append(command) or preflight_exit):
                    result = validator.validate_case("case", spec, self.args(out))
                self.assertEqual(len(calls), 1)
                blockers = " ".join(result["promotion_blockers"])
                self.assertIn("historical", blockers)
                if preflight_exit:
                    self.assertIn("Stage 0.0 exited with status 1", blockers)
                expected = "blocked_preflight" if preflight_exit else "blocked_unverified"
                self.assertEqual(result["execution_status"], expected)
                self.assertNotIn("physics_pipeline_exit", result)

    def test_historical_pair_requires_and_records_explicit_regression(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self.make_case(root)
            out = root / "out"
            out.mkdir()
            calls = []
            def fake_run(command, log):
                calls.append(command)
                return 1 if len(calls) == 1 else 0
            with patch.object(validator, "run_command", side_effect=fake_run):
                result = validator.validate_case(
                    "case", spec, self.args(out, regression_replay=True))
            self.assertEqual(len(calls), 2)
            self.assertEqual(result["execution_status"], "historical_regression_replay")
            self.assertEqual(result["physics_pipeline_exit"], 0)
            self.assertIn(str(Path(spec["package"])), list(map(str, calls[-1])))

    def test_accepted_receipt_binds_sparse_trace_station_q_and_numeric_residuals(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, case, metrics, metrics_path, approval, approval_path, csv_path, stations_path = \
                self.make_promotion_evidence(temp)
            blockers, accepted = validator.promotion_blockers(
                spec, case, Path(spec["stage0"]), Path(spec["video"]), Path(spec["package"]),
                None, self.args(temp), 0)
            self.assertEqual(blockers, [])
            self.assertEqual(accepted["stage0_csv"], csv_path)
            # Sparse source-frame IDs and an unobserved camera view do not invalidate a checked station.
            metrics["pad_fk_position_error_mm"]["p95"] = 30.1
            metrics_path.write_text(json.dumps(metrics))
            approval["sha256"]["preflight_metrics"] = validator.digest(metrics_path)
            approval_path.write_text(json.dumps(approval))
            blockers, _ = validator.promotion_blockers(
                spec, case, Path(spec["stage0"]), Path(spec["video"]), Path(spec["package"]),
                None, self.args(temp), 0)
            self.assertTrue(any("position residual exceeds" in item for item in blockers))
            metrics["pad_fk_position_error_mm"]["p95"] = 4.6
            metrics_path.write_text(json.dumps(metrics))
            approval["sha256"]["preflight_metrics"] = validator.digest(metrics_path)
            approval_path.write_text(json.dumps(approval))

            stations = json.loads(stations_path.read_text())
            original_stations = json.loads(json.dumps(stations))
            stations[0]["base"][0] += 0.01
            stations_path.write_text(json.dumps(stations))
            approval["sha256"]["contact_stations"] = validator.digest(stations_path)
            approval_path.write_text(json.dumps(approval))
            blockers, _ = validator.promotion_blockers(
                spec, case, Path(spec["stage0"]), Path(spec["video"]), Path(spec["package"]),
                None, self.args(temp), 0)
            self.assertTrue(any("does not hold the approved station" in item for item in blockers))
            stations_path.write_text(json.dumps(original_stations))
            approval["sha256"]["contact_stations"] = validator.digest(stations_path)

            original_csv = csv_path.read_bytes()
            with csv_path.open(newline="") as stream:
                changed_rows = list(csv.DictReader(stream))
            qkey = "right_arm_joint_1_rad"
            changed_rows[0][qkey] = "0.01"
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=changed_rows[0].keys())
                writer.writeheader()
                writer.writerows(changed_rows)
            approval["sha256"]["stage0_0_csv"] = validator.digest(csv_path)
            approval_path.write_text(json.dumps(approval))
            blockers, _ = validator.promotion_blockers(
                spec, case, Path(spec["stage0"]), Path(spec["video"]), Path(spec["package"]),
                None, self.args(temp), 0)
            self.assertTrue(any("initial base/joint seed differs" in item for item in blockers))
            csv_path.write_bytes(original_csv)
            approval["sha256"]["stage0_0_csv"] = validator.digest(csv_path)
            approval_path.write_text(json.dumps(approval))
            with csv_path.open("a") as stream:
                stream.write("34,0.25,-0.5,0.3," + ",".join(["0"] * 10) + "\n")
            blockers, _ = validator.promotion_blockers(
                spec, case, Path(spec["stage0"]), Path(spec["video"]), Path(spec["package"]),
                None, self.args(temp), 0)
            self.assertTrue(any("stage0_0_csv SHA-256" in item for item in blockers))

    def test_valid_left_targets_require_covered_passing_fk(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, case, metrics, metrics_path, approval, approval_path, *_ = self.make_promotion_evidence(temp)
            stage0 = Path(spec["stage0"])
            np.savez(stage0, src_frames=np.array([31, 33]), T_world_pad_left=np.tile(np.eye(4), (2, 1, 1)),
                     left_pad_valid=np.array([False, True]))
            for left, message in [(None, "left FK evidence"),
                                  ({"left_fk_valid_rows": 1, "left_target_to_fk_mm": {"p95": 1., "max": 1.},
                                    "left_target_to_fk_deg": {"p95": 95., "max": 115.}}, "left SO(3) orientation residual")]:
                with self.subTest(message=message):
                    metrics["bimanual"] = left
                    metrics_path.write_text(json.dumps(metrics))
                    blockers, _ = validator.promotion_blockers(
                        spec, case, stage0, Path(spec["video"]), Path(spec["package"]), None, self.args(temp), 0)
                    self.assertTrue(any(message in b for b in blockers))

    def test_stage2_pair_may_equal_stage1_when_identity_chain_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stage1_pair = root / "stage1-pair.npz"
            stage2_pair = root / "stage2-pair.npz"
            seed = root / "seed.npz"
            csv_path = root / "track.csv"
            stage1_pair.write_bytes(b"same pair")
            stage2_pair.write_bytes(b"same pair")
            seed.write_bytes(b"accepted initial q")
            csv_path.write_bytes(b"accepted complete q track")
            stage1 = {"pair_sha256": validator.digest(stage1_pair)}
            handoff = {"native_pair_sha256": validator.digest(stage1_pair),
                       "pair_sha256": validator.digest(stage2_pair),
                       "execution_handoff": {"seed_sha256": validator.digest(seed),
                                             "stage0_ik_csv_sha256": validator.digest(csv_path)}}
            self.assertTrue(validator.valid_stage2_handoff(
                stage1, stage1_pair, handoff, stage2_pair, seed, csv_path))
            handoff["execution_handoff"]["stage0_ik_csv_sha256"] = "0" * 64
            self.assertFalse(validator.valid_stage2_handoff(
                stage1, stage1_pair, handoff, stage2_pair, seed, csv_path))


if __name__ == "__main__":
    unittest.main()
