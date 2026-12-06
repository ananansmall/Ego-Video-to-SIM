"""Small, offline contract checks. These fixtures do not exercise the estimators."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]


class InputReceipts(unittest.TestCase):
    def test_sparse_object_track_requires_matching_source_and_object(self):
        sys.path.insert(0, str(ROOT))
        from pipeline.agent3.stage0.stage0_trace import build_trace

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            video = d / "source"
            video.write_bytes(b"sample")
            poses = np.tile(np.eye(4), (3, 1, 1))
            trace = d / "target.npz"
            np.savez(trace, src_frames=np.arange(3), video_fps=30., playback_fps=30.,
                     T_world_pad=poses, grip=np.zeros((3, 2)), T_world_object=poses,
                     base_se2=np.zeros((3, 3)), object_ids=["box"]*3,
                     object_visible=[True]*3, object_observed=[True]*3, hand_observed=[True]*3)
            path = d / "object.npz"
            config = {"video": str(video), "retarget": {
                "trace_npz": str(trace), "object_track": {"pair_npz": str(path)}}}
            sparse = dict(src_frames=np.array([0, 2], dtype=np.uint32), source_anchor_frames=[0, 2],
                          T_world_object=poses[[0, 2]].copy(), source_video_sha256=hashlib.sha256(b"sample").hexdigest(),
                          object_ids=["box", "box"])
            np.savez(path, **sparse)
            assembled, _ = build_trace(config)
            np.testing.assert_array_equal(assembled["object_unavailable"], [False, True, False])
            for field, wrong, message in (("object_ids", ["box", "cup"], "object ID mismatch"),
                                          ("source_video_sha256", "wrong", "source video mismatch"),
                                          ("src_frames", np.array([2, 0], dtype=np.uint32), "source frames")):
                np.savez(path, **dict(sparse, **{field: wrong}))
                with self.assertRaisesRegex(ValueError, message):
                    build_trace(config)

    def test_scaled_camera_joins_the_same_world_as_the_hand_object_and_pair(self):
        sys.path[:0] = [str(ROOT), str(ROOT / "pipeline/agent3/stage0"),
                        str(ROOT / "pipeline/agent3/stage1")]
        from pipeline.agent3.stage0.stage0_spatial import load_source_cameras, prepare_scaled_assets
        from pipeline.agent3.stage1.merge_agile_contact_windows import from_stage0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "box.obj").write_text("v 0 0 0\nv 0.08 0 0\nv 0 0.03 0\nf 1 2 3\n")
            (source / "geometry.json").write_text(json.dumps({
                "objects": {"box": {"mesh": "box.obj", "mass_kg": .1}},
                "supports": {"pickup": {"center": [0, 0, .8], "half_extents": [.5, .3]}},
            }))
            frames = np.array([10, 12])
            camera = np.tile(np.eye(4), (2, 1, 1))
            camera[:, :3, 3] = [[.2, -.1, 1.2], [.4, -.2, 1.3]]
            hand = camera.copy()
            hand[:, :3, 3] += [.1, .04, 1.]
            obj = hand.copy()
            obj[:, 0, 3] += .02
            trace = dict(src_frames=frames, video_fps=30., base_yaw_convention="world",
                         T_world_pad=hand, T_world_object=obj, base_se2=np.zeros((2, 3)),
                         head_reference_pose=camera.copy(), head_reference_world=True,
                         head_reference_valid=np.ones(2, bool),
                         hand_observed=np.ones(2, bool), object_observed=np.ones(2, bool),
                         grip=np.full((2, 2), .025), object_ids=np.repeat("box", 2))
            scaled = root / "scaled"
            prepare_scaled_assets(trace, dict(asset_package=source, anchor_support="pickup",
                                              target_support_height_m=1.2, evidence="test fixture"), scaled)
            frozen = root / "stage0.npz"
            np.savez(frozen, **trace)
            template = dict(src_frames=frames, video_fps=30., object_ids=trace["object_ids"],
                            support_ids=np.repeat("pickup", 2), grip_states=np.zeros(2, int))
            pair = from_stage0(frozen, template, {"stage0_base_yaw_convention": "world"})
            self.assertAlmostEqual(float(pair["spatial_scale_factor"]), 1.5)
            path = root / "camera.npz"
            np.savez(path, source_frames=frames, video_sha256="sample", T_world_camera=camera)
            joined, valid, world = load_source_cameras(path, frames, "sample", spatial=pair)
            self.assertTrue(world and valid.all())
            np.testing.assert_allclose(joined, trace["head_reference_pose"])
            np.testing.assert_array_equal(joined[:, :3, :3], camera[:, :3, :3])
            np.testing.assert_array_equal(pair["grip"], np.full((2, 2), .025))
            for before, after in ((hand, pair["T_world_pad"]), (obj, pair["T_world_object"])):
                original = np.linalg.solve(camera, before)[:, :3, 3]
                actual = np.linalg.solve(joined, after)[:, :3, 3]
                np.testing.assert_allclose(actual[:, :2] / actual[:, 2, None],
                                           original[:, :2] / original[:, 2, None])
            legacy = {"spatial_geometry_sha256": pair["spatial_geometry_sha256"]}
            geometry = json.loads((scaled / "geometry.json").read_text())
            self.assertAlmostEqual(geometry["supports"]["pickup"]["center"][2], 1.2)
            self.assertIn("v 0.12 0 0", (scaled / "box.obj").read_text())
            np.testing.assert_allclose(load_source_cameras(path, frames, "sample",
                                                          spatial=legacy, geometry=geometry)[0], joined)
            with self.assertRaisesRegex(ValueError, "scale differs"):
                load_source_cameras(path, frames, "sample", spatial=dict(pair, spatial_scale_factor=2.),
                                    geometry=geometry)
            np.savez(path, source_frames=frames, video_sha256="sample", T_world_camera=joined, **legacy)
            np.testing.assert_allclose(load_source_cameras(path, frames, "sample", spatial=pair)[0], joined)
            with self.assertRaisesRegex(ValueError, "different scaled world"):
                load_source_cameras(path, frames, "sample", spatial={"spatial_geometry_sha256": "wrong"})
            np.savez(path, source_frames=frames, video_sha256="sample", T_ras_camera=camera)
            poses, _, world = load_source_cameras(path, frames, "sample", spatial=pair)
            self.assertFalse(world)
            np.testing.assert_array_equal(poses, camera)

    def test_scene_accepts_rigid_registration_rejects_mirror(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            trimesh.Scene(trimesh.creation.box()).export(str(d / "final_scene.glb"))
            for sign, expected in ((1, True), (-1, False)):
                data = {"alignment_stage": "fixture", "R": np.diag([sign, 1, 1]).tolist(),
                        "t": [0, 0, 0]}
                (d / "coordinate_alignment.json").write_text(json.dumps(data))
                run = subprocess.run([sys.executable, ROOT / "pipeline/agent1/test/checks/check_scene.py", d],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode == 0, expected, run.stderr)

    def test_hand_timeline_checks_unsigned_frames_and_hand_sides(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            video = d / "source"
            video.write_bytes(b"identity fixture only")
            observations = d / "observations.npz"
            for frames, sides, expected in (([0, 1], ["left", "right"], True),
                                             ([1, 0], ["left", "right"], False),
                                             ([0, 0], ["left", "right"], False),
                                             ([0, 1], ["right", "left"], False)):
                np.savez(observations, video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                         hand_side=sides, source_frames=np.array(frames, dtype=np.uint32),
                         timestamps_s=[0., .1], joints_camera_m=np.zeros((2, 2, 21, 3)),
                         valid=np.array([[False, True], [False, True]]),
                         contact_candidate=np.zeros((2, 2), bool), contact_valid=np.zeros((2, 2), bool))
                run = subprocess.run([sys.executable, ROOT / "pipeline/agent2/test/checks/check_observations.py",
                                      video, observations], capture_output=True, text=True)
                self.assertEqual(run.returncode == 0, expected, (frames, sides, run.stderr))


if __name__ == "__main__":
    unittest.main()
