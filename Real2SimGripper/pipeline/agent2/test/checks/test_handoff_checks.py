"""CPU contracts for the original-video handoff. All coordinates in these fixtures are synthetic."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

HAND = Path(__file__).resolve().parents[2] / "hand"
sys.path.insert(0, str(HAND))
from handoff_checks import check_hand_motion, check_reference, check_observations, check_registration, check_stage0, check_windows
from run_vidihand2 import MANO_TO_OPENPOSE
from source_video import verify_source_video


class HandoffChecks(unittest.TestCase):
    def setUp(self):
        self.frames = np.arange(101, 113)
        self.time = np.arange(12) / 30
        self.valid = np.ones((12, 2), bool)
        self.hand = np.zeros((12, 2, 21, 3))
        self.hand[..., 2] = 0.5
        for side, sgn in enumerate((-1, 1)):
            self.hand[:, side, :, 1] = sgn * .15
            self.hand[:, side, 0, 0] = -.10
            self.hand[:, side, 4, 1] -= .02 * sgn
            self.hand[:, side, 8, 1] += .02 * sgn
        self.obs = dict(source_frames=self.frames, timestamps_s=self.time, joint_order="openpose",
                        video_sha256="vid", hand_side=["left", "right"], hand_source="ViDiHand2",
                        contact_source="EgoFound3R", valid=self.valid, contact_valid=self.valid.copy(),
                        contact_candidate=self.valid.copy(), joints_camera_m=self.hand)
        self.native = dict(source_frame_ids=self.frames, valid=self.valid.copy(),
                           joints3d=self.hand[:, :, np.argsort(MANO_TO_OPENPOSE)].copy())
        self.registered = dict(self.obs, filled=np.zeros_like(self.valid), world_joints=self.hand.copy())
        self.trace = dict(src_frames=self.frames, spatial_scale_factor=1.5)
        for side, suffix in enumerate(("_left", "")):
            poses = np.tile(np.eye(4), (12, 1, 1))
            poses[:, :3, 3] = 1.5 * (self.hand[:, side, 4] + self.hand[:, side, 8]) / 2
            self.trace["T_world_pad" + suffix] = poses
            self.trace["hand_observed" + suffix] = self.valid[:, side].copy()

    def test_native_coordinates_and_masks(self):
        counts = check_observations(self.obs, "vid", self.native)
        self.assertEqual(counts["observed_by_side"], [12, 12])
        self.obs["joints_camera_m"] = self.hand.copy()
        self.obs["joints_camera_m"][5] = self.hand[5, ::-1]
        with self.assertRaisesRegex(ValueError, "F106 left"):
            check_observations(self.obs, "vid", self.native)

    def test_stage0_flags_tool_flip_and_translation_on_exact_source_frames(self):
        stats = {}
        check_stage0(self.registered, self.trace, "vid", stats)
        self.assertAlmostEqual(stats["by_side"]["right"]["position_mm"]["maximum"], 0)
        self.trace["T_world_pad_left"][5, :3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        self.trace["T_world_pad"][7, 0, 3] += .109
        with self.assertRaisesRegex(ValueError, r"left orientation_deg F106: 90.*right position_mm F108: 109"):
            check_stage0(self.registered, self.trace, "vid", stats)

    def test_common_mode_spike_and_persistent_bias(self):
        source = self.hand.copy()
        self.hand[5, 0, :, 0] += .5
        with self.assertRaisesRegex(ValueError, "F106 left.*500.0 mm"):
            check_hand_motion(self.obs)
        self.valid[4, 0] = False
        check_hand_motion(self.obs)  # An unobserved neighbour cannot support the spike test.
        self.valid[4, 0] = True
        self.hand[:] = source + [0.1, 0, 0]
        check_hand_motion(self.obs)  # Constant offsets require independent evidence.
        ref = dict(self.obs, joints_camera_m=source,reference_source=np.array("independent fixture"))
        result = {}
        with self.assertRaisesRegex(ValueError, "F101 mean joint error 100.0 mm"):
            check_reference(self.obs, ref, "vid", result)
        self.hand[:] = source
        check_reference(self.obs, ref, "vid", result)
        self.assertEqual(result["reference"]["by_side"]["left"]["compared"],12)

    def test_missing_side_never_becomes_an_observation(self):
        self.valid[:, 0] = False
        with self.assertRaisesRegex(ValueError, "left observed mask F101"):
            check_stage0(self.registered, self.trace, "vid", {})
        del self.trace["T_world_pad_left"]
        stats = {}
        check_stage0(self.registered, self.trace, "vid", stats)
        self.assertEqual(stats["by_side"]["left"], {"observed": 0})

    def test_contact_anchor_side_and_validity(self):
        window = dict(window_id="A", object_id="cup", hand_side="right", contact_evidence_frames=[108])
        self.assertEqual(check_windows(self.registered, [window])[0]["anchors"], [108])
        self.registered["contact_candidate"][7, 1] = False
        with self.assertRaisesRegex(ValueError, "right F108"):
            check_windows(self.registered, [window])

    def test_historical_cache_requires_source_and_output_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, ef = root / "renamed.mp4", root / "ef3r/inference_output.pt"
            ef.parent.mkdir()
            video.write_bytes(b"movie")
            ef.write_bytes(b"estimator output")
            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "lacks"):
                verify_source_video(video, {}, ef, require_digest=True)
            receipt = {"stage":"ef3r","inputs":{"video":{"sha256":digest(video)}},
                       "outputs":{ef.name:{"sha256":digest(ef)}}}
            (root/".pipeline").mkdir()
            (root/".pipeline/ef3r.identity.json").write_text(json.dumps(receipt))
            self.assertEqual(verify_source_video(video, {}, ef, require_digest=True), digest(video))
            ef.write_bytes(b"another output")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_source_video(video, {}, ef, require_digest=True)

    def test_world_registration_against_independent_ras_cameras(self):
        frames, v = self.frames, self.valid
        n = len(frames)
        ef_cam = np.tile(np.eye(4), (n,1,1))
        ef_cam[:, :3, 3] = np.arange(n)[:,None] * [.03, -.05, .01]
        rot = Rotation.from_euler("x", 35, degrees=True).as_matrix()
        shift, scale = np.array([.25, -.1, .04]), 2.
        world = np.tile(np.eye(4), (n,1,1))
        world[:, :3, :3] = rot
        world[:, :3, 3] = -ef_cam[:, :3, 3] @ rot.T + shift/scale
        gravity = np.eye(4)
        gravity[:3,:3] = Rotation.from_euler("y", 12, degrees=True).as_matrix()
        gravity[:3,3] = [-.11,.025,.14]
        ras_world = world.copy()
        ras_world[:, :3, 3] *= scale
        ras = np.linalg.inv(ras_world) @ gravity
        hands = dict(self.registered, world_joints=self.hand @ rot.T + world[:,None,None,:3,3])
        ef = dict(source_frame_indices=frames, timestamps_sec=self.time, camera_pose_metric_full=ef_cam,
                  camera_pose_metric_valid_full=v[:,0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("registration", "ras", "ras_map"):
                (root/d).mkdir()
            report = dict(accepted=True, limits=[50.,8.], heldout_p95_mm=0., heldout_p95_deg=0.,
                          R_ef_to_ras=rot.tolist(),scale_ef_m_to_ras=scale,t_ef_to_ras=shift.tolist(),
                          source_frames=frames.tolist(), heldout_frames=frames[::4].tolist())
            (root/"registration/registration.json").write_text(json.dumps(report))
            (root/"ras/coordinate_alignment.json").write_text(json.dumps(dict(source_video_sha256="vid",R=gravity[:3,:3].tolist(),t=gravity[:3,3].tolist())))
            raw = root/"ras_map/ras_raw.npz"
            np.savez(raw,source_video_sha256="vid",source_frames=frames,w2c=ras)
            np.savez(root/"registration/registered_cameras.npz",source_frames=frames, timestamps_s=self.time,
                     video_sha256="vid", valid=v[:,0], T_world_camera=world)
            hp = root/"registration/registered_hands.npz"
            np.savez(hp,**hands)
            def audit():
                return check_registration(root,self.obs,ef,{"contact_candidate": self.obs["contact_candidate"]},"vid")
            self.assertLess(audit()["max_joint_residual_mm"], 1e-8)
            hands["world_joints"][3,1,5,0] += .109
            np.savez(hp,**hands)
            with self.assertRaisesRegex(ValueError, "F104 right: 109"):
                audit()
            np.savez(raw,source_video_sha256="another-video",source_frames=frames,w2c=ras)
            with self.assertRaisesRegex(ValueError, "ras_map source video"):
                audit()
            ras[4,0,3] += .20
            np.savez(raw,source_video_sha256="vid",source_frames=frames,w2c=ras)
            with self.assertRaisesRegex(ValueError, "RAS holdout disagrees"):
                audit()


if __name__ == "__main__":
    unittest.main()
