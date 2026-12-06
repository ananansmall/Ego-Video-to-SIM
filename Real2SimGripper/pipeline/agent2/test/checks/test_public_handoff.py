"""Exercise the production registration and Stage 0 CLI on a tiny synthetic CPU recording."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
HAND = ROOT / "pipeline/agent2/hand"
sys.path.insert(0, str(HAND))
from run_vidihand2 import MANO_TO_OPENPOSE


class PublicHandoff(unittest.TestCase):
    def test_actual_producer_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp)/"upstream", Path(tmp)/"execution"
            for part in ("ef3r","vidihand2","ras","ras_map"):
                (run/part).mkdir(parents=True)
            n = 12
            video = run/"recording.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (32,32))
            self.assertTrue(writer.isOpened())
            for i in range(n):
                writer.write(np.full((32,32,3), i*10, np.uint8))
            writer.release()
            sha = hashlib.sha256(video.read_bytes()).hexdigest()
            f = np.arange(n)
            time = f/30
            v = np.ones((n,2), bool)
            T = np.tile(np.eye(4), (n,1,1))
            T[:, 0, 3] = .02*f
            K = np.tile([[36.,0.,16.],[0.,36.,16.],[0.,0.,1.]],(n,1,1))
            logits = np.ones((n,2,21), np.float32)
            tensor = torch.as_tensor
            ef = dict(video_sha256=sha, source_frame_indices=tensor(f), timestamps_sec=tensor(time),
                      camera_pose_metric_full=tensor(T), camera_pose_metric_valid_full=tensor(v[:,0].copy()),
                      hand_metric_valid_full=tensor(v), joint_contact_logits=tensor(logits).bfloat16(),
                      intrinsics_K_full=tensor(K), intrinsics_K_full_valid=tensor(v[:,0].copy()), image_size_hw=[32,32])
            ef_path = run/"ef3r/inference_output.pt"
            torch.save(ef, ef_path)
            j = np.zeros((n,2,21,3))
            j[...,2] = .5
            for side, sign in enumerate((-1.,1.)):
                j[:,side,:,1] = sign*.1
                j[:,side,0,0] = -.1
                j[:,side,4,1] -= sign*.02
                j[:,side,8,1] += sign*.02
            obs = run/"vidihand2/hand_observations.npz"
            hand = dict(video_sha256=sha, source_frames=f, timestamps_s=time, K=K, hand_side=["left","right"],
                        joint_order="openpose", hand_source="ViDiHand2", contact_source="EgoFound3R",
                        valid=v, joints_camera_m=j, contact_valid=v, contact_logits=logits, contact_candidate=v)
            np.savez(obs, **hand)
            np.savez(run/"vidihand2/prediction.npz", source_frame_ids=f, valid=v, joints3d=j[:,:,np.argsort(MANO_TO_OPENPOSE)])
            ras = run/"ras_map/ras_raw.npz"
            np.savez(ras, source_video_sha256=sha,source_frames=f,w2c=T[:,:3,:])
            alignment = run/"ras/coordinate_alignment.json"
            alignment.write_text(json.dumps({"source_video_sha256":sha,"R":np.eye(3).tolist(),"t":[0,0,0],"method_detail":{"method":"floor_only"}}))
            subprocess.run([sys.executable,HAND/"register_video_observations.py","--video",video,"--ef3r",ef_path,
                            "--hand-observations",obs,"--ras-map",ras,"--ras-alignment",alignment,"--out",run/"registration"],
                           check=True, capture_output=True)
            pack = dict(src_frames=f, video_fps=30.,playback_fps=30.,T_world_object=T,grip=np.zeros((n,2)),
                        base_se2=np.zeros((n,3)),object_observed=v[:,0],object_visible=v[:,0])
            for side, suffix in enumerate(("_left","")):
                target = np.tile(np.eye(4), (n,1,1))
                target[:,:3,3] = j[:,side,[4,8]].mean(1)-T[:,:3,3]
                pack["T_world_pad"+suffix] = target
                pack["hand_observed"+suffix] = v[:,side]
            trace = run/"targets.npz"
            np.savez(trace,**pack)
            cfg = run/"sample.json"
            cfg.write_text(json.dumps({"video":str(video),"retarget":{"trace_npz":str(trace),"object_id":"fixture"}}))
            base = [sys.executable, ROOT/"pipeline/video_to_r1.py","--video",video,"--config",cfg,"--out",out]
            def invoke(*args, expected=0):
                proc = subprocess.run(base+list(args), capture_output=True,text=True,
                                      env=dict(os.environ, EF3R_PY=sys.executable, R1_PY=sys.executable))
                self.assertEqual(proc.returncode, expected,proc.stdout+proc.stderr)
                return json.loads((out/".pipeline/summary.json").read_text())
            reference = run/"reference.npz"
            np.savez(reference, video_sha256=sha, source_frames=f, valid=v, joints_camera_m=j,
                     hand_side=["left","right"], joint_order="openpose", reference_source="independent fixture")
            self.assertEqual(invoke("--agent2-run",run,"--hand-reference",reference,"--stages","stage0_trace")["stages"]["stage0_trace"]["state"],"ran")
            self.assertEqual(invoke("--stages","stage0_trace")["stages"]["stage0_trace"]["state"],"skipped_identity_match")
            target = out/"stage0/stage0_trace.npz"
            with np.load(target, allow_pickle=False) as result:
                self.assertEqual(result["source_video_sha256"].item(),sha)
            manifest = run/"windows.json"
            manifest.write_text(json.dumps(dict(source_video_sha256=sha,stage0_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                windows=[dict(window_id="fixture",object_id="fixture",first_frame=3,last_frame=7,hand_side="right",contact_evidence_frames=[5])])))
            probe = [sys.executable,HAND/"handoff_checks.py","--run",run,"--video",video,"--stage","windows",
                     "--trace",target,"--windows",manifest]
            ok = subprocess.run(probe,text=True,capture_output=True)
            self.assertEqual(ok.returncode,0,ok.stdout+ok.stderr)
            # Reuse the execution folder and identity, then corrupt only the exported right-hand coordinates at F5.
            j[5,1,0,0] += .109
            np.savez(obs, **hand)
            rejected = invoke("--stages","stage0_trace","stage0_render",expected=1)
            self.assertEqual(rejected["stages"]["stage0_trace"]["checkpoint"], "observation")
            self.assertIn("F5 right",rejected["stages"]["stage0_trace"]["reason"])
            self.assertEqual(rejected["stages"]["stage0_render"]["state"],"not_run")
            j[5,1,0,0] -= .109
            j += [.1,0,0]
            np.savez(obs, **hand)
            np.savez(run/"vidihand2/prediction.npz", source_frame_ids=f, valid=v, joints3d=j[:,:,np.argsort(MANO_TO_OPENPOSE)])
            bias = invoke("--stages","stage0_trace",expected=1)
            self.assertIn("independent hand reference",bias["stages"]["stage0_trace"]["reason"])


if __name__ == "__main__":
    unittest.main()
