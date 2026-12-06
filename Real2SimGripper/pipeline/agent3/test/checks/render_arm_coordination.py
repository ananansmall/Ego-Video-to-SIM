"""Render measured and candidate R1 link frames from the release coordination check."""
import argparse
import json
import subprocess

import cv2
import h5py
import imageio_ffmpeg
import numpy as np
import pinocchio as pin

from check_release_view_ik import URDF


def render(episode, result, output):
    report = json.load(open(result))
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    names = list(model.names)[1:]
    indices = [names.index(k) for k in report["joint_order"]]
    with h5py.File(episode) as h:
        for key in ("episode_id", "pair_sha256", "trace_sha256"):
            if report[key] != str(h.attrs[key]):
                raise ValueError("episode mismatch: " + key)
        order = h["state/joint_names"].asstr()[:].tolist()
        q = h["state/q_actual"][:][:, [order.index(k) for k in names]]
        fps = float(h.attrs["playback_fps"])
    # Show each skeleton in two base-relative orthographic projections.
    paths = [[model.getFrameId(n) for n in ["torso_link4"] +
              [f"{side}_arm_link{j}" for j in range(1, 7)] + [f"{side}_gripper_link"]]
             for side in ("left", "right")]
    if any(k >= model.nframes for chain in paths for k in chain):
        raise ValueError("missing R1 arm link")
    frames = []
    for row in report["rows"]:
        nominal = q[row["replay_row"]]
        target = nominal.copy()
        target[indices] = row["both_rate_limited"]["q_rad"]
        skeletons = []
        for joints in (nominal, target):
            pin.framesForwardKinematics(model, data, joints)
            skeletons.append(np.array([[data.oMf[k].translation.copy() for k in chain] for chain in paths]))
        frames.append(skeletons)
    points = np.asarray(frames).reshape(-1, 3)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = 265 / max(np.ptp(points, axis=0).max(), 0.1)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "800x390", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", output]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for row, skeletons in zip(report["rows"], frames):
            img = np.full((390,800,3), 250, np.uint8)
            for n, (horiz,vert,label) in enumerate([(0,1,"Top  X/Y"),(1,2,"Front  Y/Z")]):
                cv2.putText(img,label,(25+400*n,50),0,0.65,(32,32,32),1,cv2.LINE_AA)
                for skel,color in zip(skeletons,[(28,28,28),(22,43,203)]):
                    for arm in skel:
                        xy = (arm[:,[horiz,vert]] - center[[horiz,vert]]) * [scale,-scale] + [200+400*n,200]
                        pix = np.rint(xy).astype(np.int32)
                        cv2.polylines(img,[pix],False,color,2,cv2.LINE_AA)
                        cv2.circle(img,tuple(pix[-1]),4,color,-1)
            phase = "release" if row["authorized_release"] else "lead-in"
            cv2.putText(img,"Measured (black) / kinematic candidate (red)",(15,22),0,0.6,(32,32,32),1,cv2.LINE_AA)
            cv2.putText(img,f"Execution {row['execution_frame']} | Source {row['source_frame']} | {phase} | base frame",(15,371),0,0.65,(32,32,32),1,cv2.LINE_AA)
            encoder.stdin.write(img.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("episode","result","output"):
        parser.add_argument(field)
    args = parser.parse_args()
    render(args.episode,args.result,args.output)
