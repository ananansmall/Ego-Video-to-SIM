"""Compare two exact-source-row R1 replays with calibrated trajectory overlays."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

here = Path(__file__).resolve()
project = here.parents[5]
common = project/"examples/r1_multicontact"
sys.path.insert(0, str(common))
sys.path.insert(0, str(common/"runs/shared-time-20261117/trajectory_overlay"))
from replay_multicontact import _build_scene, rg, resolved_supports
from render_tracks import BLACK, RED, WHITE, AA, caption, marker, trail, writer
sys.path.insert(0, str(project/"scripts"))
from render_source_and_sim import mapped_source_images


def cameras(package):
    meta = json.loads((package/"geometry.json").read_text())
    supports = resolved_supports(package, meta["supports"])
    centers = np.array([item["center"] for item in supports.values()])
    center = centers.mean(axis=0)
    center[2] += float(meta.get("render_target_height_m", .5))
    scale = max(1., np.linalg.norm(centers[:, :2]-center[:2], axis=1).max()/.7)
    scene, robot = _build_scene(planar_base=True)
    views = []
    for name, fov, direction, u, v in (
        ("front", 51, [-1.55,-1.35,.95], 0, 0),
        ("side", 51, [1.68,-.39,.85], 480, 0),
        ("overhead", 54, [.03,-.10,2.10], 480, 360),
    ):
        cam = scene.add_camera(name, 480, 360, np.deg2rad(fov), .025, 30.)
        cam.entity.set_pose(rg.look_at_pose(center+scale*np.array(direction),center))
        k = np.asarray(cam.get_intrinsic_matrix())
        ext = np.asarray(cam.get_extrinsic_matrix())
        center_px = k @ (ext[:3,:3]@center+ext[:3,3])
        assert center_px[2]>0 and np.linalg.norm(center_px[:2]/center_px[2]-[240,180])<2
        views.append((k, ext, u, v))
    return views


def measured(trace, package):
    pair = np.load(package/"paired_targets.npz", allow_pickle=False)
    last = np.asarray(trace["source_frames"], int)
    i = np.searchsorted(pair["src_frames"], last)
    if not np.array_equal(pair["src_frames"][i], last):
        raise ValueError("Pair and replay frames do not agree")
    target = pair["T_world_pad"][i,:3,3]
    actual = trace["actual_pad"][:,:3,3]
    return np.stack((target, actual)), np.linalg.norm(actual-target,axis=1)*1000


def projected(tracks, views):
    for k, ext, u, v in views:
        camera = tracks@ext[:3,:3].T+ext[:3,3]
        image = (camera@k.T)[:,:,:2]/np.maximum(camera[:,:,2,None],.025)
        image[camera[:,:,2] <= .025] = np.nan
        yield image, u, v


def annotate(frame, overlay, i):
    if frame.shape != (720,960,3):
        raise ValueError("Unexpected four-view tile size")
    frame = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
    for positions,u,v in overlay:
        image = frame[v:v+360,u:u+480].copy()
        start = max(0,i-70)
        for xy, color in zip(positions, (BLACK,RED)):
            trail(image,xy[start:i+1],color,4,dashed=(color==BLACK))
        marker(image,positions[0,i],BLACK,5)
        marker(image,positions[1,i],RED,7)
        frame[v:v+360,u:u+480] = image
    return frame


def render(before_package, after_package, before, after, source, output, kinematic=False):
    a = np.load(before/"multicontact_trace.npz",allow_pickle=False)
    b = np.load(after/"multicontact_trace.npz",allow_pickle=False)
    frames = a["source_frames"]
    if (not np.array_equal(frames,b["source_frames"])
            or not np.array_equal(a["sim_time_s"],b["sim_time_s"])):
        raise ValueError("A/B must compare the same source rows at the same physics time")
    if not np.array_equal(a["source_time_frames"],b["source_time_frames"]):
        raise ValueError("A/B have different source timestamps")
    tracks_a,error_a = measured(a,before_package)
    tracks_b,error_b = measured(b,after_package)
    va=list(projected(tracks_a,cameras(before_package)))
    vb=list(projected(tracks_b,cameras(after_package)))
    source_rows=np.floor(a["source_time_frames"]+1e-8).astype(int)
    with imageio.get_reader(before/"four_views.mp4") as ra, \
         imageio.get_reader(after/"four_views.mp4") as rb, \
         writer(output,float(a["playback_fps"])) as video:
        for i, orig in enumerate(mapped_source_images(source,source_rows)):
            canvas=np.full((664,1712,3),22,np.uint8)
            im=cv2.cvtColor(np.asarray(orig),cv2.COLOR_RGB2BGR)
            s=min(388/im.shape[1],592/im.shape[0])
            im=cv2.resize(im,(round(s*im.shape[1]),round(s*im.shape[0])),interpolation=cv2.INTER_AREA)
            left=(396-im.shape[1])//2
            canvas[55:55+im.shape[0],left:left+im.shape[1]]=im
            for x, panel, label, err in (
                (400, annotate(ra.get_data(i), va,i), "BEFORE", error_a[i]),
                (1056,annotate(rb.get_data(i), vb,i), "AFTER", error_b[i]),
            ):
                canvas[49:535,x:x+648]=cv2.resize(panel,(648,486),interpolation=cv2.INTER_AREA)
                caption(canvas,f"{label}    pad error {err:.1f} mm",(x+12,31),.74)
                cv2.line(canvas,(x+14,568),(x+47,568),RED,5,AA)
                caption(canvas,"R1 GRIPPER FK" if kinematic else "ACTUAL GRIPPER",(x+57,573),.58)
                cv2.line(canvas,(x+270,568),(x+303,568),WHITE,7,AA)
                cv2.line(canvas,(x+270,568),(x+303,568),BLACK,4,AA)
                caption(canvas,"INPUT PAD TARGET",(x+313,573),.58)
            caption(canvas,f"SOURCE F{int(source_rows[i]):03d}  |  SIM {a['sim_time_s'][i]:.2f} s",(14,31),.55)
            if kinematic:
                caption(canvas,"KINEMATIC CHECK: fixed base and torso, recorded mug pose",(414,622),.60)
            video.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        assert i+1==len(frames)
    print(f"Rendered {len(frames)} identical timeline rows")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("before_package","after_package","before","after","source","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--kinematic",action="store_true")
    render(**vars(cli.parse_args()))
