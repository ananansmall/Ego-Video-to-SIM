"""Render calibrated HOT3D tracks and overlay measured R1 tracks on saved SAPIEN views."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import tarfile

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[5]
RED = (40, 45, 245)
CYAN = (245, 212, 28)
YELLOW = (0, 218, 255)
BLACK = (20, 20, 20)
WHITE = (248, 248, 248)
AA = cv2.LINE_AA


def point(xy):
    return tuple(np.rint(xy).astype(int))


def caption(frame, value, xy, scale=.56, color=WHITE):
    cv2.putText(frame, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 4, AA)
    cv2.putText(frame, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, AA)


def marker(canvas, xy, color, size=6):
    if np.isfinite(xy).all():
        cv2.circle(canvas, point(xy), size+2, WHITE, -1, AA)
        cv2.circle(canvas, point(xy), size, BLACK, -1, AA)
        cv2.circle(canvas, point(xy), size-2, color, -1, AA)


def trail(canvas, xy, color, thickness=4, dashed=False):
    valid = np.isfinite(xy).all(1)
    idx = np.flatnonzero(valid[:-1] & valid[1:])
    border = WHITE if color == BLACK else BLACK
    if dashed:
        idx = idx[(idx//2) % 2 == 0]
    for width, ink in ((thickness+3, border), (thickness, color)):
        for i in idx:
            cv2.line(canvas, point(xy[i]), point(xy[i+1]), ink, width, AA)


def world_to_camera(points, transform):
    q = transform["quaternion_wxyz"]
    rot = Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])
    return rot.inv().apply(points-transform["translation_xyz"])


def fisheye_pixel(points, camera, out_size):
    """FISHEYE624, using the Aria RGB calibration in the source clip."""
    cal = camera["calibration"]
    if not cal["projection_model_type"].endswith(".FISHEYE624"):
        raise ValueError("unexpected camera model")
    cam = world_to_camera(points, camera["T_world_from_camera"])
    radius = np.linalg.norm(cam[:, :2], axis=1)
    theta = np.arctan2(radius, cam[:, 2])
    f, cx, cy, *dist = cal["projection_params"]
    radial = np.polynomial.polynomial.polyval(theta**2, np.r_[1., dist[:6]])
    x, y = (cam[:, :2] * (theta*radial/np.maximum(radius, 1e-12))[:, None]).T
    rr = x*x+y*y
    p1, p2, s1, s2, s3, s4 = dist[6:]
    u = f*(x+2*p2*x*y+p1*(rr+2*x*x)+s1*rr+s2*rr*rr)+cx
    v = f*(y+2*p1*x*y+p2*(rr+2*y*y)+s3*rr+s4*rr*rr)+cy
    width, height = cal["image_width"], cal["image_height"]
    pixels = np.column_stack(((height-.5-v)*out_size/height-.5, (u+.5)*out_size/width-.5))
    valid = np.isfinite(pixels).all(1) & (theta <= cal["max_solid_angle"])
    pixels[~valid] = np.nan
    return pixels


def writer(path, fps):
    return imageio.get_writer(path, fps=fps, macro_block_size=8, quality=8,
                              ffmpeg_log_level="error", ffmpeg_params=["-threads", "2", "-movflags", "+faststart"])


def overview(tracks, row, axes):
    panel = np.full((341, 504, 3), 249, np.uint8)
    merged = np.concatenate(tracks)
    middle = np.nanmean(merged, axis=0)
    projection = np.array(axes)
    all_points = (merged-middle) @ projection.T
    scale = min(410/np.ptp(all_points[:,0][np.isfinite(all_points[:,0])]),
                235/np.ptp(all_points[:,1][np.isfinite(all_points[:,1])]))
    center = np.array([251, 171])
    for x in range(46, 470, 51):
        cv2.line(panel, (x, 44), (x, 293), (228, 229, 232), 1)
    for y in range(44, 301, 50):
        cv2.line(panel, (40, y), (464, y), (228, 229, 232), 1)
    for data, color in zip(tracks, (CYAN, RED, YELLOW)):
        xy = (data-middle) @ projection.T * scale + center
        gray = np.where(np.isfinite(xy), xy, np.nan)
        # A pale guide shows the entire clip. Thick colored lines show progress.
        for i,j in zip(gray[:-1], gray[1:]):
            if np.isfinite(i).all() and np.isfinite(j).all():
                cv2.line(panel, point(i), point(j), (208, 210, 212), 2, AA)
        trail(panel, xy[:row+1], color, 3)
        marker(panel, xy[row], color)
    length = int(.10*scale)
    cv2.line(panel, (55, 314), (55+length, 314), BLACK, 2, AA)
    cv2.putText(panel, "10 cm", (61+length, 319), cv2.FONT_HERSHEY_SIMPLEX, .45, BLACK, 1, AA)
    return panel


def hot3d(clip, output):
    colors = (CYAN, RED, YELLOW)
    with tarfile.open(clip) as tar:
        def load(row, ext):
            return json.load(tar.extractfile(f"{row:06d}.{ext}.json"))
        names = [n for n in tar.getnames() if n.endswith(".image_214-1.jpg")]
        frames = sorted(int(n.split(".")[0]) for n in names)
        assert frames == list(range(len(frames))) and len(frames) == 150
        tracks = np.full((3, len(frames), 3), np.nan)
        cameras = []
        for row in frames:
            hands = load(row, "hands")
            for obj, side in enumerate(("left", "right")):
                pose = hands.get(side, {}).get("umetrack_pose", {}).get("T_world_from_wrist")
                if pose is not None:
                    tracks[obj, row] = pose["translation_xyz"]
            cup = next((item for group in load(row,"objects").values() for item in group
                        if str(item["object_uid"]) == "117658302265452"), None)
            if cup:
                tracks[2, row] = cup["T_world_from_object"]["translation_xyz"]
            cameras.append(load(row,"cameras")["214-1"])
        with writer(output/"hot3d_clip002088_tracks.mp4", 30) as video:
            for row in frames:
                jpg = tar.extractfile(f"{row:06d}.image_214-1.jpg").read()
                source = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                source = cv2.resize(cv2.rotate(source,cv2.ROTATE_90_CLOCKWISE), (688,688),
                                    interpolation=cv2.INTER_AREA)
                history = slice(max(0,row-31),row+1)
                for data, ink in zip(tracks, colors):
                    pixels = fisheye_pixel(data[history], cameras[row], 688)
                    trail(source, pixels, ink, 5)
                    marker(source, pixels[-1], ink, 9)
                xy = overview(tracks, row, ((1,0,0),(0,-1,0)))
                xz = overview(tracks, row, ((1,0,0),(0,0,-1)))
                for image, title in ((xy,"WORLD X-Y"),(xz,"WORLD X-Z")):
                    cv2.putText(image, title, (16,29), cv2.FONT_HERSHEY_SIMPLEX, .7, BLACK, 2, AA)
                canvas = np.full((744,1200,3), 22, np.uint8)
                canvas[48:736,0:688] = source
                canvas[48:389,696:] = xy
                canvas[395:736,696:] = xz
                caption(canvas, f"HOT3D / RGB + last 1 s       F{row:03d}", (16,31), .65)
                for left, label, ink in zip((704,862,1023),("LEFT WRIST","RIGHT WRIST","MUG CENTER"),colors):
                    cv2.line(canvas,(left,26),(left+21,26),ink,5,AA)
                    caption(canvas,label,(left+27,31),.53)
                video.append_data(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
    assert np.isfinite(tracks[:,0]).all()
    visibility = [int(np.isfinite(t).all(1).sum()) for t in tracks]
    print("HOT3D recorded tracks with available pose [left,right,mug]:", visibility, flush=True)


def overlay_r1(package, run, source, output):
    examples = ROOT/"examples/r1_multicontact"
    sys.path.insert(0,str(examples))
    from replay_multicontact import _build_scene, rg, resolved_supports

    metadata = json.loads((package/"geometry.json").read_text())
    supports = resolved_supports(package, metadata["supports"])
    centers = np.array([value["center"] for value in supports.values()], dtype=float)
    middle = centers.mean(axis=0)
    middle[2] += float(metadata.get("render_target_height_m", .5))
    framing = max(1., float((np.linalg.norm(centers[:,:2]-middle[:2], axis=1)/.7).max()))
    scene, robot = _build_scene(planar_base=True)
    specs = (("front",51,[-1.55,-1.35,.95],0,0),
             ("side",51,[1.68,-.39,.85],480,0),
             ("overhead",54,[.03,-.10,2.10],480,360))
    calibration = []
    for name, fov, offset, u, v in specs:
        cam = scene.add_camera(name,480,360,np.deg2rad(fov),.025,30.)
        cam.entity.set_pose(rg.look_at_pose(middle+framing*np.array(offset),middle))
        k = np.asarray(cam.get_intrinsic_matrix())
        ext = np.asarray(cam.get_extrinsic_matrix())
        center = k @ (ext[:3,:3]@middle+ext[:3,3])
        assert np.linalg.norm(center[:2]/center[2]-[240,180]) < 2 and center[2] > 0
        calibration.append((k,ext,u,v))

    with np.load(run/"C-clock/multicontact_trace.npz",allow_pickle=False) as clock, \
         np.load(run/"C/physical_250hz.npz",allow_pickle=False) as phys, \
         np.load(package/"paired_targets.npz",allow_pickle=False) as pair:
        ticks = np.rint(clock["sim_time_s"]*250).astype(int)-1
        trace_path = run/"C-clock/multicontact_trace.npz"
        assert np.array_equal(phys["time_s"][ticks],clock["sim_time_s"])
        active = clock["replay_source_frame"]
        assert np.array_equal(phys["source_frame"][ticks],active)
        pad_active = pair["T_world_pad"][np.searchsorted(pair["src_frames"],active),:3,3]
        base_names = phys["joint_names"].tolist()
        xy = phys["actual_q"][ticks][:,[base_names.index("planar_joint_x"),base_names.index("planar_joint_y")]]
        base_track = np.column_stack([xy,np.full(len(xy), .04)])
        tracks = np.array([pad_active,phys["pad_pose"][ticks,:3,3],
                           phys["object_pose"][ticks,:3,3],base_track])
        frames = clock["source_frames"].copy()
        fps = float(clock["playback_fps"])

    projections = []
    for k,ext,u,v in calibration:
        xyz = tracks@ext[:3,:3].T+ext[:3,3]
        homogeneous = xyz@k.T
        pixels = homogeneous[:,:,:2]/homogeneous[:,:,2,None]
        pixels[xyz[:,:,2] <= .025] = np.nan
        projections.append(pixels)
    tile_input = run/"C-clock/four_views.mp4"
    tile_output = output/"456_C_four_views_tracks.mp4"
    with imageio.get_reader(tile_input) as reader, writer(tile_output,fps) as video:
        count = 0
        for i, raw in enumerate(reader):
            canvas = cv2.cvtColor(raw,cv2.COLOR_RGB2BGR)
            for (_,_,u,v), projected in zip(calibration,projections):
                view = canvas[v:v+360,u:u+480].copy()
                start = max(0,i-74)
                for index,ink,width in ((3,CYAN,3),(2,YELLOW,2),(0,BLACK,2),(1,RED,4)):
                    row=projected[index]
                    trail(view,row[start:i+1],ink,width,dashed=(ink==BLACK))
                for index,ink,size in ((3,CYAN,5),(2,YELLOW,5),(0,BLACK,5),(1,RED,7)):
                    marker(view,projected[index,i],ink,size)
                canvas[v:v+360,u:u+480] = view
            ribbon = canvas[323:360,:]
            cv2.rectangle(ribbon,(0,0),(959,36),(25,25,25),-1)
            for x,name,ink in ((13,"R1 ACTUAL GRIPPER",RED),(236,"INPUT TARGET",BLACK),
                               (481,"BOX ACTUAL",YELLOW),(703,"BASE ACTUAL",CYAN)):
                cv2.line(ribbon,(x,18),(x+22,18),WHITE,8,AA)
                cv2.line(ribbon,(x,18),(x+22,18),ink,5,AA)
                caption(ribbon,name,(x+28,23),.53)
            video.append_data(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
            count += 1
        assert count == len(frames)
    from render_source_and_sim import compose
    compose(source,tile_output,output/"456_C_source_and_sim_tracks.mp4",
            ("Front","Side","Right wrist camera","Overhead"),fps,
            int(frames[0]),int(frames[-1])+1,trace_path,fps)
    print("R1 annotated",count,"rows; native SAPIEN extrinsics verified",flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--hot3d",type=Path)
    parser.add_argument("--r1",nargs=3,type=Path,metavar=("PACKAGE","RUN","SOURCE"))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.hot3d:
        hot3d(args.hot3d,args.output)
    if args.r1:
        overlay_r1(*args.r1,args.output)
