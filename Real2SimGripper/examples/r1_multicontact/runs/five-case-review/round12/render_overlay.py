#!/usr/bin/env python3
"""round12 media render: source-left + four-view-right, independent body/wrist FP
cameras, contact-window slow-mo with two-finger contact marks.

Reuses the proven r9/r10/r11 overlay renderer (SAPIEN offscreen, front/side/
overhead + hand FPV + torso FPV), and extends it for the five-case-review
round12 cases:
   hot3dA  -> round12/hot3d/A           (black = round4/hot3d stage0, red = actual_pad)
   hot3dB  -> round12/hot3d/B
   robomo  -> round12/robomocap_diag_right   (black = round12/robomocap/stage0_trace)

Overlays:
  black line+marr = FROZEN Stage-0 retarget pad centre (world T_world_pad)
  red   line+mark = measured physics pad centre (trace actual_pad)
Composites per case:
  <out>/source_and_4view.mp4  left: source video panel, right: 2x2 (front/side/handFPV/overhead)
  <out>/torso_fpv.mp4         independent body first-person camera (mounted on torso_link1)
  <out>/right_wrist_fpv.mp4   independent right-wrist camera (right_gripper_link crop)
  <out>/contact_window.mp4    interaction window at <slow>X slow-mo with two-finger marks
Key-frame PNG dump (verify environment+interaction before full render):
  <out>/keyframes/*.png

Usage:
  render_overlay.py <case> --out <media-dir> [--keyframes F1 F2 ...] [--window F0 F1] [--slow N] [--source /path/or/None]
"""
import argparse, json, io, sys
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

ROOT = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper")
FC = ROOT / "examples/r1_multicontact/runs/five-case-review"
R12 = FC / "round12"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples/r1_multicontact"))
from cb_large_range_sim import _build_scene, rg
from replay_multicontact import add_object, add_supports, asset, resolved_supports

BLACK = (20, 20, 20)
RED = (40, 45, 245)       # BGR
WHITE = (248, 248, 248)
YELLOW = (0, 210, 255)    # BGR two-finger mark
CYAN = (255, 220, 60)     # BGR finger tips
AA = cv2.LINE_AA

CASES = {
    "hot3dA": dict(
        pair=R12 / "hot3d/A/pair", trace=R12 / "hot3d/A/physics/multicontact_trace.npz",
        stage0=FC / "round4/hot3d/stage0-firstpass-v1/stage0_trace.npz",
        source=FC / "round2/regression-hot3d/hot3d_002078_214camera.mp4",
        label="HOT3D A | can | 214camera"),
    "hot3dB": dict(
        pair=R12 / "hot3d/B/pair", trace=R12 / "hot3d/B/physics/multicontact_trace.npz",
        stage0=FC / "round4/hot3d/stage0-firstpass-v1/stage0_trace.npz",
        source=FC / "round2/regression-hot3d/hot3d_002078_214camera.mp4",
        label="HOT3D B | can | 214camera"),
    "robomo": dict(
        pair=R12 / "robomocap_diag_right", trace=R12 / "robomocap_diag_right/physics/multicontact_trace.npz",
        stage0=R12 / "robomocap/stage0_trace.npz",
        source=None,
        label="RoboMoCap | LittleBox3 | right-only diag"),
}


def sanitize(src):
    """Strip object-dtype fields (returns plain dict; also copies to decouple the
    NpzFile lifetime from reading -- load with allow_pickle=True to enumerate keys)."""
    with np.load(src, allow_pickle=True) as z:
        keep = {}
        for k in z.files:
            a = z[k]
            if a.dtype.kind != "O":
                keep[k] = np.array(a, copy=True)
    return keep


def point(xy):
    return tuple(np.rint(xy).astype(int))


def marker(canvas, xy, color, size=6):
    if np.isfinite(xy).all():
        cv2.circle(canvas, point(xy), size + 2, WHITE, -1, AA)
        cv2.circle(canvas, point(xy), size, BLACK, -1, AA)
        cv2.circle(canvas, point(xy), size - 2, color, -1, AA)


def trail(canvas, xy, color, thickness=3, upto=None):
    valid = np.isfinite(xy).all(1)
    idx = np.flatnonzero(valid[:-1] & valid[1:])
    if upto is not None:
        idx = idx[idx < upto]
    border = WHITE if color == BLACK else BLACK
    for width, ink in ((thickness + 3, border), (thickness, color)):
        for i in idx:
            cv2.line(canvas, point(xy[i]), point(xy[i + 1]), ink, width, AA)


def project(points, cal):
    """world (N,3)->pixels (N,2). cal=(K, ext)."""
    k, ext = cal
    xyz = points @ ext[:3, :3].T + ext[:3, 3]
    hom = xyz @ k.T
    pix = hom[:, :2] / hom[:, 2, None]
    valid = np.isfinite(pix).all(1) & (xyz[:, 2] > .025)
    pix[~valid] = np.nan
    return pix


def overlaid(image, stage_pix, meas_pix, row=0, two_finger=None, label_txt=None):
    """stage_pix/meas_pix: full-run projected pixel arrays; row = current row index.
    two_finger: dict with 'f1','f2' pixel points and 'junction' (pad) for contact marks."""
    canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    trail(canvas, stage_pix, BLACK, upto=row + 1)
    trail(canvas, meas_pix, RED, upto=row + 1)
    marker(canvas, stage_pix[row], BLACK)
    marker(canvas, meas_pix[row], RED)
    if two_finger is not None:
        for k, col in (("f1", YELLOW), ("f2", CYAN)):
            if two_finger[k] is not None and np.isfinite(two_finger[k]).all():
                marker(canvas, two_finger[k], col, size=5)
        if two_finger["junc"] is not None and np.isfinite(two_finger["junc"]).all():
            j = two_finger["junc"]
            cv2.drawMarker(canvas, point(j), (240, 240, 240), cv2.MARKER_CROSS, 12, 2, AA)
    txt = label_txt or "black=Stage0 frozen  red=measured physics pad"
    cv2.putText(canvas, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, (225, 225, 225), 1, AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def err_ribbon(img, row, src_frame, sim, e_l2, e_l3, e_l4, grip, auth, lock, prem, conf, bil, clr):
    cc = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    cv2.rectangle(cc, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (10, 14, 20), -1)
    txt = (f"F{int(src_frame):04d} sim {sim:4.2f}s  IK={e_l2:4.0f} FK={e_l3:4.0f} meas={e_l4:4.0f}mm "
           f"grip={float(grip)*1000:3.0f} AUTH={int(auth)} LCK={int(lock)} PREM={int(prem)} CONF={int(conf)} "
           f"BIL={int(bil)} clr={clr:4.0f}mm")
    cv2.putText(cc, txt, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .5, (90, 220, 240), 1, AA)
    return cv2.cvtColor(cc, cv2.COLOR_BGR2RGB)  # -> RGB for imageio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=list(CASES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keyframes", nargs="+", type=int, default=None,
                    help="dump ONLY these source frames as PNG (verify first) and exit")
    ap.add_argument("--window", nargs=2, type=int, default=None,
                    help="contact window source-frame range for contact_window.mp4")
    ap.add_argument("--slow", type=int, default=2, help="slow-mo frame duplication factor")
    ap.add_argument("--all-frames", action="store_true")
    args = ap.parse_args()

    cfg = CASES[args.case]
    pair = cfg["pair"]
    meta = json.loads((pair / "geometry.json").read_text())
    tr = sanitize(cfg["trace"])

    frames = np.asarray(tr["source_frames"], int)
    qpos = np.asarray(tr["q_actual"], float)
    objects = np.asarray(tr["actual_object"], float)
    pad_meas = np.asarray(tr["actual_pad"], float)
    pad_target = np.asarray(tr["source_pad"], float) if "source_pad" in tr else \
        np.load(pair / "paired_targets.npz", allow_pickle=False)["T_world_pad"]
    pad_fk = np.asarray(tr["command_pad_fk"], float) if "command_pad_fk" in tr else pad_target.copy()
    e_l2 = np.asarray(tr["plan_position_error_mm"], float) if "plan_position_error_mm" in tr else np.zeros(len(frames))
    e_l3 = np.linalg.norm(pad_fk[:, :3, 3] - pad_target[:, :3, 3], axis=1) * 1000.
    e_l4 = np.linalg.norm(pad_meas[:, :3, 3] - pad_target[:, :3, 3], axis=1) * 1000.
    gripE = np.asarray(tr["executed_grip"], float)
    bil = np.asarray(tr["bilateral"], bool)
    auth = np.asarray(tr["transport_authorized_rows"], bool)
    lock = np.asarray(tr["transport_lock_rows"], bool)
    prem = np.asarray(tr["premature_transport_rows"], bool)
    conf = np.asarray(tr["transport_confirmed_rows"], bool) if "transport_confirmed_rows" in tr else np.zeros(len(frames), bool)
    clr = np.asarray(tr["object_clearance_mm"], float) if "object_clearance_mm" in tr else np.full(len(frames), np.nan)
    sim = np.asarray(tr["sim_time_s"], float)
    playback_fps = float(tr["playback_fps"])

    # back: frozen Stage0 trace, remapped to this frame axis (source index search)
    s0d = sanitize(cfg["stage0"])
    s0f = np.asarray(s0d["src_frames"], int)
    s0pad = np.asarray(s0d["T_world_pad"], float)
    r0 = np.searchsorted(s0f, frames)
    pad_stage = s0pad[r0]
    pad_stage = np.where(np.isfinite(r0[:, None, None]), pad_stage, np.nan)

    n = len(frames)
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- scene ----
    supports = resolved_supports(pair, meta["supports"])
    centers = np.array([d["center"] for d in supports.values()], dtype=float)
    middle = centers.mean(axis=0)
    middle[2] += float(meta.get("render_target_height_m", .5))
    framing = max(1., float(np.linalg.norm(centers[:, :2] - middle[:2], axis=1).max() / .7))
    scene, robot = _build_scene(planar_base=True)
    material = scene.create_physical_material(1., .9, 0.)
    sphere = {k: {kk: vv for kk, vv in it.items() if kk != "visual_mesh"} for k, it in supports.items()}
    add_supports(scene, sphere, material, float(meta.get("support_height_m", .045)))
    object_id = np.asarray(np.load(pair / "paired_targets.npz", allow_pickle=False)["object_ids"]).astype(str)[0]
    body = add_object(scene, pair, object_id, meta["objects"][object_id], objects[0], material)

    front = scene.add_camera("front", 480, 360, np.deg2rad(51), .025, 30.)
    side = scene.add_camera("side", 480, 360, np.deg2rad(51), .025, 30.)
    overhead = scene.add_camera("overhead", 480, 360, np.deg2rad(54), .025, 30.)
    fpv = scene.add_camera("robot_fpv", 480, 360, np.deg2rad(88), .025, 30.)
    torso_fpv = scene.add_camera("torso_fpv", 480, 360, np.deg2rad(70), .025, 30.)
    for name, cam, off in (("front", front, [-1.55, -1.35, .95]), ("side", side, [1.68, -.39, .85]),
                           ("overhead", overhead, [.03, -.10, 2.10])):
        cam.entity.set_pose(rg.look_at_pose(middle + framing * np.array(off), middle))
    camera_to_gripper = rg.look_at_pose([.005, -.095, .085], [rg.PAD_FWD, 0., -.012]).to_transformation_matrix()
    # body first-person camera mounted on the robot head (zed_link): independent of the wrist.
    camera_to_torso = rg.look_at_pose([.00, -.05, .00], [.30, .00, .02]).to_transformation_matrix()
    BODY_MOUNT_LINK = "zed_link"

    cal_front = (np.asarray(front.get_intrinsic_matrix()), np.asarray(front.get_extrinsic_matrix()))
    cal_side = (np.asarray(side.get_intrinsic_matrix()), np.asarray(side.get_extrinsic_matrix()))
    cal_over = (np.asarray(overhead.get_intrinsic_matrix()), np.asarray(overhead.get_extrinsic_matrix()))
    stage_pix = [project(pad_stage[:, :3, 3], cal_front), project(pad_stage[:, :3, 3], cal_side),
                 None, project(pad_stage[:, :3, 3], cal_over)]
    meas_pix = [project(pad_meas[:, :3, 3], cal_front), project(pad_meas[:, :3, 3], cal_side),
                None, project(pad_meas[:, :3, 3], cal_over)]

    # ---- source video ----
    cap = None
    src_count_ok = False
    if cfg["source"] and Path(cfg["source"]).exists():
        cap = cv2.VideoCapture(str(cfg["source"]))
        src_count_ok = cap.isOpened()
        if not src_count_ok:
            print("WARN: cannot open source", cfg["source"], file=sys.stderr)
    cur = [0]

    def frame_rgb(frame_id):
        while cur[0] <= frame_id:
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"source ended before frame {frame_id}")
            s = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if cur[0] == frame_id else None
            cur[0] += 1
            if s is not None:
                return s
        raise ValueError("skipped")

    # ---- keyframe-only mode: verify environment + interaction ----
    def current_two_finger():
        """world finger-tip positions projected -> per camera handled by caller."""
        try:
            f1 = robot.find_link_by_name("right_gripper_finger_link1").get_entity_pose()
            f2 = robot.find_link_by_name("right_gripper_finger_link2").get_entity_pose()
            return dict(f1_w=np.array(f1.p), f2_w=np.array(f2.p),
                        junc_w=np.array(robot.find_link_by_name("right_gripper_link").get_entity_pose().p))
        except Exception:
            return dict(f1_w=np.nan * np.ones(3), f2_w=np.nan * np.ones(3), junc_w=np.nan * np.ones(3))

    if args.keyframes is not None:
        kf_dir = args.out / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        for srcf in args.keyframes:
            k = int(np.searchsorted(frames, srcf))
            if k >= n:
                print(f"SKIP keyframe F{srcf} (out of range)")
                continue
            robot.set_root_pose(sapien.Pose())
            robot.set_qpos(qpos[k])
            body.set_pose(sapien.Pose(p=objects[k, :3, 3],
                           q=Rotation.from_matrix(objects[k, :3, :3]).as_quat()[[3, 0, 1, 2]]))
            hand = robot.find_link_by_name("right_gripper_link").get_entity_pose().to_transformation_matrix()
            fpv.entity.set_pose(sapien.Pose(hand @ camera_to_gripper))
            tlk = robot.find_link_by_name(BODY_MOUNT_LINK).get_entity_pose().to_transformation_matrix()
            torso_fpv.entity.set_pose(sapien.Pose(tlk @ camera_to_torso))
            scene.update_render()
            fw = current_two_finger()
            views = [("front", front, cal_front), ("side", side, cal_side),
                     ("hand_fpv", fpv, None), ("overhead", overhead, cal_over),
                     ("torso_fpv", torso_fpv, None)]
            for vn, v, ccal in views:
                v.take_picture()
                im = np.uint8(255 * np.clip(v.get_picture("Color")[:, :, :3], 0, 1))
                if vn == "hand_fpv":
                    vcal = (np.asarray(fpv.get_intrinsic_matrix()), np.asarray(fpv.get_extrinsic_matrix()))
                    sp_, mp_ = project(pad_stage[:, :3, 3], vcal), project(pad_meas[:, :3, 3], vcal)
                    tf = dict(f1=project(fw["f1_w"][None], vcal)[0], f2=project(fw["f2_w"][None], vcal)[0],
                              junc=project(fw["junc_w"][None], vcal)[0])
                elif vn == "torso_fpv":
                    vcal = (np.asarray(torso_fpv.get_intrinsic_matrix()), np.asarray(torso_fpv.get_extrinsic_matrix()))
                    sp_, mp_ = project(pad_stage[:, :3, 3], vcal), project(pad_meas[:, :3, 3], vcal)
                    tf = dict(f1=project(fw["f1_w"][None], vcal)[0], f2=project(fw["f2_w"][None], vcal)[0],
                              junc=project(fw["junc_w"][None], vcal)[0])
                else:
                    i = {"front": 0, "side": 1, "overhead": 3}[vn]
                    sp_, mp_ = stage_pix[i], meas_pix[i]
                    tf = dict(f1=project(fw["f1_w"][None], ccal)[0], f2=project(fw["f2_w"][None], ccal)[0],
                              junc=project(fw["junc_w"][None], ccal)[0])
                out_im = overlaid(im, sp_, mp_, k, two_finger=tf)
                p = kf_dir / f"F{srcf:04d}_{vn}.png"
                cv2.imwrite(str(p), cv2.cvtColor(np.asarray(out_im), cv2.COLOR_RGB2BGR))
                print("wrote", p)
        if cap is not None:
            cap.release()
        print(json.dumps({"mode": "keyframes", "frames": args.keyframes, "out": str(kf_dir)}))
        print("RENDER_DONE")
        return

    # ---- full render ----

    window = args.window
    if window is None:
        # RoboMoCap: use the registered carry window from its own manifest
        if args.case == "robomo":
            mf = pair / "agile_pair_manifest.json"
            if mf.exists():
                m = json.loads(mf.read_text())
                ws = m.get("windows") or []
                if ws:
                    w0, w1 = ws[0]["source_frames"]
                    window = [int(w0), int(w1)]
        if window is None:
            # default interaction window from grasp evidence in geometry provenance
            prov = meta.get("provenance", {})
            g = prov.get("grasp_release_evidence", {})
            def _first(v, default):
                if v is None: return default
                if isinstance(v, (list, tuple, np.ndarray)):
                    v = np.atleast_1d(np.asarray(v, float))
                    return float(v[0]) if len(v) else default
                return float(v)
            e0 = _first(g.get("entry_blend_frames", g.get("grasp_onset_frame")), frames[0])
            e1raw = g.get("exit_blend_frames", g.get("release_onset_frame"))
            if isinstance(e1raw, (list, tuple, np.ndarray)) and len(np.atleast_1d(np.asarray(e1raw))) > 0:
                e1 = float(np.atleast_1d(np.asarray(e1raw, float))[-1])
            else:
                e1 = _first(e1raw, frames[-1])
            w0 = int(max(frames[0], e0 - 3))
            w1 = int(min(frames[-1], e1 + 4))
            window = [w0, w1]
    wi = np.flatnonzero((frames >= window[0]) & (frames <= window[1]))
    if not len(wi):
        wi = np.arange(n)
    sl = slice(wi[0], wi[-1] + 1)
    print(f"contact window F{window[0]}..{window[1]} rows {wi[0]}..{wi[-1]} ({len(np.arange(n)[sl])} frames)")

    four_path = args.out / "source_and_4view.mp4"
    torso_path = args.out / "torso_fpv.mp4"
    wrist_path = args.out / "right_wrist_fpv.mp4"
    cw_path = args.out / "contact_window.mp4"

    # for slow-mo, write each contact-window frame <slow> times at same fps
    with imageio.get_writer(four_path, fps=playback_fps, macro_block_size=8,
                            ffmpeg_log_level="error") as w_four, \
         imageio.get_writer(torso_path, fps=playback_fps, macro_block_size=8,
                            ffmpeg_log_level="error") as w_torso, \
         imageio.get_writer(wrist_path, fps=playback_fps, macro_block_size=8,
                            ffmpeg_log_level="error") as w_wrist, \
         imageio.get_writer(cw_path, fps=playback_fps, macro_block_size=8,
                            ffmpeg_log_level="error") as w_cw:
        for k in range(n):
            robot.set_root_pose(sapien.Pose())
            robot.set_qpos(qpos[k])
            body.set_pose(sapien.Pose(p=objects[k, :3, 3],
                          q=Rotation.from_matrix(objects[k, :3, :3]).as_quat()[[3, 0, 1, 2]]))
            hand = robot.find_link_by_name("right_gripper_link").get_entity_pose().to_transformation_matrix()
            fpv.entity.set_pose(sapien.Pose(hand @ camera_to_gripper))
            tlk = robot.find_link_by_name(BODY_MOUNT_LINK).get_entity_pose().to_transformation_matrix()
            torso_fpv.entity.set_pose(sapien.Pose(tlk @ camera_to_torso))
            scene.update_render()
            pictures = []
            for view in (front, side, fpv, overhead):
                view.take_picture()
                pictures.append(np.uint8(255 * np.clip(view.get_picture("Color")[:, :, :3], 0, 1)))
            torso_fpv.take_picture()
            torso_pic = np.uint8(255 * np.clip(torso_fpv.get_picture("Color")[:, :, :3], 0, 1))

            fpv_cal = (np.asarray(fpv.get_intrinsic_matrix()), np.asarray(fpv.get_extrinsic_matrix()))
            torso_cal = (np.asarray(torso_fpv.get_intrinsic_matrix()), np.asarray(torso_fpv.get_extrinsic_matrix()))
            sp = project(pad_stage[:, :3, 3], fpv_cal)
            mp = project(pad_meas[:, :3, 3], fpv_cal)
            tsp = project(pad_stage[:, :3, 3], torso_cal)
            tmp_ = project(pad_meas[:, :3, 3], torso_cal)
            f0 = overlaid(pictures[0], stage_pix[0], meas_pix[0], k)
            f1 = overlaid(pictures[1], stage_pix[1], meas_pix[1], k)
            f2 = overlaid(pictures[2], sp, mp, k)
            f3 = overlaid(pictures[3], stage_pix[3], meas_pix[3], k)
            t = overlaid(torso_pic, tsp, tmp_, k)

            # ---- composite: left source, right four-view ----
            tile = np.vstack((np.hstack((f0, f1)), np.hstack((f2, f3))))
            tile = err_ribbon(tile, k, frames[k], sim[k], e_l2[k], e_l3[k], e_l4[k],
                              gripE[k].max(), auth[k], lock[k], prem[k], conf[k], bil[k],
                              float(clr[k]) if np.isfinite(clr[k]) else np.nan)
            cv2.putText(tile, cfg["label"], (10, 356 - 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1, AA)
            if src_count_ok:
                src_img = frame_rgb(int(frames[k]))
                s_img = cv2.resize(src_img, (480, 480), interpolation=cv2.INTER_LINEAR)
                panel = np.full((720, 480, 3), 24, np.uint8)
                y0 = (720 - 480) // 2
                panel[y0:y0 + 480, :] = s_img
                lab_panel = panel.copy()
                cv2.putText(lab_panel, f"SOURCE F{int(frames[k]):04d}", (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 220, 220), 1, AA)
                panel = lab_panel
            else:
                panel = np.full((720, 480, 3), 24, np.uint8)
                cv2.putText(panel, "NO SOURCE VIDEO", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, .8, (220, 80, 80), 2, AA)
                cv2.putText(panel, "(RoboMoCap release has no archived video)", (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1, AA)
            # tile is 960x720 -> hstack with 480-wide source = 1440x720
            canvas = np.hstack((panel, np.asarray(tile)))
            w_four.append_data(canvas)  # RGB everywhere

            # independent wrist + torso FPV
            w_wrist.append_data(f2)
            w_torso.append_data(t)

            # contact window slow-mo with two-finger marks
            if k in range(sl.start, sl.stop):
                fw = current_two_finger()
                cw_cals = [cal_front, cal_side, fpv_cal, cal_over]
                cw_pics = [pictures[0], pictures[1], pictures[2], pictures[3]]
                twof = []
                for ccal in cw_cals:
                    twof.append(dict(
                        f1=project(fw["f1_w"][None], ccal)[0] if np.isfinite(fw["f1_w"]).all() else np.array([np.nan, np.nan]),
                        f2=project(fw["f2_w"][None], ccal)[0] if np.isfinite(fw["f2_w"]).all() else np.array([np.nan, np.nan]),
                        junc=project(fw["junc_w"][None], ccal)[0] if np.isfinite(fw["junc_w"]).all() else np.array([np.nan, np.nan]),
                    ))
                c0 = overlaid(cw_pics[0], stage_pix[0], meas_pix[0], k, two_finger=twof[0],
                              label_txt="black=Stage0 red=meas | yellow/cyan=2 fingers")
                c1 = overlaid(cw_pics[1], stage_pix[1], meas_pix[1], k, two_finger=twof[1])
                c2 = overlaid(cw_pics[2], sp, mp, k, two_finger=twof[2])
                c3 = overlaid(cw_pics[3], stage_pix[3], meas_pix[3], k, two_finger=twof[3])
                ctile = np.vstack((np.hstack((c0, c1)), np.hstack((c2, c3))))
                ctile = err_ribbon(ctile, k, frames[k], sim[k], e_l2[k], e_l3[k], e_l4[k],
                                   gripE[k].max(), auth[k], lock[k], prem[k], conf[k], bil[k],
                                   float(clr[k]) if np.isfinite(clr[k]) else np.nan)
                for _ in range(args.slow):
                    w_cw.append_data(ctile)
    if cap is not None:
        cap.release()
    print(json.dumps({"source_and_4view": str(four_path), "torso_fpv": str(torso_path),
                      "right_wrist_fpv": str(wrist_path), "contact_window": str(cw_path),
                      "window": [int(window[0]), int(window[1])], "slow": args.slow,
                      "n": n, "fps": playback_fps}, indent=2))
    print("RENDER_DONE")


if __name__ == "__main__":
    main()
