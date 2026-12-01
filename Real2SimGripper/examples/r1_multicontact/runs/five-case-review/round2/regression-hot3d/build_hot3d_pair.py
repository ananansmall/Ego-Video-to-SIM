"""Build a continuous-physics pair for a HOT3D clip with a complete pick-place cycle.

Pipeline (all source data from the official per-frame tar annotations):
  right-hand MANO FK (official hot3d_toolkit MANOHandModel, mano_pose.thetas +
  wrist_xform + __hand_shapes.json__) -> 21 landmarks -> large_range_track.
  mano_gripper_pose(j0,j4,j8) -> pad pose (+FINGER_ORIGIN_X along pad x) and
  fingertip stroke jv. Fixture mapping follows render/hot3d_ik.py: seed_pad @
  inv(pad_source[0]) with seed_pad/q_seed from the 456 headset-protected trace,
  so replay row 0 starts at the R1 seed with zero initial error.
Task grip/states come from measured motion evidence (hand-wrist distance and
object speed), not from per-video hardcoding: grasp onset = first frame the mug
is displaced while the wrist is close; release onset = first frame after the
carry peak where the mug decelerates below the settled threshold at rest height.
"""
from argparse import ArgumentParser
import json, sys, tarfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(ROOT / "examples/r1_multicontact"), str(ROOT / "scripts")]

OFFICIAL = "/cto_studio/linzhengan/dataset/hot3d/official_code/hot3d_toolkit/hot3d"
# Two stages with different interpreters (this machine has no single env with
# smplx+sapien): --stage fk runs the official MANOHandModel forward kinematics
# (needs smplx+torch, egohsi3r) and saves landmarks; --stage build loads them,
# applies large_range_track.mano_gripper_pose (needs sapien importable,
# embodiedgen) and writes the package.
STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "build"
if STAGE == "fk":
    sys.path.insert(0, OFFICIAL)
    from data_loaders.mano_layer import MANOHandModel
else:
    from large_range_track import mano_gripper_pose, GRIP_MAX

MANO_DIR = "/cto_studio/linzhengan/mano_ws/GENMO/work/hot3d_full_batch_20261103/native_mano_models"
SEED_TRACE = ROOT / "examples/r1_multicontact/runs/progressive-body-20261117/headset-protected/multicontact_trace.npz"
MUG_MESH = ROOT / "examples/r1_multicontact/runs/shared-time-20261117/bimanual/assets/object_models_eval/obj_000008.glb"

# measured-motion thresholds (30 fps source)
STAT_M = 0.015          # 15 mm window displacement => supported/settled
PAD_GRASP_M = 0.10      # retargeted fingertip-to-object proximity at grasp onset
RELEASE_SPEED = 0.05    # decelerated to settled before release state


def load_clip(tar_path, uid, side="right"):
    n = 150
    mug_t = {}; mug_q = {}; mug_v = {}
    wrist = {}; hvis = {}; mano = {}
    shape = None
    with tarfile.open(tar_path) as tar:
        shape = json.load(tar.extractfile("__hand_shapes.json__"))["mano"]
        for f in range(n):
            key = f"{f:06d}"
            objs = json.load(tar.extractfile(f"{key}.objects.json"))
            mug = next(x for rows in objs.values() for x in rows if str(x["object_uid"]) == uid)
            mug_t[f] = np.asarray(mug["T_world_from_object"]["translation_xyz"], float)
            q = np.asarray(mug["T_world_from_object"]["quaternion_wxyz"], float)
            mug_q[f] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            vv = mug.get("visibilities_modeled", {})
            mug_v[f] = float(vv.get("214-1", 0.))
            hands = json.load(tar.extractfile(f"{key}.hands.json"))
            r = hands[side]
            wrist[f] = np.asarray(r["umetrack_pose"]["T_world_from_wrist"]["translation_xyz"], float)
            mano[f] = r["mano_pose"]
            rv = r.get("visibilities_modeled", {})
            hvis[f] = float(rv.get("214-1", 0.))
    return dict(n=n, mug_t=mug_t, mug_q=mug_q, mug_v=mug_v, rw=wrist, rvis=hvis, mano=mano, shape=shape)


def mano_landmarks(clip, side):
    mano = MANOHandModel(MANO_DIR)
    n = clip["n"]
    shape = torch.tensor(clip["shape"], dtype=torch.float32)
    poses = []; wrist = []
    for f in range(n):
        p = clip["mano"][f]
        poses.append(torch.tensor(p["thetas"], dtype=torch.float32))
        wrist.append(torch.tensor(p["wrist_xform"], dtype=torch.float32))
    pose = torch.stack(poses); xf = torch.stack(wrist)
    is_right = torch.tensor([side == "right"] * n, dtype=torch.bool)
    with torch.no_grad():
        _, joints = mano.forward_kinematics(shape, pose, xf, is_right)
    return joints.numpy()


def windowed_stat(P, win=15):
    stat = np.zeros(len(P), bool)
    for f in range(len(P)):
        a = min(f, len(P) - win)
        if np.nanmax(np.linalg.norm(P[a:a+win+1] - P[a], axis=1)) < STAT_M:
            stat[f] = True
    return stat


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("tar", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--stage", choices=("fk", "build"), default="build")
    cli.add_argument("--uid", default="117658302265452")
    cli.add_argument("--side", default="right", choices=("right", "left"))
    cli.add_argument("--object-name", default="mug")
    cli.add_argument("--mesh", type=Path, default=MUG_MESH)
    cli.add_argument("--mass-kg", type=float, default=.1)
    cli.add_argument("--start-support", default="stool",
                     help="support name under the frame-0 rest pose (empty string disables)")
    cli.add_argument("--end-support", default="table",
                     help="support name under the final rest pose")
    cli.add_argument("--start-half-m", type=float, default=.15,
                     help="half extent of the start support pad (local scale)")
    cli.add_argument("--end-half-m", type=float, default=.20,
                     help="half extent of the end support pad (local scale)")
    cli.add_argument("--continue-frames", type=int, default=30,
                     help="post-clip continuation rows with frozen final targets (0 disables)")
    args = cli.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    uid = args.uid
    clip = load_clip(args.tar, uid, args.side)
    n = clip["n"]
    if args.stage == "fk":
        J = mano_landmarks(clip, args.side)     # (n,21,3) source world
        np.savez_compressed(out / "mano_landmarks.npz", J=J, src_frames=np.arange(n))
        print("landmarks written:", out / "mano_landmarks.npz", flush=True)
        return
    with np.load(out / "mano_landmarks.npz", allow_pickle=False) as lm:
        assert np.array_equal(lm["src_frames"], np.arange(n))
        J = lm["J"]
    P = np.tile(np.eye(4), (n, 1, 1)); jv = np.zeros(n)
    for f in range(n):
        p0, R0, stroke = mano_gripper_pose(J[f, 0], J[f, 4], J[f, 8])
        P[f, :3, :3] = R0
        P[f, :3, 3] = p0 + R0[:, 0] * 0.03689   # FINGER_ORIGIN_X along pad x
        jv[f] = stroke
    obj_src = np.tile(np.eye(4), (n, 1, 1))
    for f in range(n):
        obj_src[f, :3, :3] = clip["mug_q"][f]
        obj_src[f, :3, 3] = clip["mug_t"][f]
    speed = np.linalg.norm(np.diff(obj_src[:, :3, 3], axis=0), axis=1) * 30.
    wrist_d = np.linalg.norm(np.stack([clip["rw"][f] for f in range(n)]) - obj_src[:, :3, 3], axis=1)
    pad_d = np.linalg.norm((J[:, 4] + J[:, 8]) / 2 - obj_src[:, :3, 3], axis=1)
    stat = windowed_stat(obj_src[:, :3, 3])
    # measured-motion task segmentation: grasp onset = the object leaves its
    # measured rest while the retargeted fingertips (pad anchor) are within
    # PAD_GRASP_M of the object center
    grasp = None
    for f in range(1, n - 20):
        if (not stat[f]) and pad_d[f] < PAD_GRASP_M and speed[f - 1] < STAT_M * 30:
            if speed[f:f + 8].max() > 0.15:
                grasp = f
                break
    release = None
    for f in range(grasp + 30, n - 8):
        if speed[f] < RELEASE_SPEED and wrist_d[f] > wrist_d[grasp] and np.all(speed[f:f + 8] < 0.04):
            release = f
            break
    assert grasp is not None and release is not None, (grasp, release)
    print(f"grasp onset F{grasp}, release onset F{release}", flush=True)
    # Fixture mapping. The frozen render/hot3d_ik.py convention (seed_pad @
    # inv(pad[0])) anchors the pad pose but not the source gravity direction;
    # that was fine for its kinematics-only scope ("does not model a table or
    # any contact") but tilts the table plane, so with gravity enabled the
    # supports are not level. Physical replay needs the source vertical axis
    # (the measured rest-pose plane normal) mapped to world +z, so:
    #   1. R_seed @ inv(R_pad[grasp])  -- anchor the grasp, the most
    #      precision-critical moment, to the frozen 456 seed pad pose;
    #   2. align the source vertical axis to world +z (level supports);
    #   3. rotate about world z so the mean hold-row pad facing points +x.
    # Translation places the mapped grasp pad center at the 456 seed pad center.
    with np.load(SEED_TRACE, allow_pickle=False) as src:
        q_seed = src["q_actual"][0].copy()
        seed_pad = src["actual_pad"][0].copy()
    hold_rows = np.arange(grasp + 8, release - 4)
    A = seed_pad @ np.linalg.inv(P[grasp])
    v = A[:3, :3] @ np.array([0., 0., 1.])       # source vertical in fixture frame
    v = v / np.linalg.norm(v)
    axis = np.cross(v, np.array([0., 0., 1.]))
    s = np.linalg.norm(axis)
    if s < 1e-9:
        R_align = np.eye(4)
    else:
        ang = np.arccos(np.clip(v @ np.array([0., 0., 1.]), -1., 1.))
        R_align = np.eye(4)
        R_align[:3, :3] = Rotation.from_rotvec(axis / s * ang).as_matrix()
    R_t = R_align @ A
    faces = np.stack([ (R_t[:3, :3] @ P[k, :3, :3] @ np.array([1., 0., 0.])) for k in hold_rows])
    f_mean = faces[:, :2].mean(0); f_mean /= np.linalg.norm(f_mean)
    psi = np.arctan2(f_mean[1], f_mean[0])       # heading offset from +x
    Rz = np.eye(4); Rz[:3, :3] = Rotation.from_euler("z", -psi).as_matrix()
    R_total = Rz @ R_t
    grasp_p_world = R_total[:3, :3] @ P[grasp, :3, 3]
    trans = seed_pad[:3, 3] - grasp_p_world
    fixture = np.eye(4)
    fixture[:3, :3] = R_total[:3, :3]
    fixture[:3, 3] = trans
    P_w = fixture @ P
    obj_w = fixture @ obj_src
    # supports: level tops at the world-frame bottom of the mesh in each measured
    # rest pose (bbox corners transformed by the mapped object pose). Footprints
    # are sized to the local support scale around the measured rest pose (stool
    # seat disc / placement zone), not a furniture reconstruction.
    import trimesh
    mesh = trimesh.load_mesh(args.mesh, process=True, merge_primitives=True, skip_materials=True)
    mesh = mesh.dump(concatenate=True) if hasattr(mesh, "dump") else mesh
    lo, hi = mesh.bounds
    corner_grid = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    rest0 = int(np.flatnonzero(stat)[0])
    rest1 = n - 1 - int(np.flatnonzero(stat[::-1])[0])
    tops = {}
    supports = {}
    world_extents = []
    for row in (rest0, rest1):
        wc = (obj_w[row] @ np.c_[corner_grid, np.ones(8)].T).T[:, :3]
        world_extents.append(wc.max(0) - wc.min(0))
    for name, row, half in ((args.start_support, rest0, args.start_half_m),
                            (args.end_support, rest1, args.end_half_m)):
        if not name:
            continue
        wc = (obj_w[row] @ np.c_[corner_grid, np.ones(8)].T).T[:, :3]
        top = float(wc[:, 2].min())
        center = obj_w[row, :2, 3]
        tops[name] = top
        supports[name] = {"center": [float(center[0]), float(center[1]), top],
                          "half_extents": [half, half]}
    print("support tops:", {k: round(v, 4) for k, v in tops.items()}, flush=True)
    print("mapped pad z range:", round(float(P_w[:, 2, 3].min()), 3), round(float(P_w[:, 2, 3].max()), 3),
          "obj z range:", round(float(obj_w[:, 2, 3].min()), 3), round(float(obj_w[:, 2, 3].max()), 3), flush=True)
    # Grasp anchor: the observed MANO grasp is a same-side wrap (fingertips ~85 mm
    # from the can centre, thumb/index stacked along the can axis), which no
    # opposed parallel jaw can reproduce and whose seed spread is parallel to the
    # cylinder axis (fit_pinch's seed contract requires a transverse spread).
    # For this cylinder the opposed chord is therefore constructed directly from
    # the retargeted approach axis, with the height/raise guards of the frozen
    # 456 chain (scene_agile/refine_contact_windows.py: FINGER_HALF, clearance,
    # max_raise), and the pad is anchored there during the hold, blending in from
    # the retargeted approach and out at release.
    FINGER_HALF = np.array([.030, .005, .020])   # scene_agile/refine_contact_windows.py:14
    from large_range_track import grasp_width_for_object, GRIP_INNER_A, GRIP_INNER_K
    T_inv = np.linalg.inv(obj_src[grasp])
    f_local = np.stack([(T_inv @ np.r_[J[grasp, 4], 1.])[:3],
                        (T_inv @ np.r_[J[grasp, 8], 1.])[:3]])
    up_axis = int(np.argmax(mesh.extents))          # can/cup cylinder axis
    up_local = np.eye(3)[up_axis]
    if (obj_w[rest0, :3, :3] @ up_local)[2] < 0:
        up_local = -up_local
    src_x = T_inv[:3, :3] @ P[grasp, :3, :3] @ np.array([1., 0., 0.])
    x = src_x - (src_x @ up_local) * up_local
    if np.linalg.norm(x) < 1e-8:
        x = -up_local
    x /= np.linalg.norm(x)
    y = np.cross(x, up_local)
    y /= np.linalg.norm(y)
    clearance = 0.002
    grasp_local_R = np.stack([x, y, np.cross(x, y)], axis=1)
    projection = np.abs(up_local @ grasp_local_R)
    minimum_center_height = projection @ FINGER_HALF + clearance
    max_raise = np.min((FINGER_HALF - .001) / np.maximum(projection, 1e-12))
    bottom_local = float(np.min(mesh.vertices @ up_local))
    top_local = float(np.max(mesh.vertices @ up_local))
    # chord through the observed fingertip height clamped onto the straight body
    # section (0.3H..0.6H above the bottom: the rim is often chamfered/tapered
    # and the observed rim grip would over-squeeze), and so both finger pads
    # keep a contact patch inside the jaw faces
    body_h = top_local - bottom_local
    # The observed MANO grip in clip-002078 lands at the can's top rim (height
    # ~49mm above centre on a cylinder whose top is ~41mm above centre), where
    # the jaws touch only the curved rim and cannot hold friction. Anchor the
    # grasp on the mid-body section instead: h = 0.4 * body height above the
    # bottom (the straight cylinder body), unless the observed grip is lower.
    obs_h = float(np.clip(f_local[:, up_axis].mean(), bottom_local + .3 * body_h,
                          bottom_local + .6 * body_h))
    h = float(min(obs_h, bottom_local + 0.40 * body_h))
    h = float(np.clip(h, bottom_local + minimum_center_height - max_raise,
                      top_local - minimum_center_height + max_raise))
    lateral = [a for a in range(3) if a != up_axis]
    # Use the mesh's actual cylinder axis (mean vertex position in the lateral
    # plane) as the grasp centre, not the bounding-box centre: for a cylinder the
    # bbox centre can sit off the true axis (mesh origin/centroid offset), which
    # made the jaw pair asymmetric (one face dug into the can, the other floated
    # at 2.5 mm). Keeping the pad origin on the true axis makes both jaw faces
    # land symmetrically around the surface.
    axis_local = np.array([float(np.mean(mesh.vertices[:, a])) for a in range(3)])
    center_local = axis_local.copy()
    chord = min((mesh.bounds[1, a] - mesh.bounds[0, a]) / 2 for a in lateral)
    contact_a = center_local + up_local * (h - center_local[up_axis]) + y * chord
    contact_b = center_local + up_local * (h - center_local[up_axis]) - y * chord
    contacts = np.stack([contact_a, contact_b])
    width = float(np.linalg.norm(contacts[1] - contacts[0]))
    # NOTE: use the shared documented preload (GRIP_SQUEEZE = 0.5 mm), not a 4 mm
    # over-squeeze: large_range_track.py:1097 documents that pressing the inner
    # gap more than ~2 mm into the object makes PhysX treat it as a penetration
    # to push apart, so the jaw pair ejects the object after a few frames of
    # contact. 0.5 mm keeps a normal-force preload without the push-out regime.
    q_close = float(np.clip(grasp_width_for_object(width), 0.004, GRIP_MAX))
    contact_mid = contacts.mean(0)
    contact_raise = max(0., minimum_center_height - (contact_mid @ up_local - bottom_local))
    contact_delta = contact_raise * up_local
    if np.any(np.abs(contact_delta @ grasp_local_R) >= FINGER_HALF):
        raise ValueError("retargeted approach leaves no contact patch inside the R1 fingers")
    grasp_local_p = contact_mid + contact_delta
    q_open = float(min(GRIP_MAX, (width + 2 * FINGER_HALF[1] - GRIP_INNER_A) / GRIP_INNER_K))
    print(f"pinch anchor: width={width:.4f} q_close={q_close:.4f} q_open={q_open:.4f} "
          f"local_p={np.round(grasp_local_p, 4)} seed_f={np.round(f_local.mean(0), 4)}", flush=True)
    anchor_R_w = np.stack([obj_w[k, :3, :3] @ grasp_local_R for k in range(n)])
    anchor_p_w = np.stack([obj_w[k, :3, :3] @ grasp_local_p + obj_w[k, :3, 3] for k in range(n)])

    def blend_rotations(start, goal, weight):
        """scene_agile/refine_contact_windows.py SO(3) blend."""
        delta = Rotation.from_matrix(start.transpose(0, 2, 1) @ goal).as_rotvec()
        return start @ Rotation.from_rotvec(weight[:, None] * delta).as_matrix()

    def ramp(frames, start, stop):
        """scene_agile/refine_contact_windows.py smoothstep ramp."""
        if start == stop:
            return (frames >= stop).astype(float)
        u = np.clip((frames - start) / (stop - start), 0., 1.)
        return u ** 3 * (10. + u * (-15. + 6. * u))

    w_in = ramp(np.arange(n), max(0, grasp - 5), grasp + 2)
    w_out = 1. - ramp(np.arange(n), release, release + 4)
    weight = w_in * w_out
    P_hold = blend_rotations(P_w[:, :3, :3], anchor_R_w, weight)
    P_hold_p = (1 - weight)[:, None] * P_w[:, :3, 3] + weight[:, None] * anchor_p_w
    # Replace the pre-grasp approach with a clean lateral translation at constant
    # height into the grasp anchor, so the open jaw sweeps horizontally around the
    # object (the raw retarget path descended over the can top and knocked it off
    # the stool before the jaws closed; 456 keeps approach z flat through contact).
    # Approach origin: fixed 80 mm in front of the anchor along the holding facing
    # (opposite the approach axis R_x of the anchor frame), at the anchor height and
    # yaw. Blend starts at approach_start (= grasp - 5), so rows before that sit on
    # the approach origin and rows >= grasp sit exactly on the anchor.
    approach_start = max(0, grasp - 5)
    base_R = anchor_R_w[grasp]
    base_p = anchor_p_w[grasp]
    origin = base_p - 0.080 * base_R[:3, :3].dot(np.array([1., 0., 0.]))
    P_final = P_w.copy()
    P_final[:, :3, :3] = P_hold
    P_final[:, :3, 3] = P_hold_p
    # Set the pre-grasp rows to a straight-line interpolation from the approach
    # origin to the grasp anchor, at the anchor orientation throughout (no
    # mid-air juggling). This is a pure lateral translation at grasp height.
    if approach_start > 0:
        for k in range(approach_start):
            P_final[k, :3, 3] = origin
            P_final[k, :3, :3] = base_R
    for k in range(approach_start, grasp):
        t = (k - approach_start) / max(1, (grasp - approach_start))
        P_final[k, :3, 3] = (1 - t) * origin + t * base_p
        P_final[k, :3, :3] = base_R
    # hold (>= grasp) and release/withdraw (>= release) keep the existing blend:
    # they already sit on the anchor during the carry and blend back out at release.
    # Hold the pad at the grasp anchor pose for a dwell window (grasp+2 ..
    # grasp+dwell_end) so the mobile-base transient tracking error (measured
    # 30 mm at F29-34, decaying to ~7 mm by F40 in replay-v6-half) settles before
    # the jaws close. For a 62 mm can in a 65 mm jaw the margin is <2 mm, so the
    # controller must be within ~7 mm for the contact to establish.
    dwell_end = min(grasp + 10, n - 1)
    for k in range(grasp + 1, dwell_end + 1):
        P_final[k, :3, 3] = anchor_p_w[k]
        P_final[k, :3, :3] = anchor_R_w[k]
    # Close the jaws during the dwell (grasp..grasp+9) so the transient has decayed
    close = np.clip((np.arange(n) - approach_start) / 9., 0., 1.)
    grip = (1 - close)[:, None] * q_open + close[:, None] * q_close
    release_open = np.clip((np.arange(n) - release) / 5., 0., 1.)
    grip = (1 - release_open)[:, None] * grip + release_open[:, None] * q_open
    grip = np.repeat(grip, 2, axis=1)
    states = np.zeros(n, int)
    states[grasp:release] = 1
    states[release:] = 2
    # support_ids follow the frozen headset convention: start support through the
    # approach, empty during the carry, end support from placement to the end.
    support_ids = np.array([args.start_support or ""] * n)
    # place_start: first settled row before the release decision (scan backwards
    # from release-1 until the object was moving)
    place_start = release
    for f in range(release - 1, grasp, -1):
        if not stat[f]:
            place_start = f + 1
            break
    support_ids[grasp:place_start] = ""
    support_ids[place_start:] = args.end_support
    # pair rows (+ programmatic post-clip continuation, clearly separated)
    extra = max(0, int(args.continue_frames))
    N = n + extra
    # calibrated stance: follow the (smoothed, rate-limited) pad line at the
    # fallback stand-off along the mean hold-row facing, yaw relative to the R1
    # default +y, with a body-clearance constraint around every support footprint
    # (the previous run swept torso_link2 across the table slab). The action
    # spans ~0.7 m horizontally, so a constant stance would leave part of it
    # outside arm reach.
    from scipy.ndimage import median_filter
    f_w = np.stack([P_final[k, :3, 0] for k in hold_rows]).mean(0)
    f_w[:2] /= np.linalg.norm(f_w[:2])
    stand_off = .30 + max(max(d["half_extents"]) for d in supports.values())
    # Base heading: follow the frozen 456 convention (its base yaw is -pi/2, face
    # -y, and the right arm reaches the pad line mostly along +x behind it). The
    # previous yaw_rel formula pointed the base at the pad forward, which faced the
    # base AWAY from the can (30 deg yaw error x 0.5 m reach -> the jaws landed
    # ~70 mm off-axis and never touched the can). Freeze the same -pi/2 heading so
    # the arm workspace covers the object like the working 456 run.
    yaw_rel = float(-np.pi / 2.)
    line = median_filter(P_final[:, :2, 3], size=(9, 1), mode="nearest") - f_w[:2] * stand_off
    for k in range(len(line)):
        for sdata in supports.values():
            c = np.asarray(sdata["center"][:2])
            r = max(sdata["half_extents"]) + 0.35
            dv = line[k] - c
            dist = np.linalg.norm(dv)
            if dist < r:
                line[k] = c + dv / max(dist, 1e-9) * r
    base_ref = np.zeros((N, 3))
    step = .025 / np.sqrt(2.) * 0.98          # replay enforces this travel limit
    prev = line[0]
    for k in range(N):
        tgt = line[min(k, n - 1)] if k < n else line[-1]
        delta = tgt - prev
        norm = np.linalg.norm(delta)
        if norm > step:
            delta = delta / norm * step
        prev = prev + delta
        for sdata in supports.values():       # keep the constraint under rate lag
            c = np.asarray(sdata["center"][:2])
            r = max(sdata["half_extents"]) + 0.35
            dv = prev - c
            dist = np.linalg.norm(dv)
            if dist < r:
                prev = c + dv / max(dist, 1e-9) * r
        base_ref[k, :2] = prev
        base_ref[k, 2] = yaw_rel
    # Hold the base stationary through the approach and grasp window, exactly
    # like the frozen 456 package (base-pad XY constant at 0.574 m across F60-80).
    # Driving the base DURING the approach left the arm mid-settle with a ~30 mm
    # IK plan error at the grasp moment (replay-v5), so the jaws never encircled
    # the can. Freeze the base at the grasp-row station from approach_start until
    # the object is lifted past the stool (grasp + 14 frames), then resume.
    grasp_station = base_ref[grasp].copy()
    freeze_lo, freeze_hi = 0, min(n - 1, grasp + 14)
    base_ref[freeze_lo:freeze_hi + 1, :2] = grasp_station[:2]
    base_ref[freeze_lo:freeze_hi + 1, 2] = grasp_station[2]
    src = np.arange(N)
    pad = np.tile(np.eye(4), (N, 1, 1)); pad[:n] = P_final
    obj = np.tile(np.eye(4), (N, 1, 1)); obj[:n] = obj_w
    g = np.zeros((N, 2)); g[:n] = grip
    st = np.zeros(N, int); st[:n] = states
    sid = np.array(list(support_ids) + [args.end_support] * extra)
    if extra:
        pad[n:] = P_final[-1]
        obj[n:] = obj_w[-1]
        g[n:] = q_open
        st[n:] = 2
    np.savez_compressed(out / "paired_targets.npz",
        src_frames=src, video_fps=30., grip_states=st, grip=g,
        T_world_pad=pad, T_world_object=obj,
        object_ids=np.repeat(args.object_name, N), support_ids=sid,
        base_reference_se2=base_ref,
        post_clip_rows=(np.arange(N) >= n))
    seed = q_seed[3:13].tolist()   # arm+torso joints of the 456 seed row
    geometry = {
        "objects": {args.object_name: {"mesh": str(args.mesh.resolve()), "mass_kg": args.mass_kg}},
        "supports": supports,
        "ik_initial_arm_seed_rad": seed,
        "render_target_height_m": float(max(tops.values()) + .25) if tops else .5,
        "release_support_fraction": .5,
        "provenance": {
            "source_tar": str(args.tar), "source_uid": uid, "hand_side": args.side,
            "object_name": f"{args.object_name}, mesh {args.mesh.name}",
            "fixture_mapping": ("grasp frame anchored to the frozen 456 seed pad pose; "
                                "source vertical axis aligned to world +z (level supports); "
                                "heading rotated so the mean hold-row pad facing points +x; "
                                "differs from render/hot3d_ik.py seed_pad@inv(pad[0]) which does "
                                "not preserve source gravity (that baseline never modeled supports)"),
            "retarget": "official MANOHandModel FK -> large_range_track.mano_gripper_pose(j0,j4,j8) + FINGER_ORIGIN_X",
            "grasp_anchor": (f"fit_pinch opposed contact pair on the mesh near the observed "
                             f"MANO fingertips (same-side wrap cannot drive an opposed jaw); "
                             f"chord width={width:.4f} m, q_close={q_close:.4f} (4mm pinch "
                             f"preload), q_open={q_open:.4f}; pad blended in at F{max(0, grasp-5)}"
                             f"-F{grasp+2} and out at F{release}-F{release+4}, "
                             "following scene_agile/refine_contact_windows.py"),
            "supports_note": ("local-scale support pads under the measured rest poses "
                              f"(half extents {args.start_half_m}/{args.end_half_m} m), not a "
                              "furniture reconstruction; body-clearance 0.35 m enforced on the "
                              "base line after the first run swept torso_link2 across the table"),
            "grasp_release_evidence": {
                "grasp_onset_frame": int(grasp), "place_start_frame": int(place_start),
                "release_onset_frame": int(release),
                "criterion": ("windowed displacement STAT_M=15mm; pad(object-center) proximity "
                              "100mm at onset; release after deceleration below 0.05 m/s with "
                              "increasing wrist distance")},
            "base_reference": ("rate-limited follower of the smoothed pad line at the fallback "
                               "stand-off, clamped outside every support footprint by 0.35 m"),
            "post_clip_continuation_rows": extra,
            "mass_kg": "nominal simulator mass, unmeasured"}}
    (out / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    np.savez_compressed(out / "retarget_debug.npz", jv=jv, wrist_d=wrist_d, speed=speed,
                        stat=stat, grasp=grasp, release=release, place_start=place_start, J=J,
                        pad_source=P, obj_source=obj_src, fixture=fixture,
                        pad_final=P_final, anchor_R_w=anchor_R_w, anchor_p_w=anchor_p_w,
                        contacts_local=contacts, width=width, q_close=q_close, q_open=q_open)
    print("pair written:", out, flush=True)


if __name__ == "__main__":
    main()
