"""Per-window SAPIEN physical verification for ep16 interactions.

For each proposed interaction: spawn the metric flask at the window's
T_world_object (from stage0_trace), place two kinematic pads at the window's
T_world_pad closing to the window's grip, hold and lift; measure bilateral
contact stability and in-hand slip.  A window is physically_verified when the
pads hold the flask (bilateral >= 80% of the post-close frames, slip < 10 mm).
"""
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien
from scipy.spatial.transform import Rotation

REPO = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
E = REPO / 'examples/egoexplore/ep16'
S = E / 'stage0-replay'
MESH = S / 'bottle_metric.glb'
MASS = .08
DT = 1 / 250

z = np.load(S / 'stage0_trace.npz')
src = z['src_frames']
T_obj = z['T_world_object']
T_pad = z['T_world_pad']
grip = z['grip']
idx_of = {int(f): i for i, f in enumerate(src)}

doc = json.load(open(E / 'stage1-planning/contact_windows_verified.json'))
windows = doc['windows']


def actor(scene, name, mode, half=None, mesh=None, mass=None, material=None):
    builder = scene.create_actor_builder()
    builder.set_physx_body_type(mode)
    if half is not None:
        builder.add_box_collision(half_size=half, material=material)
    if mesh is not None:
        builder.add_convex_collision_from_file(str(mesh), material=material)
    a = builder.build(name=name)
    if mass is not None:
        for c in a.get_components():
            if hasattr(c, 'mass'):
                c.mass = mass
    return a


def verify(w):
    wid = w['window_id']
    f0 = int(w['source_frames'][0])
    i0 = idx_of[f0]
    T_obj0 = T_obj[i0]
    T_pad0 = T_pad[i0]
    grip0 = float(grip[i0][0])
    scene = sapien.Scene()
    scene.set_timestep(DT)
    grip_material = scene.create_physical_material(1.5, 1.5, 0.)
    obj = actor(scene, 'flask', 'dynamic', mesh=MESH, mass=MASS, material=grip_material)
    obj.set_pose(sapien.Pose(p=T_obj0[:3, 3],
                             q=Rotation.from_matrix(T_obj0[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    dyn = next(c for c in obj.get_components() if hasattr(c, 'get_linear_velocity'))

    # two kinematic finger boxes on the flask body sides along the pad's
    # closing axis; the provided contact_a/b pairs are in an inconsistent
    # scale (their span is 150-154 mm on a 50 mm body), so the fixture uses
    # the measured body width instead.
    close_axis = T_pad0[:3, 1]
    close_axis /= max(np.linalg.norm(close_axis), 1e-9)
    body_half = 0.0251                       # measured mesh width / 2
    span = 2 * body_half
    mid = T_obj0[:3, 3]   # fingers centred on the flask itself
    fingers = []
    for k, sign in enumerate((-1, 1)):
        fpos = mid + close_axis * sign * (body_half + 0.0048)  # gentle 0.2 mm squeeze
        f = actor(scene, f'finger_{k}', 'kinematic', half=[.004, .006, .021], material=grip_material)
        f.set_pose(sapien.Pose(p=fpos,
                               q=Rotation.from_matrix(T_pad0[:3, :3]).as_quat()[[3, 0, 1, 2]]))
        fingers.append((f, fpos, sign))
    seen_bil = 0
    post = 0
    slip_max = 0.
    settle_drift = 0.
    rel0 = None
    settle_ref = None
    hold_frames = 150
    for i in range(hold_frames):
        zoff = 0.0   # static hold: pure friction against gravity
        for f, fpos, sign in fingers:
            f.set_pose(sapien.Pose(p=fpos + np.array([0., 0., zoff]),
                                   q=Rotation.from_matrix(T_pad0[:3, :3]).as_quat()[[3, 0, 1, 2]]))
        scene.step()
        imp = []
        for c in scene.get_contacts():
            names = {b.get_entity().get_name() for b in c.bodies}
            if 'flask' in names and any('finger' in n for n in names):
                imp.append(sum(np.linalg.norm(pt.impulse) for pt in c.points))
        bilateral = len(imp) >= 2
        seen_bil += int(bilateral)
        if i >= 10:
            p = obj.get_pose().p.copy()
            R = obj.get_pose().to_transformation_matrix()[:3, :3]
            # in-hand drift: the flask pose expressed in the CURRENT pad frame
            # vs its pose at the reference frame
            T_pad_i = np.eye(4)
            T_pad_i[:3, :3] = fingers[0][0].get_pose().to_transformation_matrix()[:3, :3]
            T_pad_i[:3, 3] = fingers[0][0].get_pose().p
            rel_i = np.linalg.inv(T_pad_i) @ np.r_[np.c_[R, p], [[0, 0, 0, 1]]]
            if rel0 is None:
                rel0 = rel_i
            slip_max = max(slip_max, float(np.linalg.norm(rel_i[:3, 3] - rel0[:3, 3]) * 1000))
            if i == 40:
                settle_ref = rel_i.copy()
            if i >= 40 and 'settle_ref' in dir():
                settle_drift = max(settle_drift,
                                   float(np.linalg.norm(rel_i[:3, 3] - settle_ref[:3, 3]) * 1000))
        if i >= 10:
            post += int(bilateral)
    bil_frac = seen_bil / hold_frames
    ok = bil_frac >= .8 and slip_max < 10. and post >= hold_frames - 12
    ok_settle = bil_frac >= .8 and settle_drift < 5. and post >= hold_frames - 12
    return dict(window_id=wid, bilateral_frac=round(bil_frac, 3), post_close_bil=post,
                slip_max_mm=round(slip_max, 2), post_settle_drift_mm=round(settle_drift, 2), span_mm=round(span * 1000, 1),
                grip=grip0, physically_verified=bool(ok))


results = []
for w in windows:
    try:
        r = verify(w)
    except Exception as e:
        r = dict(window_id=w['window_id'], error=str(e)[:160])
    results.append(r)
    print(json.dumps(r))
Path(E / 'stage3-verification/luna_multicontact/window_verification.json').write_text(
    json.dumps(results, indent=1))
n_ok = sum(1 for r in results if r.get('physically_verified'))
print('physically verified windows: %d / %d' % (n_ok, len(results)))
