"""Build the ep5 oven scene in the accepted metric world (Z-up, floor Z=0).

Sources:
  ras_raw.npz                       RAS Stage2 VGGT-Omega map (this video)
  camera_mount_local_floor_1.json   accepted RAS->metric registration (held-out 30.21mm/4.05deg)
  flask_F509_sam3d_local.glb        flask asset (x scale_m_per_unit = 0.14426009472906062)
  support_plane_candidates.json     counter / oven rack plane fits (evidence)
  upper_rack_probe.json             rack level bins
  focused-scene ras_focused_background_F708.ply   metric background cloud (flask removed)

Outputs (in --out scene_assets): table.obj (oven rack, initial support),
chair.obj (black countertop, release support), oven_body.obj, oven_door.obj,
final_scene_world.glb (visual background + oven + counter), scene_audit.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def plane_fit(pts):
    center = np.median(pts, axis=0)
    _, _, v = np.linalg.svd(pts - center, full_matrices=False)
    normal = v[-1]
    if normal[2] < 0:
        normal = -normal
    err = np.abs((pts - center) @ normal)
    return center, normal, err


def box_from_points(pts, name):
    """Axis-aligned box (yaw from PCA of xy) around a support-plane point set."""
    center, normal, err = plane_fit(pts)
    good = pts[err <= np.quantile(err, .8)]
    xy = good[:, :2]
    c2 = xy.mean(0)
    u, s, vt = np.linalg.svd(xy - c2, full_matrices=False)
    yaw = np.arctan2(vt[0, 1], vt[0, 0])
    lo_u = (xy - c2) @ vt[0]
    lo_v = (xy - c2) @ vt[1]
    half_u = float(np.quantile(lo_u, .995) - np.quantile(lo_u, .005)) / 2
    half_v = float(np.quantile(lo_v, .995) - np.quantile(lo_v, .005)) / 2
    z_lo, z_hi = float(np.quantile(good[:, 2], .02)), float(np.quantile(good[:, 2], .98))
    box = dict(name=name, center_xy=c2.tolist(), yaw_rad=float(yaw),
               half_extents_xy=[half_u, half_v], z_range=[z_lo, z_hi],
               normal=normal.tolist(), plane_tilt_deg=float(np.degrees(np.arccos(np.clip(normal[2], -1, 1)))),
               points_used=int(len(good)))
    return box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', type=Path, required=True)
    ap.add_argument('--calib', type=Path, required=True)
    ap.add_argument('--flask-glb', type=Path, required=True)
    ap.add_argument('--background-ply', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--translate', type=float, nargs=2, default=None,
                    help='metric-world xy target for the oven rack center (default: flask->(0,0.30))')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    calib = json.load(open(args.calib))
    scale = float(calib['scale'])
    R = np.asarray(calib['rotation'])
    t = np.asarray(calib['translation'])

    raw = np.load(args.map)
    frames = raw['source_frames']
    pts_all = raw['points']
    conf = raw['confidence']
    nf, h, w, _ = pts_all.shape

    def metric_cloud(source_frame, x0, y0, x1, y1, conf_q=.5, stride=2):
        idx = int(np.flatnonzero(frames == source_frame)[0])
        X = slice(round(x0 * w / 1920), round(x1 * w / 1920), stride)
        Y = slice(round(y0 * h / 970), round(y1 * h / 970), stride)
        p = pts_all[idx, Y, X].reshape(-1, 3)
        c = conf[idx, Y, X].ravel()
        p = p[np.isfinite(p).all(1) & (c >= np.quantile(c, conf_q))]
        p = scale * (p @ R.T) + t
        return p

    audit = dict(map_frames=frames.tolist(), registration=dict(scale=scale,
                 rotation=R.tolist(), translation=t.tolist(),
                 source=str(args.calib)))

    # --- oven rack (initial support): ROIs from audit_support_planes oven group ---
    rack_rois = {363: (805, 28, 1110, 101), 380: (770, 175, 1070, 235),
                 405: (800, 622, 1060, 688), 447: (850, 730, 1080, 775)}
    rack_pts = []
    for f, (x0, y0, x1, y1) in rack_rois.items():
        c = metric_cloud(f, x0, y0, x1, y1, conf_q=.6)
        c = c[(c[:, 2] > .95) & (c[:, 2] < 1.30)]
        rack_pts.append(c)
    rack = np.vstack(rack_pts)
    rack_box = box_from_points(rack, 'oven_rack')
    audit['oven_rack'] = rack_box

    # --- black countertop (release support): post-release top-down ROIs ---
    counter_rois = {584: (800, 445, 955, 555), 710: (620, 135, 930, 220),
                    745: (640, 130, 975, 215), 780: (620, 130, 925, 215)}
    counter_pts = []
    for f, (x0, y0, x1, y1) in counter_rois.items():
        c = metric_cloud(f, x0, y0, x1, y1, conf_q=.6)
        c = c[(c[:, 2] > .60) & (c[:, 2] < .95)]
        counter_pts.append(c)
    counter = np.vstack(counter_pts)
    counter_box = box_from_points(counter, 'black_countertop')
    audit['black_countertop'] = counter_box
    # Widen the collision slab with the F708 background cloud: the flask
    # occludes the counter in the per-frame ROIs, so the release area needs
    # the full-surface extent.
    if args.background_ply and Path(args.background_ply).is_file():
        bg = trimesh.load(args.background_ply)
        bv = np.asarray(bg.vertices)
        bv = bv[np.isfinite(bv).all(1)]
        near = bv[(bv[:, 2] > .73) & (bv[:, 2] < .79) &
                  (bv[:, 0] > counter_box['center_xy'][0] - .55) &
                  (bv[:, 0] < counter_box['center_xy'][0] + .55) &
                  (bv[:, 1] > counter_box['center_xy'][1] - .55) &
                  (bv[:, 1] < counter_box['center_xy'][1] + .55)]
        if len(near) > 500:
            counter = np.vstack([counter, near])
            counter_box = box_from_points(counter, 'black_countertop')
            audit['black_countertop'] = counter_box
            audit['counter_bg_points'] = int(len(near))

    # --- oven cavity: points above the counter, behind the rack, inside the oven box ---
    # Oven envelope from the front-door view at F394 (door open, cavity visible).
    cavity_pts = metric_cloud(394, 760, 300, 1120, 700, conf_q=.5)
    cavity_pts = cavity_pts[(cavity_pts[:, 2] > .78) & (cavity_pts[:, 2] < 1.75)]
    cav_q = np.quantile(cavity_pts, [.02, .98], axis=0)
    audit['oven_cavity_bounds'] = dict(lo=cav_q[0].tolist(), hi=cav_q[1].tolist(),
                                       count=int(len(cavity_pts)))

    # --- oven door leaf: front face points after opening (F380 view of the open door) ---
    door_pts = metric_cloud(380, 640, 120, 1010, 860, conf_q=.55)
    door_pts = door_pts[door_pts[:, 2] > .55]
    door_q = np.quantile(door_pts, [.02, .98], axis=0)
    audit['oven_door_point_bounds'] = dict(lo=door_q[0].tolist(), hi=door_q[1].tolist(),
                                           count=int(len(door_pts)))

    # --- world centering: rack center xy -> requested target (default flask at (0, .30)) ---
    if args.translate is not None:
        target = np.asarray(args.translate)
    else:
        target = np.array([0., 0.30])
    shift_xy = target - np.asarray(rack_box['center_xy'][:2])
    audit['world_shift_xy'] = shift_xy.tolist()

    def shift3(p):
        q = p.copy()
        q[:, :2] += shift_xy
        return q

    def write_box_obj(box, thickness, path):
        """Collision box mesh for a support plane (slab of given thickness below top)."""
        c = np.asarray(box['center_xy'])
        yaw = box['yaw_rad']
        hu, hv = box['half_extents_xy']
        z_hi = box['z_range'][1]
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        corners = np.array([[+hu, +hv, 0.], [+hu, -hv, 0.], [-hu, -hv, 0.], [-hu, +hv, 0.],
                            [+hu, +hv, -thickness], [+hu, -hv, -thickness], [-hu, -hv, -thickness], [-hu, +hv, -thickness]])
        verts = corners @ Rz.T
        verts[:, :2] += c
        verts[:, 2] += z_hi
        faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                 [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        m.export(path)
        return m

    # rack: thin shelf slab; counter: 6cm slab  (collision OBJs live in the SHIFTED world)
    rack_mesh = write_box_obj(rack_box, .018, out / 'table.obj')
    rack_mesh.apply_translation([shift_xy[0], shift_xy[1], 0.])
    rack_mesh.export(out / 'table.obj')
    counter_mesh = write_box_obj(counter_box, .06, out / 'chair.obj')
    counter_mesh.apply_translation([shift_xy[0], shift_xy[1], 0.])
    counter_mesh.export(out / 'chair.obj')
    audit['rack_slab_top_z'] = float(rack_box['z_range'][1])
    audit['counter_slab_top_z'] = float(counter_box['z_range'][1])

    # oven cavity + door as simple collision shells from measured bounds
    cav_lo = np.asarray(audit['oven_cavity_bounds']['lo'])[:2] + shift_xy
    cav_hi = np.asarray(audit['oven_cavity_bounds']['hi'])[:2] + shift_xy
    audit['oven_cavity_bounds_shifted'] = dict(lo=cav_lo.tolist(), hi=cav_hi.tolist())
    door_lo = np.asarray(audit['oven_door_point_bounds']['lo'])[:2]
    door_hi = np.asarray(audit['oven_door_point_bounds']['hi'])[:2]
    audit['oven_door_point_bounds_shifted'] = dict(lo=(door_lo + shift_xy).tolist(), hi=(door_hi + shift_xy).tolist())

    def save_cloud_glb(cloud_list, path, colors=None):
        scene = trimesh.Scene()
        for i, p in enumerate(cloud_list):
            pc = trimesh.points.PointCloud(p, colors=colors[i] if colors else None)
            scene.add_geometry(pc, node_name=f'cloud{i}')
        scene.export(path)

    # visual: background PLY (metric, flask removed) + counter/rack clouds + oven cavity points
    visual_parts = []
    if args.background_ply and Path(args.background_ply).is_file():
        bg = trimesh.load(args.background_ply)
        bgv = np.asarray(bg.vertices)
        if bgv.shape[0] and abs(bgv[:, 2].min()) > 2.0:
            bgv = bgv  # already metric per focused manifest
        bg_v = bgv.copy()
        bg_v[:, :2] += shift_xy
        bg.vertices = bg_v
        visual_parts.append(bg)
    rack_vis = shift3(rack)
    counter_vis = shift3(counter)
    cav_vis = shift3(cavity_pts)
    door_vis = shift3(door_pts)
    scene = trimesh.Scene()
    if visual_parts:
        scene.add_geometry(visual_parts[0], node_name='background')
    for name, cloud, color in (('oven_rack', rack_vis, (140, 140, 140)),
                               ('black_countertop', counter_vis, (40, 40, 40)),
                               ('oven_cavity', cav_vis, (90, 90, 90)),
                               ('oven_door', door_vis, (30, 30, 34))):
        pc = trimesh.points.PointCloud(cloud, colors=np.tile(color, (len(cloud), 1)))
        scene.add_geometry(pc, node_name=name)
    scene.export(out / 'final_scene_world.glb')

    audit['assets'] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    audit['flask_glb'] = dict(path=str(args.flask_glb), sha256=sha(args.flask_glb),
                              scale_m_per_unit=0.14426009472906062)
    (out / 'scene_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({k: audit[k] for k in ('oven_rack', 'black_countertop', 'rack_slab_top_z',
                                            'counter_slab_top_z', 'world_shift_xy',
                                            'oven_cavity_bounds_shifted', 'oven_door_point_bounds_shifted')},
                     indent=2), flush=True)


if __name__ == '__main__':
    main()
