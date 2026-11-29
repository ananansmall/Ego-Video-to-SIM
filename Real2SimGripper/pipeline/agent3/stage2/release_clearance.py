"""Select a small wrist retreat from measured PhysX hulls and object motion."""
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def shape_vertices(shape):
    if hasattr(shape, "get_half_size"):
        v = np.array(list(product((-1., 1.), repeat=3))) * shape.get_half_size()
    else:
        v = np.asarray(shape.get_vertices()) * np.asarray(shape.get_scale())
    t = shape.get_local_pose().to_transformation_matrix()
    return v @ t[:3, :3].T + t[:3, 3]


def margin(first, second, axes):
    a, b = first @ axes.T, second @ axes.T
    return np.max(np.maximum(a.min(axis=0)-b.max(axis=0), b.min(axis=0)-a.max(axis=0)))


def withdrawal_direction(robot, obj, pad, step_m, dt, support, support_height):
    """Compare small retreat steps before the existing bounded IK and PhysX check."""
    t = obj.entity.get_pose().to_transformation_matrix()
    local = np.concatenate([shape_vertices(sh) for sh in obj.get_collision_shapes()])
    normals = ConvexHull(local).equations[:, :3]
    tool = []
    for link in robot.get_links():
        name = link.get_name()
        if not name.startswith(("right_gripper_", "right_realsense_", "right_arm_link6")):
            continue
        tf = link.entity.get_pose().to_transformation_matrix()
        for shape in link.get_collision_shapes():
            points = shape_vertices(shape) @ tf[:3, :3].T + tf[:3, 3]
            tool.append((points, ConvexHull(points).equations[:, :3]))
    v, w = np.asarray(obj.get_linear_velocity()), np.asarray(obj.get_angular_velocity())
    origin = t[:3, 3]
    com_offset = t[:3, :3] @ np.asarray(obj.get_cmass_local_pose().p)
    fractions = np.arange(1, max(1, round(dt*250))+1)/(dt*250)
    future = []
    for u in fractions:
        delta = Rotation.from_rotvec(w*dt*u).as_matrix()
        future_r = delta @ t[:3, :3]
        future_t = origin + v*dt*u + com_offset - delta @ com_offset
        future.append((local @ future_r.T + future_t, normals @ future_r.T))
    # Independent conservative table-envelope test, using the same box as physics.
    table = None
    if support and all(k in support for k in ("center", "half_extents", "yaw")):
        center, half = np.asarray(support["center"]), np.asarray(support["half_extents"])
        table_axes = Rotation.from_euler("z", float(support["yaw"])).as_matrix().T
        table = (center, half, table_axes)
    directions = [np.zeros(3)]
    approach = -pad[:3, 0]
    up = np.array([0., 0., 1.])
    lateral = np.cross(up, approach)
    if np.linalg.norm(lateral) > 1e-6:
        lateral /= np.linalg.norm(lateral)
    for a, l, z in product((0., 1.), (-1., 0., 1.), (0., 1.)):
        direction = a*approach + l*lateral + z*up
        length = np.linalg.norm(direction)
        if length > 1e-6:
            directions.append(direction/length)
    scores = []
    for direction in directions:
        span = []
        for u, (predicted, axes_obj) in zip(fractions, future):
            for points, axes_tool in tool:
                moved = points + direction*(step_m*u)
                axes = np.vstack((axes_obj, axes_tool, np.eye(3)))
                span.append(margin(moved, predicted, axes))
                if table is not None:
                    center, half, table_axes = table
                    coords = (moved-center) @ table_axes.T
                    gap = np.maximum(coords.min(axis=0) - np.r_[half[:2], 0.],
                                     -np.r_[half[:2], support_height] - coords.max(axis=0))
                    span.append(gap.max())
        scores.append(float(min(span)))
    choice = int(np.argmax(scores))
    if scores[choice] <= 0.:
        choice = 0
    return directions[choice]


def tool_support_lift(robot, measured_pad, target_pad, support):
    """Vertical clearance for the measured hand geometry placed at a goal pad pose."""
    if (not support or "collision_mesh" in support
            or not all(k in support for k in ("center", "half_extents"))):
        return 0.
    goal = target_pad @ np.linalg.inv(measured_pad)
    center, half = np.asarray(support["center"]), np.asarray(support["half_extents"])
    axes = Rotation.from_euler("z", float(support.get("yaw", 0.))).as_matrix()[:2, :2]
    lift = 0.
    for link in robot.get_links():
        if not link.get_name().startswith(("right_gripper_", "right_realsense_")):
            continue
        tf = goal @ link.entity.get_pose().to_transformation_matrix()
        for shape in link.get_collision_shapes():
            points = shape_vertices(shape) @ tf[:3, :3].T + tf[:3, 3]
            xy = (points[:, :2] - center[:2]) @ axes
            if np.all(xy.min(axis=0) <= half) and np.all(xy.max(axis=0) >= -half):
                lift = max(lift, center[2] - points[:, 2].min()
                           + float(shape.get_contact_offset()) + .001)
    return lift


def carry_support_clearance(vertices, supports, support_height):
    """Conservative vertical gap under the carried hull's swept XY footprint."""
    import trimesh

    meshes = []
    for data in supports.values():
        if "collision_mesh" in data:
            triangles = np.asarray(trimesh.load(data["collision_mesh"], force="mesh",
                                                process=False).triangles)
        else:
            box = trimesh.creation.box(extents=[*(2. * np.asarray(data["half_extents"])), support_height])
            rotation = Rotation.from_euler("z", data.get("yaw", 0.)).as_matrix()
            center = np.asarray(data["center"]) - [0., 0., support_height / 2.]
            triangles = box.triangles @ rotation.T + center
        if not triangles.size or not np.isfinite(triangles).all():
            raise ValueError("Carry clearance requires valid support collision geometry")
        xy = triangles[:, :, :2]
        edges = xy - np.roll(xy, 1, axis=1)
        axes = np.stack((-edges[:, :, 1], edges[:, :, 0]), axis=2)
        projections = np.einsum("tvi,tai->tva", xy, axes)
        meshes.append((xy.min(axis=1), xy.max(axis=1), triangles[:, :, 2].max(axis=1),
                       axes, projections.min(axis=1), projections.max(axis=1)))
    radius = float(np.linalg.norm(vertices, axis=1).max())

    def clearance(pose, previous=None):
        hull = vertices @ pose[:3, :3].T + pose[:3, 3]
        inflate = 0.
        if previous is not None:
            hull = np.vstack((hull, vertices @ previous[:3, :3].T + previous[:3, 3]))
            angle = Rotation.from_matrix(previous[:3, :3].T @ pose[:3, :3]).magnitude()
            # The rotating vertex's deviation from its endpoint chord is bounded by r*angle²/8.
            inflate = radius * angle**2 / 8.
        lo = hull[:, :2].min(axis=0) - inflate
        hi = hull[:, :2].max(axis=0) + inflate
        center, half = (hi + lo) / 2., (hi - lo) / 2.
        top = 0.  # The physics scene's ground plane.
        for mesh_lo, mesh_hi, height, axes, proj_lo, proj_hi in meshes:
            rows = np.flatnonzero(np.all((mesh_lo <= hi) & (mesh_hi >= lo), axis=1))
            normal = axes[rows]
            box_mid = normal @ center
            box_half = np.abs(normal) @ half
            intersects = np.all((proj_lo[rows] <= box_mid + box_half)
                                & (proj_hi[rows] >= box_mid - box_half), axis=1)
            # ponytail: use the highest overlapped triangle vertex as an upper bound.
            # Clip that triangle to the footprint if this overestimates sloped geometry.
            top = max(top, float(height[rows[intersects]].max(initial=0.)))
        return (float(hull[:, 2].min()) - inflate - top) * 1000.

    return clearance
