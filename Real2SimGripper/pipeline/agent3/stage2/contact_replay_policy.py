"""Replay priorities and rigid transport targets from a real 250 Hz probe."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def locked_xy_drift_mm(base_xy, locked):
    """Distance to the position preceding each continuous lock, in mm."""
    drift = np.full(len(locked), np.nan)
    for i in np.flatnonzero(locked):
        if i == 0 or not locked[i-1]:
            anchor = base_xy[max(0, i-1), :2]
        drift[i] = 1000. * np.linalg.norm(base_xy[i, :2] - anchor)
    return drift


def slip_preload_width(width, floor, rest_span_m, anchor, pads, objects):
    """Reduce each finger target for new downward slip of the object in the pad frame."""
    previous, current = np.linalg.solve(pads, objects)[:, :3, 3]
    down = -pads[-1, 2, :3]
    held_center = np.linalg.inv(anchor)[:3, 3]
    excess = np.dot(current - held_center, down) - rest_span_m
    growth = np.dot(current - previous, down)
    correction = max(0., min(excess, growth)) / 2.
    return min(width, max(floor, width - correction))


def station_ready(measured, issued, goal, xy_step, yaw_step):
    """Authorize interaction only after issuing the fixed station and measuring a dwell."""
    if len(measured) < 2 or not np.allclose(issued, goal, atol=1e-8, rtol=0):
        return False
    displacement = measured - measured[-1]
    error = measured[-1] - goal
    yaw = np.arctan2(np.sin(displacement[:, 2]), np.cos(displacement[:, 2]))
    yaw_error = np.arctan2(np.sin(error[2]), np.cos(error[2]))
    return bool(np.linalg.norm(error[:2]) <= 2*xy_step and abs(yaw_error) <= 2*yaw_step
                and np.max(np.linalg.norm(displacement[:, :2], axis=1)) <= .5*xy_step
                and np.max(np.abs(yaw)) <= .5*yaw_step)


def aperture_state_edges(states, widths, tolerance=.002):
    """Recognize gradual commanded closure/opening across an authored state."""
    boundaries = np.r_[0, np.flatnonzero(states[1:] != states[:-1])+1, len(widths)]
    close, opened = [], []
    for start, end in zip(boundaries[1:-1], boundaries[2:]):
        segment = widths[start:end] - widths[start-1]
        below, above = np.flatnonzero(segment < -tolerance), np.flatnonzero(segment > tolerance)
        if below.size and (not above.size or below[0] < above[0]):
            close.append(int(start + below[0]))
        elif above.size:
            opened.append(int(start + above[0]))
    return close, opened


def right_aperture(request, previous, settled, holding, release_authorized, secured_preload=False):
    """Hold an unsettled close or an in-hand opening without release authorization."""
    if request < previous and not (settled or (holding and secured_preload)):
        return previous
    if request > previous and holding and not release_authorized:
        return previous
    return request


def measured_jaw_opening(measured, before, target, tolerance=.001):
    """Recognize an opening when either jaw was already at the release target."""
    moved = measured > before + tolerance
    already_open = (before >= target - tolerance) & (measured >= target - tolerance)
    return bool(np.any(moved) and np.all(moved | already_open))


def source_carry_phase(travel_rows):
    """Eased sample coordinates in the original transport path."""
    ramp = min(5, max(1, travel_rows // 4))
    row = np.arange(travel_rows)
    speed = np.minimum(1., (np.minimum(row, row[::-1]) + .5) / ramp)
    phase = np.cumsum(speed) / speed.sum()
    phase[-1] = 1.
    return phase


def anchored_carry_reference(start_object, goal_object, object_to_pad, start_base, goal_base,
                             collision_vertices, origin_top, hold_mm, travel_rows, lower_rows,
                             source_objects=None, local_clearance=None, source_base=None,
                             preserve_source_geometry=False, local_height_step_m=None):
    """Sample a smooth, height-safe transport and a stationary lowering phase.

    The start poses are the previous physical observation and issued base at
    carry authorization. Use the supplied object path when present, or interpolate
    the endpoints. The caller owns obstacle checks and whole-body feasibility.
    """
    if travel_rows < 1 or lower_rows < 1:
        raise ValueError("carry and lower phases require at least one row each")
    if not np.isfinite(origin_top) or not np.isfinite(hold_mm) or hold_mm < 0:
        raise ValueError("carry reference requires a measured origin and a finite clearance")
    if local_height_step_m is not None and (
            not np.isfinite(local_height_step_m) or local_height_step_m <= 0
            or not preserve_source_geometry or local_clearance is None):
        raise ValueError("local height requires preserved source geometry and a positive swept clearance step")
    vertices = np.asarray(collision_vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("carry reference requires finite object collision vertices")

    def progress(count):
        t = np.arange(1, count+1, dtype=float)/count
        return t**3 * (10. + t*(-15. + 6.*t))

    advance = progress(travel_rows)
    start_r = Rotation.from_matrix(start_object[:3, :3])
    goal_r = Rotation.from_matrix(goal_object[:3, :3])
    travel = np.broadcast_to(np.eye(4), (travel_rows, 4, 4)).copy()
    travel[:, :3, :3] = (start_r * Rotation.from_rotvec(
        advance[:, None]*(start_r.inv()*goal_r).as_rotvec())).as_matrix()
    travel[:, :2, 3] = start_object[:2, 3] + advance[:, None]*(goal_object[:2, 3]-start_object[:2, 3])
    initial_bottom = start_object[2, 3] + np.min(vertices @ start_object[2, :3])
    floor_z = origin_top + hold_mm/1000.
    if initial_bottom + 1e-9 < floor_z:
        raise ValueError("carry cannot start below the required transport clearance")
    travel[:, 2, 3] = initial_bottom - np.min(vertices @ travel[:, 2, :3].T, axis=0)
    if source_objects is not None:
        source = np.asarray(source_objects, dtype=float)
        if source.ndim != 3 or source.shape[1:] != (4,4) or len(source) < 2 or not np.isfinite(source).all():
            raise ValueError("source carry requires at least two finite rigid pose rows")
        # Ease the source clock only near its boundaries, keeping the interior path.
        phase = source_carry_phase(travel_rows)
        seam = phase**3 * (10. + phase*(-15. + 6.*phase))
        clock = np.linspace(0., 1., len(source))
        src_r = Rotation.from_matrix(source[:, :3, :3])
        start_delta = start_object[:3, 3] - source[0, :3, 3]
        end_delta = goal_object[:3, 3] - source[-1, :3, 3]
        start_rotation = start_r * src_r[0].inv()
        end_rotation = goal_r * src_r[-1].inv()
        start_weight, end_weight = 1. - seam, seam
        if preserve_source_geometry:
            # Taper only over the travel needed to absorb each pose mismatch.
            # A quintic has a 1.875 peak slope. Allow twice each correction
            # when there is room, and fit both transitions on short paths.
            radius = np.linalg.norm(vertices, axis=1).max()
            source_distance = np.r_[0., np.cumsum(np.linalg.norm(
                np.diff(source[:, :3, 3], axis=0), axis=1))]
            distance = source_distance[-1]
            if distance > 0.:
                widths = 2. * np.array([np.linalg.norm(start_delta) + radius * start_rotation.magnitude(),
                                        np.linalg.norm(end_delta) + radius * end_rotation.magnitude()])
                widths /= max(1., widths.sum() / distance)
                along = np.interp(phase, clock, source_distance)
                bounds = np.clip(np.array([along, distance - along]) /
                                 np.maximum(widths[:, None], 1e-12), 0., 1.)
                start_weight, end_weight = 1. - bounds**3 * (10. + bounds * (-15. + 6. * bounds))
                start_weight[-1], end_weight[-1] = 0., 1.
        correction = (Rotation.from_rotvec(start_weight[:, None] * start_rotation.as_rotvec())
                      * Rotation.from_rotvec(end_weight[:, None] * end_rotation.as_rotvec())
                      if preserve_source_geometry else Slerp(
                          [0., 1.], Rotation.concatenate([start_rotation, end_rotation]))(seam))
        travel[:, :3, :3] = (correction * Slerp(clock, src_r)(phase)).as_matrix()
        src_xyz = np.column_stack([np.interp(phase, clock, values) for values in source[:, :3, 3].T])
        travel[:, :3, 3] = src_xyz + start_weight[:, None] * start_delta + end_weight[:, None] * end_delta
        if local_height_step_m is not None:
            # Keep the screened XY and orientation seams. Compute the Z
            # lift from swept supports, plus any required terminal hover.
            travel[:, 2, 3] -= end_weight * end_delta[2]
            final_lift = max(0., goal_object[2, 3] - travel[-1, 2, 3])
        bottom = travel[:, 2, 3] + np.min(vertices @ travel[:, 2, :3].T, axis=0)
        if local_clearance is None:
            travel[:, 2, 3] += np.maximum(0., initial_bottom-bottom)
        else:
            # Raising both endpoints by the swept deficit preserves the segment's clearance.
            # A measured start is immutable; refuse an unsafe first sweep.
            previous = start_object
            lift = np.zeros(travel_rows)
            for k, pose in enumerate(travel):
                deficit = max(0., hold_mm - local_clearance(pose, previous)) / 1000.
                if k:
                    lift[k-1] = max(lift[k-1], deficit)
                lift[k] = deficit
                previous = pose
            if local_height_step_m is not None:
                lift[-1] = max(lift[-1], final_lift)
                # The smallest envelope above the swept deficits under
                # the same per-row motion budget in either direction.
                for k in range(travel_rows - 2, -1, -1):
                    lift[k] = max(lift[k], lift[k+1] - local_height_step_m)
                for k in range(1, travel_rows):
                    lift[k] = max(lift[k], lift[k-1] - local_height_step_m)
            travel[:, 2, 3] += lift
            if local_clearance(travel[0], start_object) + 1e-6 < hold_mm:
                raise ValueError("source carry cannot join the first segment above local clearance")

    lower_fraction = progress(lower_rows)
    lower = np.broadcast_to(goal_object, (lower_rows, 4, 4)).copy()
    lower[:, 2, 3] = travel[-1, 2, 3] + lower_fraction*(goal_object[2, 3]-travel[-1, 2, 3])
    object_targets = np.concatenate((travel, lower))
    base_delta = np.asarray(goal_base) - start_base
    base_delta[2] = np.arctan2(np.sin(base_delta[2]), np.cos(base_delta[2]))
    base_travel = start_base + advance[:, None]*base_delta
    if source_base is not None:
        route = np.asarray(source_base, dtype=float).copy()
        if source_objects is None or route.shape != (len(source_objects), 3) or not np.isfinite(route).all():
            raise ValueError("source base route must align with the source object path")
        route[:, 2] = np.unwrap(route[:, 2])
        route[:, 2] += 2*np.pi*np.round((start_base[2]-route[0, 2])/(2*np.pi))
        base_travel = np.column_stack([np.interp(phase, clock, axis) for axis in route.T])
        base_travel += (1-seam[:, None])*(start_base-route[0])
    elif source_objects is not None:
        base_travel[:, :2] = start_base[:2] + travel[:, :2, 3] - start_object[:2, 3]
    base_targets = np.concatenate((base_travel, np.repeat(base_travel[-1:], lower_rows, axis=0)))
    return object_targets, object_targets @ object_to_pad, base_targets


def retarget_station(route, travel_rows, destination, *, by_distance=False):
    """Keep the carry seam and ease XY and yaw to the screened station."""
    if travel_rows < 2 or travel_rows > len(route):
        raise ValueError("Station splice requires at least two travel control rows")
    offset = np.asarray(destination, float) - route[travel_rows - 1]
    offset[2] = np.arctan2(np.sin(offset[2]), np.cos(offset[2]))
    progress = np.linspace(0., 1., travel_rows)
    if by_distance:
        # Preserve stationary pivots in the source route.
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:travel_rows, :2], axis=0), axis=1))]
        if distance[-1] > 1e-9:
            progress = distance / distance[-1]
    ramp = progress ** 2 * (3. - 2. * progress)
    adjusted = route.copy()
    adjusted[:travel_rows] += ramp[:, None] * offset
    adjusted[travel_rows:] = adjusted[travel_rows - 1]
    return adjusted, offset, np.r_[ramp, np.ones(len(route) - travel_rows)]


def passive_release_bounds(limits, previous, measured, row_step, substeps):
    """Reserve a command increment and observed tracking lag inside mechanical limits."""
    lo, hi = np.asarray(limits, float).T
    reserve = np.maximum(row_step / substeps, np.abs(measured - previous))
    reserve = np.minimum(reserve, np.minimum(.5 * row_step, .25 * (hi - lo)))
    return np.maximum(lo + reserve, previous - row_step), np.minimum(hi - reserve, previous + row_step), reserve


def bounded_pad_step(current, target, position_step, angle_step):
    """Advance toward a rejoin target without a discontinuity in either pose component."""
    result = current.copy()
    delta = target[:3, 3] - current[:3, 3]
    relative = Rotation.from_matrix(current[:3, :3].T @ target[:3, :3]).as_rotvec()
    result[:3, 3] += delta * min(1., position_step / max(np.linalg.norm(delta), 1e-9))
    result[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(
        relative * min(1., angle_step / max(np.linalg.norm(relative), 1e-9))).as_matrix()
    return result


def bounded_release_rejoin(current, previous, source, center, keepout, position_step, angle_step):
    """Take a bounded source step, or climb around its object keep-out."""
    def clear(candidate):
        delta = candidate[:3, 3] - current[:3, 3]
        closest = current[:3, 3] + delta * np.clip(
            (center - current[:3, 3]) @ delta / max(delta @ delta, 1e-12), 0., 1.)
        return np.linalg.norm(closest - center) >= keepout

    candidate = bounded_pad_step(previous, source, position_step, angle_step)
    if clear(candidate):
        return candidate
    # Use the same motion budget to climb above the sphere before crossing it.
    above = current.copy()
    above[2, 3] = max(above[2, 3], center[2] + keepout + position_step)
    candidate = bounded_pad_step(previous, above, position_step, angle_step)
    return candidate if clear(candidate) else None


def independent_rest_window(steps, supported, positions, max_span_m):
    """Find the first full second of continuous independent support at 250 Hz."""
    elapsed = np.r_[0, np.cumsum(steps)]
    for start in np.flatnonzero(supported):
        end = int(np.searchsorted(elapsed, elapsed[start] + 250))
        if end >= len(elapsed):
            break
        if supported[start:end].all() and np.linalg.norm(np.ptp(positions[start:end], axis=0)) <= max_span_m:
            return int(start), end
    return None


def body_support_clearance(robot, supports, support_height):
    """Conservative torso and chassis clearance to support collision proxies, in metres."""
    import trimesh

    centers, half_sizes, rotations = [], [], []
    for support in supports.values():
        if "collision_mesh" in support:
            bounds = trimesh.load(support["collision_mesh"], force="mesh", process=False).bounds
            centers.append(bounds.mean(axis=0))
            half_sizes.append(np.ptp(bounds, axis=0) / 2.)
            rotations.append(np.eye(3))
        else:
            centers.append(np.asarray(support["center"]) - [0., 0., support_height / 2.])
            half_sizes.append([*support["half_extents"], support_height / 2.])
            rotations.append(Rotation.from_euler("z", support.get("yaw", 0.)).as_matrix())
    centers, half_sizes, rotations = map(np.asarray, (centers, half_sizes, rotations))

    body = []
    for link in robot.get_links():
        name = link.get_name()
        if name != "base_link" and not name.startswith(("torso_link", "wheel_motor_link", "steer_motor_link")):
            continue
        shapes = []
        for shape in link.get_collision_shapes():
            if not hasattr(shape, "get_vertices"):
                continue
            points = np.asarray(shape.get_vertices())
            if points.ndim != 2 or not len(points):
                continue
            center = (points.min(axis=0) + points.max(axis=0)) / 2.
            local = shape.get_local_pose().to_transformation_matrix()
            shapes.append((local[:3, :3] @ center + local[:3, 3],
                           np.linalg.norm(points - center, axis=1).max()))
        if shapes:
            sh_centers, sh_radii = zip(*shapes)
            body.append((link, np.asarray(sh_centers), np.asarray(sh_radii)))
    if not len(centers) or not body:
        raise ValueError("Carry clearance requires support geometry and R1 body collision shapes")

    radii = np.concatenate([radii for _, _, radii in body])[:, None]

    def clearance():
        world = []
        for link, local, _ in body:
            transform = link.get_pose().to_transformation_matrix()
            world.append(local @ transform[:3, :3].T + transform[:3, 3])
        delta = np.concatenate(world)[:, None, :] - centers
        box_coordinates = np.einsum("nbi,bij->nbj", delta, rotations)
        distances = np.abs(box_coordinates) - half_sizes
        return (np.linalg.norm(np.maximum(distances, 0.), axis=2)
                + np.minimum(distances.max(axis=2), 0.) - radii).ravel()

    return clearance


@dataclass
class ContactPlan:
    pad: np.ndarray
    holder: np.ndarray
    measured_anchor: np.ndarray
    command_anchor: np.ndarray
    source_windows: list
    aperture: np.ndarray


def contact_plan(source_frames, target_pad, target_object, width, observed,
                 actual_pad, actual_object, bilateral_steps, support_steps, step_counts):
    """Lock only intervals demonstrated in the pilot, from sustained lift to opening intent."""
    pad = target_pad.copy()
    n = len(pad)
    holder = np.zeros(n, bool)
    measured = np.full_like(pad, np.nan)
    command = measured.copy()
    windows = []
    aperture = np.array(width, copy=True)
    bilateral = observed & (bilateral_steps >= np.ceil(.6 * step_counts))
    detached = bilateral & (support_steps <= 1e-5)
    i = 0
    while i < n:
        if not detached[i]:
            i += 1
            continue
        j = i
        while j < n and detached[j]:
            j += 1
        # 48 ms of consecutive simultaneous contacts excludes one-frame grazes.
        if step_counts[i:j].sum() < 12:
            i = j
            continue
        # Look back through the same closed acquisition, bounded by physical
        # contacts, to identify the station that completed the approach.
        approach = i
        while approach and bilateral[approach-1]:
            approach -= 1
        if not np.any(support_steps[approach:i] > 1e-5) and not np.any(support_steps[:approach] > 1e-5):
            i = j
            continue
        # End on a new source opening, or the first loss of the probed contact
        # after landing. A partial carry can still be planned and scored.
        k = i
        latched_width = float(width[i])
        while k < n and bilateral[k] and width[k] <= latched_width + .002:
            latched_width = min(latched_width, width[k])
            k += 1
        if k <= i:
            i = j
            continue
        # Capture a physically confirmed acquisition. Fit the matching
        # command-space transform to avoid counting actuator lag twice.
        a = i + np.searchsorted(np.cumsum(step_counts[i:min(j, k)]), 12)
        a = min(a, j-1, k-1)
        command_grasp = np.linalg.solve(target_object[a], target_pad[a])
        real_grasp = np.linalg.solve(actual_object[a], actual_pad[a])
        anchor_targets = target_object[i:k] @ command_grasp
        elapsed = np.cumsum(step_counts[i:k])/250
        fraction = np.clip(elapsed / .12, 0., 1.)
        blend = fraction*fraction*(3-2*fraction)
        rows = np.arange(i,k)
        moving = ((np.linalg.norm(anchor_targets[:,:3,3]-pad[rows,:3,3], axis=1) > 1e-7)
                  | (np.linalg.norm(anchor_targets[:,:3,:3]-pad[rows,:3,:3], axis=(1,2)) > 1e-7))
        # Keep already rigid source commands bit-identical. Reprojecting
        # rotations at numerical noise scale can change a redundant IK branch.
        rows = rows[moving]
        if len(rows):
            locked, weight = anchor_targets[moving], blend[moving]
            pad[rows,:3,3] += weight[:,None]*(locked[:,:3,3]-pad[rows,:3,3])
            start, end = Rotation.from_matrix(pad[rows,:3,:3]), Rotation.from_matrix(locked[:,:3,:3])
            pad[rows,:3,:3] = (start * Rotation.from_rotvec(weight[:,None]*(start.inv()*end).as_rotvec())).as_matrix()
        measured[i:k] = real_grasp
        command[i:k] = command_grasp
        holder[i:k] = True
        aperture[i:k] = min(width[i], width[a])
        release_intent = k if k < n and width[k] > latched_width + .002 else None
        windows.append(dict(acquired=int(source_frames[approach]), lifted=int(source_frames[i]),
                            anchor=int(source_frames[a]), last_confirmed=int(source_frames[k-1]),
                            release_intent=None if release_intent is None else int(source_frames[release_intent])))
        i = max(j, k)
    return ContactPlan(pad, holder, measured, command, windows, aperture)


def lead_stations(base_ref, source_frames, plans, fps, source_events=()):
    """Move along the existing station route earlier for verified contact events."""
    t = np.arange(len(source_frames), dtype=float)
    advanced = t.copy()
    events = set(source_events)
    for plan in plans:
        for win in plan.source_windows:
            events.update(f for f in (win["acquired"], win["release_intent"]) if f is not None)
    for frame in sorted(events):
        k = int(np.searchsorted(source_frames, frame))
        lead = min(k//2, max(1, round(.20*fps)))
        if not lead:
            continue
        # Monotone time warp: same route and yaw, earlier arrival.
        mask = (t >= k-2*lead) & (t <= k)
        progress = (t[mask]-(k-2*lead))/(2*lead)
        bump = 4.*lead*progress*(1.-progress)
        advanced[mask] = np.maximum(advanced[mask], np.minimum(k, t[mask]+bump))
    advanced = np.maximum.accumulate(advanced)
    return np.column_stack([np.interp(advanced, t, axis) for axis in base_ref.T]), advanced


def protected_transport(source_frames, plans, fps, baseline, progressive, step_limits):
    """Apply the new solution in carry interiors while retaining contact anchors."""
    mixed = baseline.copy()
    ramp = max(2, round(.5*fps))
    windows = plans[0].source_windows
    for window in windows:
        if window["release_intent"] is None:
            continue
        start = int(np.searchsorted(source_frames, window["lifted"])) + round(.2*fps)
        end = int(np.searchsorted(source_frames, window["release_intent"])) - round(.9*fps)
        if end-start <= 2*ramp:
            continue
        rows = np.arange(start+1, end)
        w = np.clip(np.minimum(rows-start,end-rows)/ramp, 0., 1.)
        w = w*w*(3-2*w)
        targets = baseline[rows]+w[:,None]*(progressive[rows]-baseline[rows])
        for dst, target in zip(rows, targets):
            reach = (end-dst)*step_limits
            low = np.maximum(mixed[dst-1]-step_limits, baseline[end]-reach)
            high = np.minimum(mixed[dst-1]+step_limits, baseline[end]+reach)
            mixed[dst] = np.clip(target, low, high)
    return mixed


if __name__ == "__main__":
    # Sub-threshold steps can add up to a real translation while the station is locked.
    base = np.column_stack(([0., .002, .004, .006, .1, .1], np.zeros(6)))
    locked = np.array([False, True, True, True, False, True])
    np.testing.assert_allclose(locked_xy_drift_mm(base, locked), [np.nan, 2., 4., 6., np.nan, 0.],
                               equal_nan=True)
    # Common rigid motion must not squeeze the object; growing gravity slip may.
    pads = np.tile(np.eye(4), (2, 1, 1))
    pads[1, :3, :3] = Rotation.from_euler("x", .2).as_matrix()
    pads[1, :3, 3] = [.1, -.05, .03]
    objects = pads.copy()
    assert slip_preload_width(.03, .028, .005, np.eye(4), pads, objects) == .03
    objects[1, 2, 3] -= .02
    assert slip_preload_width(.03, .028, .005, np.eye(4), pads, objects) == .028
    objects[1, 2, 3] += .03
    assert slip_preload_width(.03, .028, .005, np.eye(4), pads, objects) == .03

    frames = np.arange(200, 225)
    obj = np.tile(np.eye(4), (len(frames), 1, 1))
    pad = obj.copy()
    pad[:, 2, 3] = .04 + np.arange(len(frames))*.001
    steps = np.full(len(frames), 5)
    bilateral = np.r_[np.zeros(4), np.full(14, 5), np.zeros(7)]
    supported = np.r_[np.ones(6), np.zeros(9), np.ones(10)]
    widths = np.r_[np.full(4,.04), np.full(13,.015), np.full(8,.04)]
    plan = contact_plan(frames, pad, obj, widths, np.ones(len(frames), bool),
                        pad, obj, bilateral, supported, steps)
    assert plan.source_windows[0]["acquired"] == 204 and plan.source_windows[0]["release_intent"] == 217
    assert np.all(plan.holder[6:17]) and not np.any(plan.holder[:6])
    assert np.all(plan.command_anchor[6:17] == plan.command_anchor[6])
    assert np.allclose(plan.pad[11:17], obj[11:17] @ plan.command_anchor[6])
    empty = contact_plan(frames, pad, obj, widths, np.ones(len(frames), bool),
                         pad, obj, bilateral*0, supported, steps)
    assert not empty.source_windows and np.array_equal(empty.pad, pad)
    route = np.c_[frames*.01, frames*0, frames*0]
    led, clock = lead_stations(route, frames, [plan], 30.)
    assert np.all(np.diff(clock) >= 0) and np.all(led[:,0] >= route[:,0]-1e-12)
    assert clock[13] >= 16. and np.array_equal(led[-1], route[-1])

    rigid = obj.copy()
    rigid[:,2,3] = .06
    fixed = contact_plan(frames+731, rigid, obj, widths, np.ones(len(frames), bool),
                         rigid, obj, bilateral, supported, steps)
    assert np.array_equal(fixed.pad, rigid) and np.array_equal(fixed.holder, plan.holder)
    assert fixed.source_windows[0]["release_intent"] == 217+731
    vals = (pad, obj, widths, np.ones(len(frames), bool), pad, obj, bilateral, supported, steps)
    repeated = contact_plan(np.arange(2*len(frames)), *(np.concatenate([v,v]) for v in vals))
    assert len(repeated.source_windows) == 2
    # A blocked open command during the same airborne event is not a new grasp.
    suspended = contact_plan(frames, pad, obj, widths, bilateral > 0, pad, obj, bilateral,
                             np.r_[np.ones(6), np.zeros(19)], steps)
    assert len(suspended.source_windows) == 1
    t = np.arange(60)
    example = ContactPlan(None,None,None,None,[dict(lifted=0,release_intent=59)],None)
    base = np.column_stack([.005*t,0.*t])
    proposal = base.copy()
    proposal[:,1] = .2
    joined = protected_transport(t, [example], 20., base, proposal, np.array([.01,.012]))
    assert np.any(joined[:,1] > .1)
    assert np.array_equal(joined[:5],base[:5]) and np.array_equal(joined[41:],base[41:])
    assert np.all(np.abs(np.diff(joined,axis=0)) <= [.01000000001,.01200000001])
    goal = np.array([.1, .2, np.pi])
    measured = np.tile(goal, (3, 1))
    measured[0, 2] = -np.pi + .002
    assert station_ready(measured, goal, goal, .01, .02)
    measured[1, 0] += .02
    assert not station_ready(measured, goal, goal, .01, .02)  # Returned to goal but moved.
    measured[1] = goal
    measured[-1, 2] -= .1
    assert not station_ready(measured, goal, goal, .01, .02)
    assert not station_ready(measured[:1], goal, goal, .01, .02)
    assert not station_ready(np.tile(goal, (3,1)), goal + [.001,0,0], goal, .01, .02)

    from cycle_gate import PairReleaseAdapter
    pair = dict(grip_states=np.array([0, 1, 2, 2, 2, 2]),
                grip=np.array([[.04]*2, [.02]*2] + [[.04]*2]*4),
                object_ids=np.array(["bottle"]*6),
                support_ids=np.array(["table", "table"] + ["chair"]*4))
    assert right_aperture(.02, .04, False, False, False) == .04
    assert right_aperture(.02, .04, True, False, False) == .02
    assert right_aperture(.031, .032, False, True, False, secured_preload=True) == .031
    assert right_aperture(.031, .032, False, False, False, secured_preload=True) == .032
    assert right_aperture(.033, .032, False, True, False, secured_preload=True) == .032
    for supported in (False, True):
        release = PairReleaseAdapter(pair)
        width = .02
        authorized = False
        for row in range(2, 6):
            width = right_aperture(.04, width, True, True, authorized)
            if row < 5 or not supported:
                assert width == .02
            key = ("bottle", "chair")
            authorized = release.update(row, {key: float(supported)}, {key: .5}, {key: True}, False)
        assert width == (.04 if supported else .02)
    box = np.array([[x,y,z] for x in (-.03,.03) for y in (-.02,.02) for z in (-.01,.01)])
    start_obj, end_obj, anchor = np.eye(4), np.eye(4), np.eye(4)
    start_obj[2, 3] = .86
    end_obj[:3, 3] = [.9, .4, .59]
    end_obj[:3, :3] = Rotation.from_euler("xyz", [.6,.4,1.2]).as_matrix()
    anchor[1, 3] = .03
    obj, pad, body = anchored_carry_reference(start_obj, end_obj, anchor,
        np.array([0.,0.,3.1]), np.array([.9,.4,-3.1]), box, .78, 40., 120, 30)
    assert np.allclose(np.linalg.solve(obj, pad), anchor)
    assert np.all(np.min(box @ obj[:120, 2, :3].T, axis=0) + obj[:120, 2, 3] >= .82)
    assert np.allclose(obj[-1], end_obj) and np.all(body[120:] == body[119])
    assert np.max(np.linalg.norm(np.diff(body[:, :2], axis=0), axis=1)) < .025
    assert abs(body[-1,2] - 3.1) < .1
    path = np.stack([start_obj, start_obj.copy(), end_obj])
    path[1, :3, 3] = [.35, .6, .75]
    source_obj, source_pad, source_base = anchored_carry_reference(
        start_obj, end_obj, anchor, np.array([0., 0., 3.1]),
        np.array([.9, .4, -3.1]), box, .78, 40., 120, 30, source_objects=path)
    assert source_obj[:120, 1, 3].max() > .55
    assert np.allclose(np.linalg.solve(source_obj, source_pad), anchor)
    assert np.allclose(source_obj[-1], end_obj) and np.all(source_base[120:] == source_base[119])
    assert np.all(np.min(box @ source_obj[:120, 2, :3].T, axis=0) + source_obj[:120, 2, 3] >= .82)
    # Identical source progress for the hand, object and authored half-turn.
    route = np.array([[0., 0., np.pi/2], [0., 0., np.pi], [.9, .4, -np.pi/2]])
    _, _, followed = anchored_carry_reference(
        start_obj, end_obj, anchor, route[0], route[-1], box, .78, 40., 120, 30,
        source_objects=path, source_base=route)
    np.testing.assert_allclose(followed[-1], [.9, .4, 3*np.pi/2])
    assert np.all(np.diff(followed[:, 2]) >= 0.)
    assert followed[50, 1] < .05  # Rotate before translating, independently of cup XY.
    print("Contact planning, station dwell, authorized aperture and anchored carry reference checks passed.")
