"""Contact-station candidates evaluated on the actual R1 articulation (kinematic preflight)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def station_groups(frames, support_ids, windows):
    groups = []
    for begin, end in sorted(v["source_window_inclusive"] for v in windows.values()
                             if "source_window_inclusive" in v):
        rows = np.flatnonzero((frames >= begin) & (frames <= end))
        if not len(rows):
            continue
        ids = np.unique(support_ids[rows])
        if len(ids) != 1 or not str(ids[0]).strip():
            raise ValueError(f"Ambiguous support in contact window {begin}..{end}")
        if groups and groups[-1][1][-1][-1] >= rows[0]:
            raise ValueError("Overlapping reviewed contact windows")
        if groups and groups[-1][0] == str(ids[0]):
            groups[-1][1].append(rows)
        else:
            groups.append((str(ids[0]), [rows]))
    if not groups:
        raise ValueError("Station preview requires reviewed source windows and aligned support IDs")
    return groups


def clearance_route(start, end, margin, step=.08, min_step=.04):
    """Find a short SE(2) transfer around supports; validate edges on the articulated body proxy."""
    import heapq

    delta = end[:2]-start[:2]
    length2 = float(delta@delta)
    dyaw = np.arctan2(np.sin(end[2]-start[2]), np.cos(end[2]-start[2]))
    def se2(xy):
        u = float(np.clip((xy-start[:2])@delta/max(length2, 1e-12), 0, 1))
        return np.r_[xy, start[2]+u*dyaw]
    def clear_edge(a, b):
        n = max(1, int(np.ceil(np.linalg.norm(b[:2]-a[:2])/.02)),
                int(np.ceil(abs(b[2]-a[2])/np.deg2rad(3))))
        return all(margin(a+(b-a)*t) >= .04 for t in np.linspace(0., 1., n+1))
    goal = end.copy()
    goal[2] = start[2]+dyaw
    if clear_edge(start, goal):
        return np.array([start, goal])
    if length2 < 1e-12:
        raise ValueError("In-place turn fails the transfer clearance check")
    # Grid coordinates are offsets from the first station. Use actual collision geometry
    # for each edge, including diagonal edges and the final connection to the goal.
    frontier = [(np.sqrt(length2), 0., (0, 0))]
    parent, costs = {(0, 0): None}, {(0, 0): 0.}
    edges = {}
    def point(node):
        return se2(start[:2]+step*np.asarray(node))
    def heuristic(p):
        return np.linalg.norm(goal[:2]-p[:2])
    while frontier:
        _, g, node = heapq.heappop(frontier)
        if g > costs[node]:
            continue
        here = point(node)
        if heuristic(here) <= step*1.5 and clear_edge(here, goal):
            path = [goal]
            while node is not None:
                path.append(point(node))
                node = parent[node]
            path.reverse()
            smooth = [path[0]]
            i = 0
            while i < len(path)-1:
                j = len(path)-1
                while j > i+1 and not clear_edge(path[i], path[j]):
                    j -= 1
                smooth.append(path[j])
                i = j
            return np.array(smooth)
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt = (node[0]+dx, node[1]+dy)
            there = point(nxt)
            # Bound this local station transfer search to one station separation on
            # either side; inability to find a corridor is reported explicitly.
            if np.any(there[:2] < np.minimum(start[:2],goal[:2])-np.sqrt(length2)) or np.any(
                    there[:2] > np.maximum(start[:2],goal[:2])+np.sqrt(length2)):
                continue
            ng = g+np.hypot(dx,dy)*step
            if ng >= costs.get(nxt, np.inf):
                continue
            key = tuple(sorted((node,nxt)))
            if key not in edges:
                edges[key] = clear_edge(here, there)
            if edges[key]:
                parent[nxt], costs[nxt] = node, ng
                heapq.heappush(frontier, (ng+heuristic(there),ng,nxt))
    if step > min_step:
        return clearance_route(start, end, margin, max(min_step, step/2), min_step)
    raise ValueError("No transfer path inside the local search region satisfies the clearance margin")

def solve_contact_stations(robot, base_pose, pad_fk, clearance, torso_pitch, selected, limits,
                           seed, neutral, route, pads, objects, frames, groups, head_ref,
                           poses, observed, left_targets=None, left_indices=None):
    """Search stations in SE(2), hold through interaction, replay every frame at its planned base."""
    head = robot.find_link_by_name("zed_link")
    robot.set_root_pose(base_pose(0., 0., 0.))
    q = robot.get_qpos()
    q[selected] = neutral
    robot.set_qpos(q)
    f = head.get_pose().to_transformation_matrix()[:3, 2]
    mount_yaw = np.arctan2(f[1], f[0])
    camera_xy = np.column_stack([np.interp(frames, frames[observed], poses[observed, i, 3])
                                 for i in (0, 1)])
    if not np.isfinite(head_ref[:, :2]).all():
        raise ValueError("Registered camera heading must cover the candidate route")
    src_dir = np.column_stack([np.cos(head_ref[:, 1])*np.cos(head_ref[:, 0]),
                               np.cos(head_ref[:, 1])*np.sin(head_ref[:, 0]), np.sin(head_ref[:, 1])])
    lo, hi = limits.T
    def fit(base, k, initial, bounded=False):
        robot.set_root_pose(base_pose(*base))
        lower, upper = lo, hi
        if bounded:
            step = np.deg2rad(10.)
            lower, upper = np.maximum(lo, initial-step), np.minimum(hi, initial+step)
        def residual(joints, metrics=False):
            pos, rot = pad_fk(robot, "right", selected, joints)
            head_T = head.get_pose().to_transformation_matrix().astype(float)
            direction = objects[k, :3, 3] - head_T[:3, 3]
            local = head_T[:3, :3].T @ direction
            ray = direction / max(np.linalg.norm(direction), 1e-8)
            gap = float(clearance().min())
            dp = pos - pads[k, :3, 3]
            dr = Rotation.from_matrix(pads[k, :3, :3].T @ rot).as_rotvec()
            if metrics:
                in_view = bool(local[2] > 0 and abs(local[0]) < local[2]*np.tan(np.deg2rad(100.837/2))
                               and abs(local[1]) < local[2]*np.tan(np.deg2rad(68.998/2)))
                return dict(pad_mm=float(1000*np.linalg.norm(dp)), pad_deg=float(np.rad2deg(np.linalg.norm(dr))),
                            gap_mm=1000*gap, in_frustum=in_view)
            terms = [45*dp, 3*dr, 3*(head_T[:3, 2]-ray), .6*(head_T[:3, 2]-src_dir[k]),
                     [80*min(0., gap-.04)], .25*(joints-initial), .15*(joints-neutral),
                     2*np.maximum(0., np.abs(torso_pitch(joints[6:9]))-np.deg2rad([12,16,18]))]
            if left_targets is not None and left_targets[k] is not None:
                lp, lr = pad_fk(robot, "left", left_indices, joints[10:])
                goal, orientation = left_targets[k]
                terms.extend([45*(lp-goal), 3*Rotation.from_matrix(orientation.T@lr).as_rotvec()])
            return np.concatenate(terms)
        # SAPIEN's FK is float32. Use an absolute increment, including at zero-valued joints.
        def jac(x):
            y = residual(x)
            columns = []
            for j in range(len(x)):
                h = 2e-4 if x[j]+2e-4 <= upper[j] else -2e-4
                v = x.copy()
                v[j] += h
                columns.append((residual(v)-y)/h)
            return np.column_stack(columns)
        sol = least_squares(residual, np.clip(initial, lower, upper), jac=jac,
                            bounds=(lower, upper), max_nfev=22 if bounded else 50)
        return sol.x, residual(sol.x, True), float(sol.cost)

    station_data, knots = [], []
    for support, windows in groups:
        keys = [int(w[len(w)//2]) for w in windows]
        k = keys[0]
        focus = objects[k, :2, 3]
        delta = camera_xy[k]-focus
        az = np.arctan2(delta[1], delta[0])
        radius = np.linalg.norm(route[k, :2]-pads[k, :2, 3])
        if radius < 1e-4:
            raise ValueError("Frozen station has no horizontal reach")
        candidates = [route[k].copy()]
        for offset in np.arange(8)*np.pi/4:
            direction = np.array([np.cos(az+offset), np.sin(az+offset)])
            for r in (radius, .8*radius):
                xy = focus+r*direction
                candidates.append(np.r_[xy, az+offset+np.pi-mount_yaw])
        ranked = []
        for base in candidates:
            joint = seed
            evidence, costs, solutions = [], [], []
            for key in keys:
                joint, status, cost = fit(base, key, joint)
                solutions.append(joint)
                evidence.append(dict(source_frame=int(frames[key]), **status))
                costs.append(cost)
            rank = (sum(not m["in_frustum"] or m["gap_mm"] < 0 for m in evidence),
                    max(costs), sum(costs))
            ranked.append((rank, base, solutions, evidence))
        best = min(ranked, key=lambda v:v[0])
        station_data.append(dict(support=support, ranges=[[int(frames[w[0]]), int(frames[w[-1]])] for w in windows],
                                 base=best[1].tolist(), candidates=len(ranked), evidence=best[3]))
        knots.append((int(windows[0][0]), int(windows[-1][-1]), best[1], best[2][0]))
    base_track = np.tile(knots[0][2], (len(frames), 1))
    def travel_margin(base):
        robot.set_root_pose(base_pose(*base))
        return float(clearance().min())
    for leg, ((_, previous_end, before, _), (begin, _, after, _)) in enumerate(zip(knots, knots[1:])):
        q = robot.get_qpos()
        q[selected] = neutral
        robot.set_qpos(q)
        path = clearance_route(before, after, travel_margin)
        station_data[leg+1]["incoming_path_se2"] = path.tolist()
        idx = np.arange(previous_end, begin+1)
        u = (frames[idx]-frames[previous_end])/(frames[begin]-frames[previous_end])
        u = u*u*(3.-2.*u)
        steps = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        lengths = np.r_[0., np.cumsum(steps)]
        if lengths[-1] > 0.:
            base_track[idx] = np.column_stack([np.interp(u*lengths[-1], lengths, path[:,i])
                                               for i in range(3)])
        else:
            base_track[idx] = path[0] + u[:,None]*(path[-1]-path[0])
        base_track[begin:] = after
    base_track[:, 2] = np.unwrap(base_track[:, 2])
    # Start from the first station's contact IK branch and return to the source start.
    previous = knots[0][3]
    for k in range(groups[0][1][0][len(groups[0][1][0])//2]-1, -1, -1):
        previous, _, _ = fit(base_track[k], k, previous, True)
    arm = []
    for k, base in enumerate(base_track):
        previous, _, _ = fit(base, k, previous, True)
        arm.append(previous)
    return base_track, np.asarray(arm), station_data
