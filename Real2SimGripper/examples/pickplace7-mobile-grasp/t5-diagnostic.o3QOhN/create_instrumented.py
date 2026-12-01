from pathlib import Path
import sys

diag = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/pickplace7-mobile-grasp/t5-diagnostic.o3QOhN")
source = Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/replay_paired_scene.py")
text = source.read_text()
text = text.replace(
    "ROOT = Path(__file__).resolve().parents[3]\nsys.path.insert(0, str(ROOT / 'scripts/compat'))",
    "ROOT = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')\nsys.path.insert(0, str(ROOT / 'scripts/compat'))\nsys.path.insert(0, str(ROOT / 'examples' / '456483158-mobile-grasp' / 'scene_agile'))",
    1)
text = text.replace(
    "    joint_state = np.empty((n, len(joints)))\n",
    "    joint_state = np.empty((n, len(joints)))\n    object_linear_velocity = np.empty((n, 3))\n    object_angular_velocity = np.empty((n, 3))\n    release_capture = None\n",
    1)
anchor = "            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))\n        actual_object[i] = case.get_pose().to_transformation_matrix()\n"
replacement = """            chair_only[i] += int(measured[3] > 1e-6 and not np.any(measured[[0, 1, 2, 4, 5]] > 1e-6))
        if (release_capture is None and chair_only[i] == nsteps and bilateral[i] == 0
                and furniture[i] == 0):
            pose = case.get_pose().to_transformation_matrix()
            velocity = np.asarray(case.get_velocity(), dtype=float)
            angular_velocity = np.asarray(case.get_angular_velocity(), dtype=float)
            pairs = []
            for contact in scene.get_contacts():
                names = [body.get_entity().get_name() for body in contact.bodies]
                if 'case' in names:
                    pairs.append({'bodies': names, 'points': [
                        {'impulse_ns': np.asarray(point.impulse, dtype=float).tolist(),
                         'normal': np.asarray(point.normal, dtype=float).tolist()}
                        for point in contact.points]})
            release_capture = {
                'frame_index': int(i), 'source_frame': int(frames[i]),
                'cumulative_substeps': int(steps[:i+1].sum()),
                'simulation_time_s': float(steps[:i+1].sum()/250),
                'object_pose_world': pose.tolist(),
                'linear_velocity_world_mps': velocity.tolist(),
                'angular_velocity_world_radps': angular_velocity.tolist(),
                'fully_independent': True,
                'contact_pairs': pairs,
                'zero_velocity_intervention': bool(args.zero_release_velocity),
            }
            if args.zero_release_velocity:
                case.set_velocity(np.zeros(3))
                case.set_angular_velocity(np.zeros(3))
                release_capture['applied_linear_velocity_world_mps'] = [0., 0., 0.]
                release_capture['applied_angular_velocity_world_radps'] = [0., 0., 0.]
            else:
                release_capture['applied_linear_velocity_world_mps'] = velocity.tolist()
                release_capture['applied_angular_velocity_world_radps'] = angular_velocity.tolist()
        actual_object[i] = case.get_pose().to_transformation_matrix()
"""
if anchor not in text:
    raise RuntimeError("capture insertion anchor not found")
text = text.replace(anchor, replacement, 1)
text = text.replace(
    "        joint_state[i] = robot.get_qpos()\n",
    "        joint_state[i] = robot.get_qpos()\n        object_linear_velocity[i] = np.asarray(case.get_velocity(), dtype=float)\n        object_angular_velocity[i] = np.asarray(case.get_angular_velocity(), dtype=float)\n",
    1)
save_anchor = "    trace_path = out/'exec_trace.npz'\n"
save_text = """    if release_capture is None:
        raise RuntimeError('No fully independent plate-only release state was observed')
    (out/'release_state.json').write_text(json.dumps(release_capture, indent=2)+'\\n')
    capture_i = int(release_capture['frame_index'])
    cumulative = np.cumsum(steps)
    relative_time = (cumulative[capture_i:] - cumulative[capture_i]) / 250.
    columns_out = ['source_frame', 'relative_time_s', 'x_m', 'y_m', 'z_m']
    columns_out += [f'r{r}{c}' for r in range(3) for c in range(3)]
    columns_out += ['vx_mps', 'vy_mps', 'vz_mps', 'wx_radps', 'wy_radps', 'wz_radps']
    columns_out += ['bilateral_substeps', 'chair_only_substeps', 'robot_furniture_substeps']
    columns_out += [f'impulse_{name}_ns' for name in (*columns, 'other')]
    rows = np.c_[frames[capture_i:], relative_time, actual_object[capture_i:, :3, 3],
                 actual_object[capture_i:, :3, :3].reshape(-1, 9),
                 object_linear_velocity[capture_i:], object_angular_velocity[capture_i:],
                 bilateral[capture_i:], chair_only[capture_i:], furniture[capture_i:],
                 impulses[capture_i:]]
    np.savetxt(out/'release_dynamics.csv', rows, delimiter=',', fmt=['%.9g']*rows.shape[1],
               header=','.join(columns_out), comments='')
"""
if save_anchor not in text:
    raise RuntimeError("trace save anchor not found")
text = text.replace(save_anchor, save_text+save_anchor, 1)
text = text.replace(
    "                        physics_substeps=steps, target_pad=target_T, actual_pad=actual_pad,",
    "                        physics_substeps=steps, object_linear_velocity=object_linear_velocity,\n                        object_angular_velocity=object_angular_velocity, target_pad=target_T, actual_pad=actual_pad,",
    1)
text = text.replace(
    "    parser.add_argument('--plan', type=Path)\n",
    "    parser.add_argument('--plan', type=Path)\n    parser.add_argument('--zero-release-velocity', action='store_true')\n",
    1)
diag.joinpath("replay_t5_diagnostic.py").write_text(text)
print(diag / "replay_t5_diagnostic.py")
