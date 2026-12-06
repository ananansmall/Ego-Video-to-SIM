#!/usr/bin/env python3
"""Run the existing Stage0 renderer with a fixed base-local station offset.

The heading reference remains computed from the unshifted route. The candidate
offset is constant in the base-local frame for every source row.
"""
import argparse
import importlib.util
import inspect
from pathlib import Path
import sys

ap=argparse.ArgumentParser()
ap.add_argument("--repo",type=Path,required=True)
ap.add_argument("--station-forward-m",type=float,required=True)
ap.add_argument("--station-left-m",type=float,required=True)
args,passthrough=ap.parse_known_args()
repo=args.repo.resolve()
source_path=repo/"pipeline/agent3/stage0/stage0_render.py"
sys.path[:0]=[str(repo/"pipeline/shared"),str(repo/"pipeline/agent3/stage0"),str(repo/"pipeline/agent3/stage2")]
spec=importlib.util.spec_from_file_location("stage0_render_local_station",source_path)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
source=inspect.getsource(mod.solve_facing_preflight)
old_station="    robot.set_root_pose(base_pose(*route[0]))"
new_station=f"""    yaw_route = np.asarray(route, float).copy()
    forward, lateral = ({args.station_forward_m:.9f}, {args.station_left_m:.9f})
    yaw = yaw_route[:, 2]
    route = yaw_route.copy()
    route[:, 0] += np.cos(yaw)*forward - np.sin(yaw)*lateral
    route[:, 1] += np.sin(yaw)*forward + np.cos(yaw)*lateral
    robot.set_root_pose(base_pose(*route[0]))"""
old_dir="    direction = pads[:, :2, 3] - route[:, :2]"
new_dir="    direction = pads[:, :2, 3] - yaw_route[:, :2]"
if source.count(old_station)!=1 or source.count(old_dir)!=1:
    raise RuntimeError("stage0 solver source changed; refusing to patch")
exec(compile(source.replace(old_station,new_station).replace(old_dir,new_dir),str(source_path),"exec"),mod.__dict__)
sys.argv=[str(source_path),*passthrough]
mod.main()
