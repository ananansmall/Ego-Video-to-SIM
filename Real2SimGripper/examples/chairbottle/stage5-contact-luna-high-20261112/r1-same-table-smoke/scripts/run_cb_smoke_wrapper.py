import argparse
import sys
from pathlib import Path

import numpy as np
import sapien.core as sapien

repo = Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
attempt = repo / 'examples/chairbottle/stage5-contact-luna-high-20261112/r1-same-table-smoke'
sys.path.insert(0, str(repo / 'examples/456483158-mobile-grasp/scene_agile'))
import replay_paired_scene as rp

def one_table_scene(supports, planar_base=False, scene_meshes=None):
    """One exact tabletop collider, named chair only for the legacy release metric."""
    scene, robot = rp._build_scene(planar_base=planar_base)
    material = scene.create_physical_material(1., .9, 0.)
    builder = scene.create_actor_builder()
    builder.add_nonconvex_collision_from_file(str(attempt/'pkg/scene_assets/table.obj'), material=material)
    builder.build_static(name='chair')
    return scene, robot, material

rp.build_scene = one_table_scene
solve = rp.lrt.solve_wbc_track
def cartesian_solve(*a, **kw):
    kw.update(w_pos=42., w_ori=4., w_posture=.15, w_limit=.5)
    return solve(*a, **kw)
rp.lrt.solve_wbc_track = cartesian_solve
parser = argparse.ArgumentParser()
parser.add_argument('--plan-only', action='store_true')
args = parser.parse_args()
rp.replay(argparse.Namespace(
    package=attempt/'pkg', output=attempt/('plan-north-gated' if args.plan_only else 'physics-north-gated'), base_lead=.35,
    source_window=None, base_station=(1.50, .55, 270.),
    plan_only=args.plan_only, plan=None if args.plan_only else attempt/'plan-north-gated/ik_plan.npz',
    render_trace=None, render=False,
))
