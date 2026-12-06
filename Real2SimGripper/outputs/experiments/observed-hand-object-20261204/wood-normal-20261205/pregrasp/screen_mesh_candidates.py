import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from pipeline.agent3.test.checks.screen_supported_station import screen

BASE = ROOT / 'outputs/experiments/observed-hand-object-20261204'
PACKAGE = BASE / 'wood-station-20261205/continuous/episode/frozen/package'
PHYSICS = BASE / 'wood-station-20261205/continuous/physics'
CONFIG = ROOT / 'configs/mobile/mobile_physics_gates.json'
INPUT = Path(__file__).resolve().parent / 'mesh-contact-screen.json'
OUT = Path(__file__).resolve().parent
RECEIPT = OUT / 'mesh-grasp-with-headroom.json'


def main():
    mesh_screen = json.loads(INPUT.read_text())
    source_frame = int(mesh_screen['source_frame'])
    summaries, choices = [], []
    for candidate in mesh_screen['candidates']:
        angle = candidate['roll_about_down_deg']
        receipt = screen(PACKAGE, PHYSICS, CONFIG, 'wooden_chair',
                         mesh_grasp=(source_frame, np.asarray(candidate['object_to_pad'], float)))
        selected = receipt.get('selected')
        min_margin = (min(w['joint_margin_deg'] for w in selected['waypoints'])
                      if selected else None)
        eligible = bool(selected and selected['ik_eligible'])
        summaries.append(dict(roll_about_down_deg=angle, mesh_contact=candidate['mesh_contact'],
            source_approach_ik=candidate['source_approach_ik'], frozen_lower_ik_eligible=eligible,
            torso_headroom_deg=(selected['torso_headroom_deg'] if selected else None),
            min_joint_margin_deg=min_margin, max_step_deg=(selected['max_step_deg'] if selected else None),
            selected_station=(selected['station'] if selected else None)))
        if eligible:
            receipt['mesh_contact_selection'] = dict(source_frame=source_frame,
                anchor_capture_row=mesh_screen['anchor_capture_row'],
                roll_about_down_deg=angle, object_to_pad=candidate['object_to_pad'],
                contact=candidate['mesh_contact'], source_approach_ik=candidate['source_approach_ik'])
            score = (min(selected['torso_headroom_deg'], min_margin),
                     selected['torso_headroom_deg'], min_margin)
            choices.append((score, angle, receipt))
    result = dict(mesh=mesh_screen['mesh'], mesh_sha256=mesh_screen['mesh_sha256'],
        source_frame=source_frame, anchor_capture_row=mesh_screen['anchor_capture_row'],
        first_lift_capture_row=mesh_screen['first_lift_capture_row'],
        pad_center_object_mm=mesh_screen['pad_center_object_mm'],
        approach_object_local=mesh_screen['approach_object_local'],
        closing_object_local=mesh_screen['closing_object_local'], candidates=summaries)
    if not choices:
        (OUT / 'mesh-grasp-screen.json').write_text(json.dumps(result, indent=2) + '\n')
        raise RuntimeError('No mesh candidate passed the common constrained frozen-station screen')
    _, angle, chosen = max(choices, key=lambda x: x[0])
    result['selected_roll_about_down_deg'] = angle
    result['selected_receipt'] = RECEIPT.name
    (OUT / 'mesh-grasp-screen.json').write_text(json.dumps(result, indent=2) + '\n')
    if RECEIPT.exists():
        current = json.loads(RECEIPT.read_text())
        if (current.get('grasp_source') != chosen.get('grasp_source')
                or not np.allclose(current['object_to_pad'], chosen['object_to_pad'])
                or current['selected']['world_se2'] != chosen['selected']['world_se2']):
            raise RuntimeError('Refusing to replace the already-used B receipt')
        preserved = True
    else:
        RECEIPT.write_text(json.dumps(chosen, indent=2) + '\n')
        preserved = False
    print(json.dumps(dict(receipt=str(RECEIPT), preserved_existing_receipt=preserved,
        source_frame=source_frame, anchor_capture_row=mesh_screen['anchor_capture_row'],
        selected_roll_about_down_deg=angle, station=chosen['selected']['station'],
        torso_headroom_deg=chosen['selected']['torso_headroom_deg'],
        min_joint_margin_deg=min(w['joint_margin_deg'] for w in chosen['selected']['waypoints']),
        max_step_deg=chosen['selected']['max_step_deg']), indent=2))


if __name__ == '__main__':
    main()
