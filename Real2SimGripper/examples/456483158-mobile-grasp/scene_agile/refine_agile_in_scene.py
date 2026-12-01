"""Run native AGILE contact refinement with RGB-D from the generated RAS map.

Sample wrapper only: the implementation moved to the shared entry module
`examples/egoexplore/video_to_r1/agile_scene_refine.py` after the round2
divergence forensics (divergence-456).  The shared module keeps object depth
supervision on through the grasp phase and gates hand depth supervision to the
PICK contact phase - the previous sample-local config disabled object depth
during grasp and ran with hand depth off entirely, which let the hand+object
slide along the viewing ray (first unsupervised anchor F75 measured -358 mm
against the RAS scene).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'egoexplore' / 'video_to_r1'))
from agile_scene_refine import main

if __name__ == '__main__':
    main()
