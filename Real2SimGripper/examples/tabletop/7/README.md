# Desktop 7 portable physics replay

This case keeps the historical result and provides a repository-relative SAPIEN replay from a frozen target package and frozen IK plan.

## Source actors and names

The source manifest identifies the manipulated actor as pink rubber duck_0 and the plate support as blue plate_0. The old replay schema keeps compatibility names: the SAPIEN dynamic duck actor is named case, and the plate collider occupies the chair support slot. There is no chair in this source task. The red table is the table support. This matches the package metadata: mobile_release.support_name is blue plate.

## What the replay runs

run_frozen_replay.sh advances a free duck body and the R1 robot through 113 source frames at a 250 Hz SAPIEN physics step. It checks the supplied IK plan against the frozen package hash, source-frame IDs, and candidate robot joint indexing. It uses the saved IK joint targets; it does not regenerate the scene or solve IK, and it does not render an old trace.

The fresh replay completed on candidate main 6e3ff59d8266f57828d1c86520778267537c33a4 in 13.5 seconds. The package hash was 7747360cebc5cb46836ec4ef5ff4d444cb9c8b59c041352ce652831c074e1782. It executed 113 frames and 941 substeps (3.764 s). The grasp, lift, plate contact, and release events were observed at F38, F42, F93, and F96; ground and robot-furniture contact counts were both zero. The independent-support duration was 0.532 s. The final-15-frame drift was 3.801 mm, above the 3 mm limit, so this fresh rerun is FAIL. It is not presented as a reproduced pass. Trace SHA-256: 2bbe1a198b0eae1df29637dc10400c8a5c60ea01eec2a522b4ffcc868e951d4c.

The preserved prior result at verdict.json reports a short-window PASS with 2.631 mm drift. A separate one-second continuation failed at 11.275 mm drift. See docs/success/pickplace7/README.md for the historical limits and context. A new local run writes to portable-rerun/; those generated files are not part of the release evidence set.

## Run

The local frozen inputs must be mounted at inputs/tabletop/7/frozen/:

~~~text
inputs/tabletop/7/frozen/
  ik_plan.npz
  package/
    paired_targets.npz
    geometry.json
    case_metric.obj
    material.mtl
    material_0.png
    scene_assets/
      chair.obj
      table.obj
      final_scene_world.glb
~~~

Verify them from the repository root with:

~~~bash
sha256sum -c examples/tabletop/7/FROZEN_INPUTS.sha256
~~~

Then run:

~~~bash
PYTHON=/path/to/python3.10 bash examples/tabletop/7/run_frozen_replay.sh
~~~

Use Python 3.10 with numpy, scipy, imageio, and SAPIEN, plus the repository R1 URDF and meshes under third_party/GalaxeaManipSim. For the local dgx59 run:

~~~bash
PYTHON=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python bash examples/tabletop/7/run_frozen_replay.sh
~~~

The output is written to examples/tabletop/7/portable-rerun/. It contains a fresh exec_trace.npz, per-frame CSV, and verdict.json.

## Frozen input provenance

The local frozen bundle was restored from the earlier replay package under examples/pickplace7-mobile-grasp/regression-7.O6rrIV. Its scene manifest records source 7.mp4 with SHA-256 87cc82580b40ebaec42f60c9a873edae8fe956011c1c8939a6f6585b23d80270 and reconstructed scene SHA-256 884abc31ff150c22be4c916148d2c11fbb552fddb454445f138ec177f509de59. FROZEN_INPUTS.sha256 lists the complete local bundle.

The minimal derived replay package and plan are included in this release under inputs/tabletop/7/frozen. Run FROZEN_INPUTS.sha256 against the packaged files. The historical camera video is optional for physics.

The historical visual files retained beside this README are keyframes.png, source_and_sim.mp4, and robot_fpv.mp4. The composite video includes frames from 7.mp4; its source lineage is the same as above.
