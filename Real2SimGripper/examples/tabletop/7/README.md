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

After completing the [single-GPU environment setup](../../../docs/agent3/SINGLE_GPU.md), run from the project root in the same Bash session. The launcher reads PYTHON; use the explicitly configured R1 interpreter.

~~~bash
PYTHON="${R1_PY:?complete the R1 environment setup first}" bash examples/tabletop/7/run_frozen_replay.sh
~~~

The output is written to examples/tabletop/7/portable-rerun/. It contains a fresh exec_trace.npz, per-frame CSV, and verdict.json.

## Frozen input provenance

The local frozen bundle was restored from the earlier replay package under examples/pickplace7-mobile-grasp/regression-7.O6rrIV. Its scene manifest records source 7.mp4 with SHA-256 87cc82580b40ebaec42f60c9a873edae8fe956011c1c8939a6f6585b23d80270 and reconstructed scene SHA-256 884abc31ff150c22be4c916148d2c11fbb552fddb454445f138ec177f509de59. FROZEN_INPUTS.sha256 lists the complete local bundle.

The minimal derived replay package and plan are included in this release under inputs/tabletop/7/frozen. Run FROZEN_INPUTS.sha256 against the packaged files. The historical camera video is optional for physics.

The historical visual files retained beside this README are keyframes.png, source_and_sim.mp4, and robot_fpv.mp4. The composite video includes frames from 7.mp4; its source lineage is the same as above.

## 鸭子碰撞材质的单因素增强

从仓库根目录运行下面的测试。它验证冻结输入的 9 个 SHA，沿用同一条 IK 和物体轨迹，先跑默认物理，再仅修改鸭子碰撞形状的静/动摩擦系数。默认种子 7 在探索区间 [0.75, 0.95] 内抽取一个倍率；该区间用于测试物理敏感性，尚缺实物标定。支撑、夹爪、重力、控制与判定设置相同。

~~~bash
"${R1_PY:?set the R1 interpreter from docs/INSTALL.md}" test/tabletop/tabletop7_friction_ab.py --seed 7
~~~

每次在 `outputs/experiments/tabletop7-friction.*/` 生成新批次，`manifest.json` 保存种子、实际倍率、版本及 plan 哈希，`comparison.json` 并列物理事件与放稳数据。`tabletop-7/7/{baseline,perturbed}/` 各自保存完整 trace、逐帧表、日志及判定。测试从 PhysX 碰撞形状读回两项摩擦并检查 113 帧、941 个子步；任务表现看各自的 `training_data_pass` 和指标。如果参数改变后结果变差，仍保留为有效的扰动实验。[仿真增强计划](../../../docs/plan/deepplan/agent4_sim_augmentation.md)

[Seed 7 paired physics results](../../../outputs/experiments/tabletop7-friction.nnzytu46/REPORT.md)

用[可调评测口径](../../../docs/plan/deepplan/evaluation.md)在 CPU 上直接复核三组摩擦对照。仓内附两版传感回读与逐帧表。
