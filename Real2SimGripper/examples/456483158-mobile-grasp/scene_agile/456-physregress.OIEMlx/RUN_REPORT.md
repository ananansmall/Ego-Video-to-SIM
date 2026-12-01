# 456 F0–299 SAPIEN physical regression

## Result

The frozen package/IK replay completed 300 source frames, 2,500 physics steps at 4 ms each (10.000 s). `audit_pickplace_trace.py --require-pass` returned **pass**. New trace SHA-256 exactly matches the existing `template-456.f9JUrt/refined_replay` trace: `4ccec9a5b2f7a1161e6e41ae14fe3932607bd09f25d3aca6914853ade55ead4b`. The new run is bit-identical at the saved execution trace level.

## Grasp, movement and set-down

- First bilateral contact: F69 (partial source-frame contact); first actual lift: **F80 / 2.664 s**.
- Carry: F80–241, **162/162 frames** and **1,350/1,350 physics substeps** with both finger contacts; audit found no contact-loss frame. Maximum relative carry slip: **4.902 mm**.
- Bottle center moves **960.9 mm net horizontally** (XY `[19.503, 960.687]` mm), with 1,487.4 mm horizontal path and 1,837.9 mm 3D path. It rises 89.3 mm from F80 to its center-height peak at F110.
- The actual base travels **1,053.1 mm** along the carry segment (1,041.4 mm net); its saved target route is 1,049.2 mm, and actual XY tracking error is 4.96 mm P95 / 5.90 mm max. The base follows precomputed planar-drive targets. Bottle pose is from a dynamic 0.08 kg PhysX rigid body with no attachment or pose write after spawn.
- First support contact is F242 while both fingers still hold. Vertical support impulses at F242–244 are `[0.0661, 0.2334, 0.1622] N·s`, all above threshold. The requested release is F230; the support gate authorizes and measures opening at **F245 / 8.164 s**.
- From the measured opening, independent support lasts **1.836 s** to the end. There is no recontact, post-open peak displacement is 0.0059 mm, final 15-frame drift is 0, and final XY error is 0.908 mm.

## Collision and coverage

Recorded channels show 0 robot/furniture contact frames, 0 bottle-ground contact frames, and 0 `other` bottle impulse. The trace audit's `no_ground_or_furniture_contact` check passes; no unexpected collision frame is reported. This run did not write a pair-level `robot_contact_audit.json` because its package did not supply an explicit `base_reference_se2` route, so robot self-collision classification is not exhaustive.

The existing media was not regenerated; it corresponds to the identical old trace: `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_replay/source_and_sim.mp4`, `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_replay/four_views.mp4`, and `/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_replay/robot_fpv.mp4`. Run details and raw values are in `RUN_REPORT.json`.

This pass covers the fixed 456 package's physical carry, support and release trace. The 65.70 mm IK position P95 and 74.10 mm executed-pad position P95 remain separate tracking-quality limits; the 0.908 mm final placement error is not the sole acceptance result.
