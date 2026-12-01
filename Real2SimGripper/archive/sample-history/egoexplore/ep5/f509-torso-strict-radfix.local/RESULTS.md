# F509 torso-strict corrected-yaw planner

Attempt: isolated candidate using the frozen ep5 pair and BASE IK plan.

## Source and rerun

Generator: `gen_strict_plan.py`. It matches the oven replay's fixed-root plan-only scene, uses the frozen BASE x/y offsets directly (they are already relative to `R1_BASE_P`), passes the frozen absolute yaw reference into `smooth_wbc_track`, and saves the returned yaw as absolute. It edits only F49;ßuÁ‚ùÁS520; F498/F521 and all other rows remain byte-identical in base and arm q. Where smooth q would cross the replay's torso pitch cap, it bisects along the line from the frozen q to the smoothed q and chooses the largest feasible interpolation fraction.

Generate:

```sh
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
/tmp/embodiedgen-local/bin/python examples/egoexplore/ep5/f509-torso-strict.local/gen_strict_plan.py \
  --pair examples/egoexplore/ep5/contact-replay.qDMqST/ep5/refined \
  --base-plan examples/egoexplore/ep5/contact-replay.qDMqST/ep5/ik/ik_plan.npz \
  --out examples/egoexplore/ep5/f509-torso-strict-radfix.local/ik
```

Replay:

```sh
/tmp/embodiedgen-local/bin/python examples/egoexplore/ep5/replay-oven-agile.high/replay_paired_scene.py \
  examples/egoexplore/ep5/contact-replay.qDMqST/ep5/refined \
  examples/egoexplore/ep5/f509-torso-strict-radfix.local/physics \
  --plan examples/egoexplore/ep5/f509-torso-strict-radfix.local/ik/ik_plan.npz
```

The generator prints frozen FK p95 0.1602 mm / 0.1921∞ before optimization, matching the frozen plan's stored metrics. Independent full-plan FK output is in `fk_diagnostic.npz` and summarized in `FK_DIAGNOSTIC.json`; those diagnostics do not alter the plan used by the combined run.

## Candidate identity and checks

Plan SHA256: `6353b521e860f5915af8334970171eac943cf1036c96830841ea17f7b49ad2ba`

Frozen pair package SHA256: `c2aba39548ae25037d2bac0135aa43874a4bfa1781f69640a63f37cba15fe84a`

- Independent candidate FK: p95 0.283 mm / 0.287∞ across the full plan.
- F499∫w^~)ﬁw520 FK: p95 1.211 mm, peak 1.270 mm.
- Outside-window base and arm q: exact match to frozen plan.
- Max F49:È›y¯ßy”521 arm joint step: 8.9865∞, compared with 8.9920∞ frozen.
- Joint-limit violation: 0∞; minimum joint margin 31.84∞.
- Planning torso caps: [19∞, 21∞, 21∞]; planned peaks [18.9883∞, 20.9790∞, 21.0000006∞]. The 0.0000006∞ excess is floating-point tolerance.
- Standalone physical replay passed: 179 bilateral frames, lift F459, chair contact F593, release F600, 4.036 s chair-only support, 0 mm final 15-frame drift, 3.05 mm final XY error, no unexpected robot contacts.
- F49:È›y¯ßy”520 executed pad error: p95 106.54 mm, peak 108.26 mm at F509. This improves the frozen-plan 109.1 / 110.9 mm slightly; the main improvement comes from the separate Hermite substep controller.

The plan NPZ retains the frozen plan's legacy `position_error_mm` and `orientation_error_deg` metadata fields. Use the independent FK arrays/report above for the candidate's true FK errors.
