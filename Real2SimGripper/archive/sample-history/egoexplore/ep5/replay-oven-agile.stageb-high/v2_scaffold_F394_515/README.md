# Stage B short preflight record

This is a V2-scaffold control experiment, not dense-retarget validation. It uses the frozen V2 target arrays for source frames 394-515 and the isolated runner copy, which recomputes WBC IK. It applies zero AGILE edits. It is not the historical V2 robot execution trace, and it does not include seating or release. F509 is in the short window; F584 seated evidence is independently recorded under release_anchor/.

## Reproduction

From the stageb-high directory on dgx56:

```bash
/tmp/embodiedgen-local/bin/python replay_paired_scene.py v2_scaffold_F394_515/package v2_scaffold_F394_515/ik --plan-only
/tmp/embodiedgen-local/bin/python replay_paired_scene.py v2_scaffold_F394_515/package v2_scaffold_F394_515/physics --plan v2_scaffold_F394_515/ik/ik_plan.npz
```

The isolated runner sets ROOT to the repository, adds the prepare_full_scene module directory, and short-window mode saves short_trace.npz and returns before release/place gates.

## Result

Package digest fa3af8c20007bab9c4b524471fd86809d46d0741bdd417f86a6dac0a411b80bd. Trace SHA-256 0724d302fcc09e5f751189fa7c586d04eb10cd82beaacf6e400b2c0f8a48dd6a.

122 frames / 1,017 physics substeps; IK p95 0.673 mm / 0.329 degrees; executed pad position error p95 60.14 mm; object actual-vs-target max 113.03 mm. Commanded-world object displacement over this segment is 308.43 mm, not object slip. Right finger contact occurred in 95 frames; summed table impulse 8.86 Ns; no chair/ground or robot-furniture contacts. The pad tracking result is a failed short physical control preflight. It cannot qualify the dense candidate or isolate oven geometry. The pair-transform metric is omitted because it was not validated against the frozen V2 exec trace.

The earlier F503-515 cold slice is retained as a cold-start diagnostic only; parent comparison also found high pad tracking error in the continuous baseline around F503-515.
