# RAS hand/object dedup repair plan

## Goal
Keep RAS Stage2 from unioning a human/hand proxy with a different scene object while preserving geometry-driven object aliases and the cached same-source Stage3 path.

## Design choices
1. **Recommended: gate cross-category overlap edges between hand/human classes and all non-hand/human classes.** This prevents a hand-like instance from entering a rigid-object union transitively, while bottle/flask and other non-human object merges retain the existing overlap rule.
2. Disable all cross-category merges. This would prevent this error but also discard valid same-object aliases.
3. Raise or symmetrize the overlap threshold. This does not address transitive bridging and can break valid aliases.

The change belongs at both cross-category union boundaries: Stage2 `cross_category_deduplicate` and Stage3 post-mesh `deduplicate_3d_assets`. `glove` is treated as a hand proxy because the current SAM category is `glove_2` and its overlap with `flask_0` caused the observed bridge. Existing source maps, masks, R/t, floor, support meshes, and Stage3 functions stay unchanged.

## Implementation and checks
1. Preserve the original 42-instance post-dedup cache and failed Stage3 outputs as comparison evidence.
2. Move the existing exact body-part set and predicate into a lightweight shared module; keep Stage1 behavior through its existing alias, add hand-proxy aliases for Stage2, and skip only hand/human-versus-other edges before overlap computation.
3. Add a small synthetic regression: bottle/flask may merge on the current asymmetric overlap rule, flask/glove must remain separate in Stage2, and coincident glove/rigid meshes must both survive post-mesh dedup.
4. Re-run the original cross-category function on `_pre_dedup_masks.pkl` with the previously A/B-checked cached-neighbor overlap routine. Verify the original source flask track, the permitted bottle/flask union, the excluded glove pair, and the measured 42-to-45 inventory change after blocking five logged hand/object edges; retain both cache hashes.
5. Resume original mainv3 Stage3 from the corrected cache and exact same source video, frozen raw map, R/t and room-plane mask cache only when one GPU has at least 22 GiB free. Preserve all prior outputs. Verify `final_scene.glb` and mesh primitives; no point-cloud substitution.
6. Confirm the pre-existing source RGB background mask excludes the raw bottle/flask/glove masks and that the z=0 floor, rack/counter supports, and shared metric transform remain the verified Stage2 package. Do not alter robot/hand control.

## Success criteria
- Regression passes; hand/human and non-hand candidates never share a component in Stage2 point-cloud dedup or Stage3 mesh-bbox dedup.
- Bottle/flask source pair still merges when its observed geometry qualifies.
- Corrected cache visibly keeps the `glove_2` and physical flask/bottle groups separate, with source-frame visibility accounted for and no stale 42-instance cache used.
- Full resumed RAS run writes a triangle-mesh `final_scene.glb`; scene lineage and GPU/log paths are preserved.
