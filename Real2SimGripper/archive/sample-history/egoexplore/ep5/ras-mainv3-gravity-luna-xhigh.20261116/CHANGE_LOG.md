# Experiment change log

## 2026-11-16 — ep5 original RAS gravity quick check

- Preserved input lineage, source-frame IDs, RAS snapshot hashes, direct Stage2 logs, coordinate alignment, and metrics under this isolated attempt directory.
- Ran the original RAS `mainv3.run_stage2()` and original gravity alignment implementation against the same-source cached ep5 VGGT-Omega map using the frozen-map adapter. `stage1_strict` alignment completed in 141.2 s. This direct Stage2 run had an empty object inventory and did not create a Stage3 GLB.
- Wrote a quick source-RGB point-cloud still and diagnostic z=0 floor geometry. Point samples are visual only; floor is a two-triangle collision surface with a near-floor percentile footprint, not an independently validated support boundary. The 1.649349 scale is the prior ep5 estimate for display only; gravity metrics remain in raw map units.
- Kept a separate automatic GPU6 mainv3 attempt. Stage1 detected and mapped 46/46 object instances; the attempt reached CLIP model loading, where its configured local CLIP path was absent and Hugging Face access failed because network was unreachable. Do not count it as Stage2 or as a complete GLB.
- No tracked repository source files were changed. This experiment output is intentionally isolated; no push was performed.
EOF
- Added a sampled camera reprojection invariance check for the same RAS rigid transform applied to both points and camera poses (20,480/20,480 points; max residual 1.71e-12 px), plus an illustrative 0.1 raw-map-unit global height-shift check. This is a coordinate-frame invariance diagnostic, not an image-based absolute-up or scale validation.
