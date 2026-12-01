# File-015 rack support calibration v2

## Outcome

**Support calibration failed.** This pass does not identify the rack slot floor, inner walls, or a load-bearing contact surface. Keep those geometry fields unknown (`null`) and do not open the gripper on the basis of this analysis.

The source is one RGB camera stream plus a calibrated tracker; the episode has no hardware depth. The exact-frame MoGe v2 exports are monocular depth predictions at 720×368, so their point clouds are evidence for local relative structure only. No physical rack height or slot dimension is accepted here.

## Same-frame depth check

The isolated script [file015_moge_local_support.py](file015_moge_local_support.py) fits a robust plane to bright, low-chroma tabletop pixels next to the SAM vial mask, then compares that frame’s lower visible vial-mask band and nearby cyan-colored pixels to the fitted plane. It uses each frame’s exact MoGe intrinsics and depth; the SAM vial mask removes the vial from tabletop candidates. Cyan pixels are a color proxy for visible rack material, not a segmentation of the hidden slot.

| Frame | Table candidate / inliers | Table plane absolute residual (median / P95) | Vial lower-band signed distance to plane (P05 / median / P95) | Nearby cyan proxy signed median |
|---|---:|---:|---:|---:|
| F4284 | 3,399 / 3,307 | 0.77 / 2.87 mm | −66.3 / −55.4 / −49.7 mm | −48.7 mm |
| F4296 | 3,548 / 3,335 | 0.63 / 2.70 mm | −57.0 / −48.2 / −42.5 mm | −26.6 mm |

The plane normal sign is arbitrary; the signed distances should not be read as “above” or “below.” The lower visible vial band is about 48–55 mm from the predicted local tabletop plane in both frames, and lies near visible cyan pixels in the image. That is not a contact measurement: transparent rack geometry and monocular depth can shift or fill these surfaces, and the bottom band is the visible mask boundary rather than a directly observed hidden contact point. The table plane residual measures fit consistency within the selected pixels, not MoGe’s physical depth accuracy.

Annotated overlays and colored depth views are in `sameframe_F4284_overlay.jpg`, `sameframe_F4296_overlay.jpg`, `sameframe_F4284_depth.jpg`, and `sameframe_F4296_depth.jpg`. The JSON report keeps the full per-frame intrinsics, mask bounds, fit counts, residual quantiles, plane parameters, and signed-distance distributions in [sameframe_support_depth.json](sameframe_support_depth.json).

## Multi-view gate

The supplementary exact-MoGe feature-PnP audit is [moge_pair_registration.json](moge_pair_registration.json). F4284↔F4296 has only 5.0 mm / 0.15° forward-reverse closure, but held-out reprojection P95 is 226.9 px / 48.9 px, so that pair is not a reliable validation of local geometry. Long-baseline F4284↔F4341 has 12 RANSAC inliers in each direction, held-out median/P95 errors of 92.96/558.89 px and 92.14/540.09 px, and 34.0 mm / 1.92° closure. F4296↔F4341 has 12/11 inliers, held-out median/P95 errors of 8.60/158.93 px and 2.35/418.38 px, and 13.1 mm / 0.68° closure. These results do not transfer a calibrated rack surface to the post-lift view.

The independent static-background temporal-PnP audit in `../file015-rack-root-audit/pnp-4284.json` and `../file015-rack-root-audit/pnp-4296.json` also does not validate the old cyan outer-corner point in F4341: its held-out reprojection miss is 88.59 px and 61.32 px, respectively. That point is an outer corner and does not define slot interior geometry. HaWoR was not used to claim metric slot geometry because its camera/global transform was not validated against the calibrated tracker for these views.

## Decision and reproduction

No floor, inner wall, opening depth, load, or support pose is estimated; all remain unknown. The source event audit also shows the bottle remains in both hands through F4428, so this branch provides no source-grounded release event for the requested interval.

Reproduce on `dgx56` from the repository root:

```sh
/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python -m py_compile examples/egoexplore/ep16/file015-rack-calibration-v2/file015_moge_local_support.py
/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python examples/egoexplore/ep16/file015-rack-calibration-v2/file015_moge_local_support.py
```

The run writes the JSON and four overlays beside the script. No production code or source data was changed.
