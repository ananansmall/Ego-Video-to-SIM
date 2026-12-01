## [2026-11-16] HOT3D wrist origin and EP5 contact gate audit

**Type**: Evidence / isolated test artifacts
**Impact**: `examples/egoexplore/ep5/hoi-hot3d-axis-clip002083/`

### Changes

- Added reproducible HOT3D MANO J0 decode using existing official MANO layer, local model assets, and `gem_env`.
- Added same-side held-out MANO↔UmeTrack wrist mapping, left/right negative control, W2C axis checks, exact calibration/extrinsic readback, and summary JSON.
- Added EP5 source/contact gate readback. No shared source, RAS output, fixture, or physics configuration was changed.

### Verification

- Decoded 150 frames for both hands; J0 offset from `wrist_xform` translation is 94.042 mm P95, held-out MANO-J0→UmeTrack position P95 1.371 mm left / 5.797 mm right.
- W2C inverse round-trips to zero error and all 1,426 samples have positive Aria +Z; side-swap holdout is >0.5 m P95.
- EP5 right F447–467 candidate uses direct J0/4/8 but remains 167.861 mm / 140.396° P95 from executed R1 pad. Contact target remains blocked.
