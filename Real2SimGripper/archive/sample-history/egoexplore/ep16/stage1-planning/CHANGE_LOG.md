## [2026-11-15] Stage 1 source-indexed contact-window planner

**Type**: Added
**Scope**: `examples/egoexplore/ep16/stage1-planning/`

### Changes
- Added `plan_contact_windows.py` to join exact Stage0, SAM3, EF3R, render, hand projection, and optional support-probe evidence; generate proposed object-relative targets and opposite mesh-surface candidates.
- Added `contact_windows_verified.json` for Stage2 review, with two object-level groups, per-hand proposals, unresolved release, and no consumable targets.
- Added `contact_windows_support_qa.json` as a separate diagnostic with contiguous support samples and optional source-projection probe.
- Added `PLAN.md` and `README.md` documenting schema, gates, provenance, and reproduction.

### Verification
- `python -m py_compile plan_contact_windows.py`: passed.
- `plan_contact_windows.py --self-test`: passed for multiple intervals, missing-observation splitting, and invalid-scale/unsupported-target rejection.
- Frozen-input output audit: exact source IDs, finite `T_object_pad`, `physically_verified=false`, `status=proposed`, release unresolved, and `consumable=false`.
- The source-projection support heights are candidate surface estimates only; no physical support or grasp was verified.
