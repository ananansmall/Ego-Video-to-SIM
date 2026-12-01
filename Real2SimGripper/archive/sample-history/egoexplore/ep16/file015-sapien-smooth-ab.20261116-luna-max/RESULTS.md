# File-015 SAPIEN gripper schedule ablation

## Scope and timing

This isolated F4326 check uses the stock full R1 SAPIEN articulation, the same fixed D base/object pose, the copied bottle collision hull and calibrated opening target, and an 80 g free dynamic bottle on the existing diagnostic stand. The object is not welded. Robot drive stiffness/damping, friction, IK target, start pose, and the +50 mm lift goal are unchanged.

The simulation uses a 4 ms step. Every branch has the same 150 tick open settle (0.60 s), 150 tick close window (0.60 s), and 180 tick lift window (0.72 s), totaling 1.92 s through the end of lift. The smoothed schedules consume the same fixed windows; no extra ramp or hold time was added.

The only schedule tested is the open-loop fifth-order scalar profile s(u)=10u^3-15u^4+6u^5. The runner asserts s(0)=0, s(1)=1, and zero first and second derivatives at both endpoints. This is a trajectory-smoothing ablation, not an ODEAction implementation or evaluation.

## Results

Bilateral contact counts union positive-impulse contacts across the two separate finger/bottle contact rows. Stand impulses count only positive impulse rows; a contact manifold alone does not establish support.

| Case | Close bilateral / 150 | Lift bilateral / 180 | Positive finger ticks (close / lift) | Pad delta-Z, first-to-last lift tick (mm) | Bottle peak / final rise from post-close (mm) | Max relative translation (mm) | Max relative rotation (deg) | Positive stand impulse ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy step-close + linear lift | 11 | 177 | 19 / 178 | 26.299 | 8.131 / 7.401 | 19.004 | 8.175 | 86 |
| Fifth-order close only | 0 | 122 | 0 / 133 | 26.311 | 11.357 / 11.357 | 14.907 | 5.321 | 108 |
| Fifth-order lift only | 11 | 180 | 19 / 180 | 28.886 | 14.465 / 14.465 | 14.454 | 6.149 | 92 |
| Fifth-order close + lift | 0 | 120 | 0 / 127 | 28.911 | 13.368 / 13.368 | 15.575 | 7.693 | 109 |

The 50 mm pad target was not reached in any branch. Final stand manifolds remained listed, but every branch ended with a zero-impulse stand contact row. Thus the additional bottle rise does not demonstrate a stable free lift.

The close ramp reduced the largest commanded finger-target change from 18.439 / 21.055 mm in one tick to 0.230 / 0.263 mm per tick. With the same 0.60 s close budget, neither close-ramped case produced positive finger contact during closure. Finger contact appeared only after lift motion began; these are not successful closes.

For lift, the minimum-jerk schedule reduced the first/last progress increment from 0.005556 to 0.00000170, while its maximum per-tick progress increment rose to 0.010416 (1.875 times the linear schedule's constant 0.005556). The maximum 10-joint command-vector increment consequently rose from 0.001705 to 0.003196 rad/tick. Lift-only improved observed bottle/pad drift relative to legacy, but still missed the pad target and ended without positive stand support. These results show a tradeoff from changing open-loop timing under fixed duration; they do not establish an ODEAction benefit.

The legacy rerun exactly matched the previous v2 result for closure/lift bilateral counts, bottle displacement, maximum translation/rotation drift, and final stand manifold state. Per-step command targets, actual qpos, bottle poses, and contact rows are preserved in each trace.

## Reproduction

Run from the Linux repository root on dgx56:

    cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
    PY=/home/linzhengan/miniconda3/envs/robotwin_curobo/bin/python
    SCRIPT=examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max/file015_sapien_full_r1_check.py
    CUDA_VISIBLE_DEVICES=7 "$PY" "$SCRIPT" --mode lift --out examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max/legacy_original
    CUDA_VISIBLE_DEVICES=7 "$PY" "$SCRIPT" --mode lift --smooth-close --out examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max/close_smooth_only
    CUDA_VISIBLE_DEVICES=7 "$PY" "$SCRIPT" --mode lift --smooth-lift --out examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max/lift_smooth_only
    CUDA_VISIBLE_DEVICES=7 "$PY" "$SCRIPT" --mode lift --smooth-close --smooth-lift --out examples/egoexplore/ep16/file015-sapien-smooth-ab.20261116-luna-max/both_smooth

## Files

- file015_sapien_full_r1_check.py: isolated runner with independent --smooth-close and --smooth-lift switches.
- summary.json: per-case contact intervals, command increments, measured motion, final stand rows, and exact baseline comparison.
- legacy_original/, close_smooth_only/, lift_smooth_only/, both_smooth/: each contains lift_result.json and full lift_trace.json.
- input_manifest.sha256: hashes of the isolated runner and copied inputs.
