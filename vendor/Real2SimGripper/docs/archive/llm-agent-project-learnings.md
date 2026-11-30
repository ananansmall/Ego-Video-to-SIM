# Project learnings

## SAPIEN kinematics (2026-10-22)

SAPIEN 3.0.0b1 on dgx56 exposes `PhysxArticulation.create_pinocchio_model()`.
The returned model has full and single-link analytic Jacobian methods. Inspecting
only direct Articulation methods is insufficient to conclude that Jacobians are absent.
Before using a Jacobian in IK, verify base/world/body frames and include PAD_FWD in
the end-effector position derivative. `scripts/analysis/probe_pinocchio.py` validates
three actual arm poses against SAPIEN FK. API existence is not a completed IK solver.

## IK budgets and experiment identity (2026-10-22)

Reducing IK seeds can change the grasp branch and final physical fidelity even when
verifier PASS and follow_max look similar. Include effective ik_seeds in canonical
cache keys and exclude stale code/config entries from history, tried sets and best
selection. Compare full uncached episodes under one pipeline. Historical rounded
sweep records with fabricated knock_mm cannot serve as current scored baselines.
Match the record's seed count against the ACTIVE budget as well as its own key;
an explicit 16-seed record can reconstruct its own valid key during a 4-seed search.
Current IK reuses cost(x): each iteration uses six perturbed FK calls and one
candidate FK, not eight. The 1500 iteration count is a cap, not a measured average.

## Explicit GT ablation (2026-10-22)

vlm_guide_v2 already contained gt_dist and per-axis errors before this task; the
new agent loop already contained gt_dist. An explicit-GT control must redact current
metrics, cached history and action/tool results. A shared score containing GT remains
an indirect supervision signal in both arms; do not describe the control as having
no demonstration supervision. Keep seed, model, budget, search space, physics, IK
and independent starting caches fixed and save raw prompts and responses.

## Windows-to-Linux experiment launchers (2026-10-22)

Transfer shell files with SCP and verify LF bytes. A PowerShell here-string piped
through SSH left a trailing CR on a shell redirect, so the final probe failed to
start after the expensive benchmarks had completed. Keep completed JSON reports
and resume only missing stages. For detached jobs use subprocess.Popen with file
stdio, DEVNULL stdin and start_new_session=True; a backgrounded compound `cd &&`
shell can retain the SSH connection and block the next launch.

## Historical collision provenance (2026-10-22)

Do not treat historical GT=0.077 versus current four-seed GT=0.149 as a seed-only
comparison. The archived same-input COACD meshes have 3 versus 8 convex components
and headers threshold=0.20 versus 0.05. SAPIEN forwards threshold to COACD; a past
equal-hull observation does not prove the parameter is universally ignored.
Generation-time dependency versions are unknown, so this is provenance evidence,
not a controlled causal threshold scan. Keep actual collision options, task/GT
context, solver/adapter code and effective IK budget in cache identity.

The explicit-GT trial found the same final candidate in both arms (GT=0.338387),
at evaluation 2 with GT versus 5 without. Preserve this negative final-advantage
result. Saved responses also show stale full parameter dictionaries resetting the
base and a misread place_t direction; these are observed model actions, not an
excuse to retune the experiment after seeing its outcome.
