# File-015 contact-control v1 implementation plan

Goal: compare a bilateral-contact-gated F4326 free-bottle lift under the existing Hermite position/velocity reference and a Ruckig state-to-state reference.

## Scope

- Keep this work isolated under this directory. Do not edit the original SAPIEN bench or production modules.
- Reuse the exact D F4326 base/object poses, stock R1 URDF, hull-calibrated finger opening, and collision-hull bottle asset.
- Derive repository/workspace paths relative to the script. The private Ruckig wheel is supplied through PYTHONPATH.
- Leave robot drive gains and URDF position/velocity limits unchanged.

## Controller and gates

1. Rate-limit each finger position target by its URDF velocity limit at 250 Hz.
2. Measure per-finger normal impulse from SAPIEN contact-point normals and impulses. Require both finger normal forces above the logged threshold for 20 consecutive ticks; abort and hold without lifting if the close gate times out.
3. Hold the measured grasp without attaching the object. Solve the unchanged +50 mm pad task from the realized arm/torso state.
4. Compare a cubic Hermite position/velocity reference with a scalar-path Ruckig state-to-state trajectory at 250 Hz. Derive each mode's duration from the same URDF velocity limits; Ruckig acceleration and jerk limits use the Hermite reference bounds on that same path.
5. Stop the lift and hold current commands on sustained bilateral-contact loss. After reaching the target, hold for 50 ticks and verify bottle height, relative slip, contact, and stand impulse.

## Verification

- Run a pure self-check for the normal-force contact detector and endpoint/state constraints.
- Run the F4326 SAPIEN case in both control modes, preserving full per-tick actual qpos, commanded targets, contact normal impulses, and bottle poses.
- Success requires bottle rise within 5 mm of the 50 mm task target and no more than 3 mm pad-relative slip during the final hold. Report negative results and contact/kinematic root causes without fixture attachment.
