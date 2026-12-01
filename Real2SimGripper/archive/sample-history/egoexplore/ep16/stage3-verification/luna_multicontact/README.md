# Stage3 multi-contact audit (isolated)

This directory is a private verification copy. It does not replace the existing `examples/r1_multicontact` runner or promote results to calibrated file-015 physics.

## Reproduce

Run from the repository root with the `robotwin_curobo` Python environment:

```bash
python examples/egoexplore/ep16/stage3-verification/luna_multicontact/cycle_gate.py
python examples/egoexplore/ep16/stage3-verification/luna_multicontact/physics_gate_smoke.py
python examples/egoexplore/ep16/stage3-verification/luna_multicontact/replay_multicontact.py examples/r1_multicontact/diagnostic-fixture examples/egoexplore/ep16/stage3-verification/luna_multicontact/old-fixture-no-release --speed 0.5
```

The gate regression preserves a one-frame delay between a phase edge and its opening target while expiring older, unrelated release candidates. The runner copy counts authorization, measured opening, physical finger-contact loss plus pad/object clearance, and regrasp as separate events. Both finger joint positions must support an opening/closure claim.

## Results

`diagnostics.json` is the compact machine-readable result. The contact-level positive uses the existing flask collision mesh, corrected isolated mass (0.08 kg) and non-penetrating support pose, plus two kinematic pads. At 250 Hz it measured 35 support-contact frames, 26 simultaneous support-plus-bilateral frames, 21 settled support frames (linear speed <0.01 m/s and angular speed <0.1 rad/s), 1.01 mm maximum planar drift, two clearance events (steps 8 and 24), and regrasp contacts (steps 9 and 27). Peak supported-frame linear speed was 0.116 m/s because the object settles from its initial 1 mm clearance; the report does not hide that transient.

The elevated no-support control kept bilateral finger contact for 10 frames but had zero support impulse and zero authorization, clearance, or regrasp. This checks the release gate against bilateral grasp alone.

The R1 runner was also executed against the old diagnostic pair at 125 Hz. It produced 0 authorization, measured opening, and clearance events; only 2 bilateral-contact rows; and 3.009 m maximum object/pad pair-position error. This pair remains a negative fixture: it assigns 8 kg to the small flask, embeds the target object in its support, and its object pose does not follow its lifted pad. The positive fixture is not an R1/WBC run and neither result validates file-015.

## Scope

`cycle_gate.py`, `replay_multicontact.py`, and `physics_gate_smoke.py` here are isolated audit artifacts for parent review. The SAPIEN positive uses kinematic pads, so it verifies real support/finger contact impulses and the gate’s event bookkeeping, not robot actuation, source alignment, object slip under R1, or a video-derived grasp trajectory. Do not describe it as a successful file-015 replay.
