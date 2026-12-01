# EP5 source-contact audit plan

## Goal

Determine whether the F447–467 right-hand contact window has source-supported hand/object geometry suitable for a new AGILE contact target, while leaving the shared source, frozen pair, carry grasp, and accepted release run unchanged.

## Assumptions

- Source video frame ID equals the EF3R timeline index; preserve source frame IDs and direct/fill provenance.
- Use only existing source RGB/RAS frames, EF3R `joint_xyz_cam`, source tactile rows, SAM3 masks and flask-pose fits. Do not re-segment or fit a hand/object transform from R1 errors.
- The existing fixed metric flask mesh supplies a shape prior. Any hidden neck/end geometry remains inferred unless visible in that exact frame.

## Completed

1. Joined exact source frames 447, 450, 455, 460, 462, and 467 with video, EF3R, camera and tactile provenance. Confirmed right J0/J4/J8 are direct, non-filled. Reported source-side contact identity separately from precise contact-patch geometry.
2. For same-frame flask fits, measured decoded joint-center distances to nearest mesh triangles, expressed joints in inferred flask-local coordinates, and projected axes/joints onto exact source RGB. F462 was left without a 3D pose because no same-frame flask pose fit exists.
3. Saved the source montage, machine-readable report, exact F467 AGILE input manifest, native optimizer configs/logs, commands and artifact hashes.
4. Completed the native one-frame F467 AGILE run with object contact enabled, fixed scale, 362×720 rendering, 24 depth layers, and 12,000 faces per bin. Read back the optimized pose against the same source frame, fixed flask mesh, and native z-buffer; the output failed the contact gate, so no new R1 target is accepted.

## Verification

The audit asserts exact source-frame joins and non-filled right J0/J4/J8. Numeric surface distances are unsigned point-to-triangle distances from decoded joint centers, not skin-contact truth. The F467 AGILE input contract and full native optimizer run passed. The optimized result did not pass source-aligned contact evidence; source-contact identity, optimizer execution, and an accepted R1 target remain separate gates.
