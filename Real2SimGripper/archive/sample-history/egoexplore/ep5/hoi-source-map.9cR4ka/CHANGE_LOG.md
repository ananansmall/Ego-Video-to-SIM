# Change log

## 2026-11-16

- Added an isolated side-aware EF3R MANO-to-R1 pad candidate generator for F303-F720.
- Preserved per-side validity, observation count, fill/anchor/rejection flags, source row mapping, tactile counts, and timestamps.
- Added regression checks: right targets remain unchanged; left targets use the correct SVD chirality and retain original source/quality labels.
- Added F509 source-image projection of both candidate hands and the frozen fixture's actual R1 FK pad triad.
- Marked contact-target use blocked; existing calibrated fixed grasp and support-gated release remain the accepted physical fixture.
