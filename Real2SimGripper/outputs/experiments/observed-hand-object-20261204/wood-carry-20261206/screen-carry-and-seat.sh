#!/usr/bin/env bash
set -euo pipefail
package=${1:?frozen package}; physics=${2:?completed physics directory}
config=${3:?physics config}; support=${4:?support ID}; out=${5:?new output}
mkdir "$out"
"${PIN_PY:?set Pinocchio Python}" -m pipeline.agent3.test.checks.audit_carry_pickup \
  "$package" "$physics" "$config" "$support" "$out/carry"
"$PIN_PY" -m pipeline.agent3.test.checks.screen_supported_station \
  "$package" "$physics" "$config" "$support" --arrival-grasp >"$out/lower-ik.json"
if python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["selected"] is None)' "$out/lower-ik.json"; then
  runner=outputs/experiments/observed-hand-object-20261204/wood-grasp-20261205/seeded_lower.py
  PYTHONPATH="$PWD" "${R1_PY:?set SAPIEN Python}" "$runner" "$package" "$physics/multicontact_trace.npz" \
    "$config" "$out/lower-ik.json" "$out/lower" --supported-unload --collider-bottom-normal
fi
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
carry = json.loads((out / "carry/carry-summary.json").read_text())
ik = json.loads((out / "lower-ik.json").read_text())
report_path = out / "lower/lower.json"
lower = json.loads(report_path.read_text()) if report_path.is_file() else {}
same_trace = carry["trace_sha256"] == ik["trace_sha256"] and carry["pair_sha256"] == ik["pair_sha256"]
if not same_trace or carry["arrival"]["source_frame"] != ik["source_grasp_frame"]:
    raise ValueError("Carry, measured arrival, and IK must come from the same run")
verdict = {
    "trial_lift_and_transport_observed": bool(carry["first_base_transport"]),
    "carry_grasp_retained_within_rest_geometry_band": not any(carry.get(k) for k in (
        "first_translation_crossing", "first_rotation_crossing", "first_loss_of_bilateral_after_anchor")),
    "arrival_lower_ik_eligible": ik["selected"] is not None,
    "isolated_physical_release_pass": lower.get("success"),
    "scope": "isolated seating initialized with measured arrival grasp; full release still requires continuous physics",
}
verdict["eligible_for_full_release_validation"] = all(v is True for k, v in verdict.items() if k != "scope")
(out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
print(json.dumps(verdict))
PY
