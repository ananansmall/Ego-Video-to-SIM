#!/usr/bin/env bash
set -euo pipefail
out=${1:?new case output}
receipt=${2:?stage 2 station receipt}
shift 2
p=inputs/frozen/chairbottle/package
mapfile -t args < <(python3 -c 'import json; print(*json.load(open("configs/mobile/mobile_suite.json"))["runner_args"], sep="\n")')
"${R1_PY:?set SAPIEN Python}" pipeline/agent3/stage2/replay_multicontact.py "$p" "$out/physics" "${args[@]}" \
  --config configs/mobile/mobile_physics_gates.json --follow-base-route --release-station-plan "$receipt" \
  --record-issued-drives --record-lower-ik --continuous-seat-ik "$@"
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$p" "$out/physics"
