#!/usr/bin/env bash
set -euo pipefail
out=${1:?fresh run directory}
recipe=$(dirname "$0")
frozen="$recipe/../posture-range-20261206/baseline"
test ! -e "$out"
mkdir -p "$out"
ln -s "$(realpath "$recipe/../package")" "$out/package"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics" \
 --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route \
 --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik --keep-torso-on-withdrawal \
 --record-issued-drives --release-station-plan "$recipe/station.json" --distance-ramped-station \
 --continuous-seat-ik --config "$recipe/config.json"
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$out/package" "$out/physics"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics"
bash "$recipe/../posture-range-20261206/render_review.sh" "$out"
"$R1_PY" "$recipe/check_lowering_visibility.py" "$out/physics" \
 "$out/visibility.json" "$out/lowering.csv" --require-visible
bash "$recipe/replay_hdf5.sh" "$out" "$out/package" "$frozen/fixture/hand_landmarks.npz"
