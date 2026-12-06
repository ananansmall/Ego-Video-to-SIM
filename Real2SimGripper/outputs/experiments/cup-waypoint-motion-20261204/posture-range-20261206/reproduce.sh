#!/usr/bin/env bash
set -euo pipefail
out=${1:?fresh output}
ref=outputs/experiments/hand-input-cup-20261204
observed=outputs/experiments/bimanual-lookahead-20261203/hot3d-002075/official_hand_landmarks.npz
expected=outputs/experiments/cup-waypoint-motion-20261204
variant=${2:-baseline}
case "$variant" in baseline|far-high) ;; *) exit 2 ;; esac
test ! -e "$out"
mkdir -p "$out"
if [[ "$variant" == far-high ]]; then
  "$R1_PY" pipeline/agent3/test/cup_tables/make_cup_hand_fixture.py pipeline/agent3/test/cup_tables/geometry.json "$out/scene-hand" --rear-extra-distance-m .60 --rear-height-delta-m .08
  ref="$out/scene-hand"
else
  ref="$ref/fixture"
fi
"$R1_PY" pipeline/agent4/test/vary_cup_hand_motion.py "$ref" "$observed" "$out/fixture"
"$PIN_PY" pipeline/agent3/test/checks/cup_r1_prepare.py "$out/fixture" "$out/package" --hand-input "$out/fixture/hand_landmarks.npz"
if [[ "$variant" == baseline ]]; then
cmp "$out/fixture/hand_landmarks.npz" "$expected/fixture/hand_landmarks.npz"
cmp "$out/package/paired_targets.npz" "$expected/package/paired_targets.npz"
fi
"$R1_PY" pipeline/agent3/test/cup_tables/check_hand_input.py "$out/fixture/hand_landmarks.npz" "$out/package" "$out/hand_mapping_check.json"
"$R1_PY" pipeline/agent3/stage2/replay_multicontact.py "$out/package" "$out/physics"   --contact-policy --speed .5 --no-second-pass --carry-path source --follow-base-route   --settled-release --measured-lock-rejoin --pink-acquire-ik --no-head-ik   --keep-torso-on-withdrawal --record-issued-drives --config configs/mobile/mobile_physics_gates.json
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$out/package" "$out/physics"
"$R1_PY" pipeline/agent3/stage2/render_multicontact.py "$out/package" "$out/physics"
"$R1_PY" pipeline/agent3/test/cup_tables/show_public_turn.py "$out/package" "$out/physics"
trace="$out/physics/multicontact_trace.npz"
replay="$out/a5a6/replay"
episode="$out/a5a6/issued_drive_episode.hdf5"
mkdir -p "$out/a5a6"
"$R1_PY" pipeline/agent6/test/checks/check_issued_drive_trace.py "$trace"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$out/package" "$trace" "$replay"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode"
"$R1_PY" pipeline/agent3/test/cup_tables/embed_hand_provenance.py   --episode-hdf5 "$episode" --hand-input-npz "$out/fixture/hand_landmarks.npz"   --paired-targets-npz "$out/package/paired_targets.npz"   --generator pipeline/agent4/test/vary_cup_hand_motion.py   --source-label fixture/hand_landmarks.npz --sidecar "$out/a5a6/hand_input_provenance.json"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py check   "$out/package" "$trace" "$replay/issued_drive_replay.npz" "$episode" "$out/a5a6/readback.json"
"$R1_PY" pipeline/agent6/test/checks/compare_issued_drive_replay.py "$episode" "$out/a5a6/agent6_comparison.json"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$out/package" "$episode" "$out/a5a6/direct-hdf"
