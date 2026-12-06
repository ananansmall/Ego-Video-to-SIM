#!/usr/bin/env bash
set -euo pipefail
run=${1:?completed run}
pkg=${2:?frozen cup package}
hand=${3:?frozen source hand}
trace="$run/physics/multicontact_trace.npz"
replay="$run/a5a6/replay"
episode="$run/a5a6/issued_drive_episode.hdf5"
mkdir -p "$run/a5a6"
"$R1_PY" pipeline/agent6/test/checks/check_issued_drive_trace.py "$trace"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$pkg" "$trace" "$replay"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py build "$pkg" "$trace" "$replay/issued_drive_replay.npz" "$episode"
"$R1_PY" pipeline/agent3/test/cup_tables/embed_hand_provenance.py --episode-hdf5 "$episode" --hand-input-npz "$hand" \
  --paired-targets-npz "$pkg/paired_targets.npz" --generator pipeline/agent4/test/vary_cup_hand_motion.py \
  --source-label fixture/hand_landmarks.npz --sidecar "$run/a5a6/hand_input_provenance.json"
"$R1_PY" pipeline/agent5/test/robotwin/issued_drive_episode.py check \
  "$pkg" "$trace" "$replay/issued_drive_replay.npz" "$episode" "$run/a5a6/readback.json"
"$R1_PY" pipeline/agent6/test/checks/replay_issued_drive.py "$pkg" "$episode" "$run/a5a6/direct-hdf"
"$R1_PY" "$(dirname "$0")/../posture-range-20261206/check_replay.py" "$run" --dense-mechanical
