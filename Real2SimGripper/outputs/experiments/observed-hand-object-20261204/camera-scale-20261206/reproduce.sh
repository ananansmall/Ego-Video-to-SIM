#!/usr/bin/env bash
set -euo pipefail
b=outputs/experiments/observed-hand-object-20261204
p=inputs/frozen/chairbottle
out=${1:?new run directory}
receipt=${2:?bound station receipt}
shift 2
mapfile -t args < <(python3 -c 'import json; print(*(x for x in json.load(open("configs/mobile/mobile_suite.json"))["runner_args"] if x != "--no-head-ik"), sep="\n")')
"${R1_PY:?set SAPIEN Python}" pipeline/agent3/stage2/replay_multicontact.py "$p/package" "$out/physics" "${args[@]}"   --config configs/mobile/mobile_physics_gates.json --follow-base-route --release-station-plan "$receipt"   --record-issued-drives --record-lower-ik --continuous-seat-ik --rest-before-source-rejoin   --evidence-withdrawal-rejoin --continuous-release-rejoin   --head-camera-track "$p/registered_cameras_37frames.npz" "$@"
"$R1_PY" pipeline/agent3/stage2/audit_contact_replay.py "$p/package" "$out/physics"
bash "$b/wood-normal-20261205/pack-continuous.sh" "$out"
ffmpeg=$("$R1_PY" -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')
"$ffmpeg" -hide_banner -loglevel error -y -i "$out/physics/four_views.mp4"   -vf 'crop=iw/2:ih/2:0:0' -an -c:v libx264 -pix_fmt yuv420p "$out/episode/third-person.mp4"
