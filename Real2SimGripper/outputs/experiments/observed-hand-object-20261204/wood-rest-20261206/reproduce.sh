#!/usr/bin/env bash
set -euo pipefail
b=outputs/experiments/observed-hand-object-20261204
receipt="$b/wood-rest-20261206"
out=${1:?new batch directory}
kind=${2:-strict}
flags=()
case "$kind" in
  strict) flags=(--rest-before-source-rejoin --evidence-withdrawal-rejoin --continuous-release-rejoin) ;;
  terminal) ;;
  *) exit 2 ;;
esac
bash "$b/wood-carry-20261206/reproduce-candidate.sh" "$out/$kind" "$receipt/$kind.json" "${flags[@]}"
bash "$b/wood-normal-20261205/pack-continuous.sh" "$out/$kind"
ffmpeg=$("$R1_PY" -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')
"$ffmpeg" -hide_banner -loglevel error -y -i "$out/$kind/physics/four_views.mp4" \
  -vf 'crop=iw/2:ih/2:0:0' -an -c:v libx264 -pix_fmt yuv420p "$out/$kind/episode/third-person.mp4"
