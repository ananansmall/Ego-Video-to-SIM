#!/usr/bin/env bash
set -euo pipefail
run=${1:?completed run directory}
physics="$run/physics"
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py \
  "$run/package" "$physics" "$physics/head_object_pixels.csv"
ff=$("$R1_PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
"$ff" -nostdin -hide_banner -loglevel error -y -i "$physics/four_views.mp4" -i "$physics/robot_head.mp4" \
  -filter_complex_threads 1 -filter_complex '[0:v]crop=iw/2:ih/2:0:0,scale=360:270,setsar=1[a];[1:v]scale=360:270:force_original_aspect_ratio=decrease,pad=360:270:(ow-iw)/2:(oh-ih)/2,setsar=1[b];[a][b]hstack,fps=6,split[x][y];[x]palettegen=max_colors=128[p];[y][p]paletteuse=dither=bayer' \
  -loop 0 "$physics/third_and_head.gif"
