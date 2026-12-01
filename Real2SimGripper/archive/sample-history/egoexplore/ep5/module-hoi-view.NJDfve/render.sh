#!/usr/bin/env bash
set -euo pipefail
repo=/cto_studio/linzhengan/3d_ws/Real2SimGripper
ep="$repo/examples/egoexplore/ep5"
fixture="$ep/hoi-module-fixedep.4Uwlnf"
trace="$ep/module-hoi.VHctWG/hermite"
out=$(mktemp -d "$ep/module-hoi-view.XXXXXX")
py=/tmp/embodiedgen-local/bin/python
codec=/home/linzhengan/miniconda3/envs/sam3/bin
source=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4
export PATH="$codec:$PATH" IMAGEIO_FFMPEG_EXE="$codec/ffmpeg"
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf '%s\n' "$out"
cp "$trace/verdict.json" "$out/"
cp /tmp/ep5-module-hoi-render-20261116.sh "$out/render.sh"
cd "$fixture"
"$py" runtime_replay.py "$fixture/package" "$out" --render-trace "$trace/exec_trace.npz" >"$out/render.log" 2>&1
"$codec/ffmpeg" -v error -y -i "$source" -i "$out/four_views.mp4"   -filter_complex_threads 1   -filter_complex '[0:v]trim=start_frame=303:end_frame=721,setpts=PTS-STARTPTS,scale=960:720:force_original_aspect_ratio=decrease,pad=960:720:(ow-iw)/2:(oh-ih)/2[src];[1:v]setpts=PTS-STARTPTS[sim];[src][sim]hstack=inputs=2:shortest=1'   -an -frames:v 418 -c:v libx264 -crf 19 -preset fast -pix_fmt yuv420p "$out/source_and_sim.mp4"
for f in "$out/source_and_sim.mp4" "$out/robot_fpv.mp4"; do
  "$codec/ffprobe" -v error -count_frames -show_entries stream=width,height,nb_read_frames,r_frame_rate -of json "$f"
done
(cd "$out" && sha256sum source_and_sim.mp4 robot_fpv.mp4 verdict.json render.sh > artifacts.sha256)
