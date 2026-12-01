#!/usr/bin/env bash
set -euo pipefail
out=$(cd -- "$(dirname -- "$0")" && pwd)
ep=$(dirname "$out")
fixture="$ep/hoi-module-fixedep.4Uwlnf"
py=/tmp/embodiedgen-local/bin/python
codec=/home/linzhengan/miniconda3/envs/sam3/bin
source=/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-004.mp4
export PATH="$codec:$PATH" IMAGEIO_FFMPEG_EXE="$codec/ffmpeg"
export CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$fixture"
"$py" "$out/runtime_release_upright.py" "$fixture/package" "$out/physics" --render-trace "$out/physics/exec_trace.npz"
"$codec/ffmpeg" -v error -y -i "$source" -i "$out/physics/four_views.mp4" \
  -filter_complex_threads 1 \
  -filter_complex '[0:v]trim=start_frame=303:end_frame=721,settb=1001/30000,setpts=N,scale=960:720:force_original_aspect_ratio=decrease,pad=960:720:(ow-iw)/2:(oh-ih)/2[src];[1:v]settb=1001/30000,setpts=N[sim];[src][sim]hstack=inputs=2:shortest=1' \
  -an -frames:v 418 -r 30000/1001 -c:v libx264 -crf 19 -preset fast -pix_fmt yuv420p "$out/source_and_sim.mp4"
"$codec/ffmpeg" -v error -y -i "$out/physics/robot_fpv.mp4" -c copy -an -video_track_timescale 30000 "$out/robot_fpv.mp4"
for f in "$out/source_and_sim.mp4" "$out/robot_fpv.mp4"; do
  "$codec/ffprobe" -v error -count_frames -show_entries stream=width,height,nb_read_frames,r_frame_rate,duration -of json "$f"
done
"$codec/ffmpeg" -v error -y -i "$out/source_and_sim.mp4" -vf 'select=eq(n\,301)' -frames:v 1 "$out/F604_source_fourview.jpg"
(cd "$out" && sha256sum source_and_sim.mp4 robot_fpv.mp4 F604_source_fourview.jpg upright_comparison.json event_audit.json runtime_release_upright.py run.sh render.sh > artifacts.sha256)
