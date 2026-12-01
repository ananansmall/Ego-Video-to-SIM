#!/usr/bin/env bash
# ep4 small-flask R1_RUNNER: run SAPIEN physics + four_views render on a pair dir.
#
# This is the calibrated continuous R1 entry point for the ep4 sample, wired to
# the common entry run_video_to_r1.sh as R1_RUNNER. It consumes a `pair`
# directory (paired_targets.npz + geometry.json) and writes `physics/` with
# multicontact_trace.npz, verdict.json, four_views.mp4, source_and_sim.mp4 and
# an exec_trace.npz aligned to the unified report schema.
set -euo pipefail

py="${R1_PY:-/home/linzhengan/miniconda3/envs/embodiedgen/bin/python}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
pair="${1:?pair dir required}"
out="${2:?output dir required}"
shift 2
speed="${EP4_SPEED:-0.5}"

export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
export IMAGEIO_FFMPEG_EXE="${IMAGEIO_FFMPEG_EXE:-$(dirname "$(command -v ffmpeg)")/ffmpeg}"

mkdir -p "$out"
# 1) SAPIEN physics (250 Hz), contact policy optional.
"$py" "$repo/examples/r1_multicontact/replay_multicontact.py" "$pair" "$out" \
    ${EP4_CONTACT_POLICY:+--contact-policy} --speed "$speed" "$@"

# 2) four_views + robot FPV render from the measured trace.
trace="$out/multicontact_trace.npz"
if [ ! -s "$trace" ]; then
    echo 'r1 runner: no multicontact_trace.npz produced' >&2
    exit 4
fi
"$py" "$repo/examples/r1_multicontact/render_multicontact.py" "$pair" "$out" \
    --source "${EP4_SOURCE_VIDEO:-$repo/examples/file-003.mp4}"
test -s "$out/four_views.mp4"

# 3) align the trace to the exec_trace schema for the unified report.
#    The report's PHYSICS_TRACE_NAMES reads multicontact_trace.npz first; to let
#    the aligned schema (target_pad/target_object/...) drive the report, emit a
#    report-only physics dir containing just exec_trace.npz.
"$py" "$repo/examples/egoexplore/video_to_r1/align_multicontact_trace.py" \
    "$trace" "$out/exec_trace.npz" --dt 0.004
mkdir -p "$out/exec_report_physics"
cp "$out/exec_trace.npz" "$out/exec_report_physics/exec_trace.npz"
echo "ep4 R1 runner done: $out (four_views.mp4 + exec_trace.npz + verdict.json)"
