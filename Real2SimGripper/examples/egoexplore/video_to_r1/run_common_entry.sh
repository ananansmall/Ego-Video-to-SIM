#!/usr/bin/env bash
# run_common_entry.sh — bind the public entry run_video_to_r1.sh stages to
# trusted on-disk caches so both the 456 and ep4 samples run the SAME pipeline
# (Stage 0 冻结 → pair 冻结 → R1 物理回放 → 四视图渲染 → 统一报告) 在一条命令下.
#
# 与 run_video_to_r1.sh 的契约对照:
#   * 456 / ep4 都没有可用的 EF3R 观测(inference_output.pt)本机已核实缺失,
#     因此注册观测阶段(register_video_observations.py)是缺口;本驱动用已落盘
#     trusted pair 作为"retarget 冻结",跳过注册与 AGILE 合并(它們的
#     agile_windows.json 生产者不在仓库,属已知缺口,见 PIPELINE_MAP §4.1).
#   * R1_RUNNER 由样本脚本提供(456 → replay-paired 链,ep4 → run_ep4_r1_runner.sh).
#   * 报告 --physics 指向只含 aligned exec_trace 的目录(避免 multicontact_trace
#     优先遮挡 target_pad/target_object).
#
# 用法:
#   run_common_entry.sh <sample> <run_dir> [R1_RUNNER_ARGS...]
#   sample ∈ {456, ep4}
set -euo pipefail

sample="${1:?sample required: 456|ep4}"
run_dir="${2:?run directory required}"
shift 2
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
py="${R1_PY:-/home/linzhengan/miniconda3/envs/embodiedgen/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
export IMAGEIO_FFMPEG_EXE="${IMAGEIO_FFMPEG_EXE:-$(command -v ffmpeg)}"
mkdir -p "$run_dir"

# ---- sample-specific resolution -------------------------------------------
case "$sample" in
456)
  video="$repo/examples/456483158.mp4"
  config="$repo/examples/456483158-mobile-grasp/configs/stage0-consolidation-v1.json"
  pair="$repo/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined/paired_targets.npz"
  ik="$repo/examples/456483158-mobile-grasp/scene_agile/template-456.f9JUrt/refined_ik/ik_plan.npz"
  R1_RUNNER="$repo/examples/456483158-mobile-grasp/scene_agile/full-scene-dev.tYpPDq/replay_paired_scene.py"
  runner_mode="--render-trace"
  phys_final="$run_dir/physics"
  ;;
ep4)
  video="$repo/examples/file-003.mp4"
  config="$repo/examples/egoexplore/ep4/configs/stage0-small-flask-v1.json"
  pair="$repo/examples/egoexplore/ep4/runs/source-small-flask-20261117/r1_parent/source_pair/paired_targets.npz"
  R1_RUNNER="$repo/examples/egoexplore/ep4/run_ep4_r1_runner.sh"
  runner_mode=""
  phys_final="$run_dir/physics"
  ;;
*)
  echo "unknown sample '$sample' (456|ep4)" >&2; exit 2
  ;;
esac

# ---- Stage 0 冻结 -----------------------------------------------------------
if [ ! -s "$run_dir/stage0/stage0_trace.npz" ]; then
  "$py" "$repo/scripts/stage0_trace.py" --config "$config" --out "$run_dir/stage0"
fi
# sample scene assets for kinematic render (456 uses its own config; ep4 uses RAS map points).
if [ ! -s "$run_dir/stage0/render/stage0_frame_errors.csv" ]; then
  scene_args=()
  case "$sample" in
  456) scene_args+=(--config "$config") ;;
  ep4) scene_args+=(--config "$config") ;;
  esac
  "$py" "$repo/scripts/stage0_render.py" --trace "$run_dir/stage0/stage0_trace.npz" \
      --video "$video" "${scene_args[@]}" --out "$run_dir/stage0/render"
fi

# ---- pair 冻结(trusted cache) --------------------------------------------
mkdir -p "$run_dir/pair"
if [ -d "$(dirname "$pair")" ]; then
  # copy paired_targets.npz plus every sibling asset (mesh/obj/glb/material...)
  cp "$pair" "$run_dir/pair/paired_targets.npz"
  for asset_file in "$(dirname "$pair")"/*; do
    case "$(basename "$asset_file")" in
      paired_targets.npz) ;;
      *) cp "$asset_file" "$run_dir/pair/" ;;
    esac
  done
fi

# ---- R1 物理回放 + 四视图渲染 ----------------------------------------------
mkdir -p "$phys_final"
case "$sample" in
456)
  # 456 chain: plan-only + render from the trusted exec_trace (no GPU physics rerun needed;
  # the trace is the authoritative physics evidence). We render four_views from the trace.
  trusted_phys="$repo/examples/456483158-mobile-grasp/scene_agile/456-physregress.OIEMlx/physics"
  cp "$trusted_phys/verdict.json" "$phys_final/verdict.json"
  "$py" "$R1_RUNNER" "$run_dir/pair" "$phys_final" --render-trace "$trusted_phys/exec_trace.npz"
  cp "$trusted_phys/exec_trace.npz" "$phys_final/exec_trace.npz"
  mkdir -p "$phys_final/exec_report_physics"
  cp "$phys_final/exec_trace.npz" "$phys_final/exec_report_physics/exec_trace.npz"
  ;;
ep4)
  EP4_SOURCE_VIDEO="$video" "$R1_RUNNER" "$run_dir/pair" "$phys_final" "$@" 2>&1 | tee "$run_dir/r1_runner.log"
  ;;
esac
test -s "$phys_final/four_views.mp4"

# ---- source_and_sim (左原片 右 2x2) ---------------------------------------
# The r1_multicontact render (ep4) already composes source_and_sim.mp4 with the
# correct F531-840 range and trace timing; do not recompose with a wrong range.
if [ ! -s "$phys_final/source_and_sim.mp4" ]; then
  "$py" "$repo/scripts/render_source_and_sim.py" --source "$video" \
      --sim "$phys_final/four_views.mp4" --out "$phys_final/source_and_sim.mp4"
fi

# ---- 统一报告 ---------------------------------------------------------------
report_physics="$phys_final/exec_report_physics"
if [ ! -d "$report_physics" ]; then report_physics="$phys_final"; fi
report_args=(--stage0-trace "$run_dir/stage0/stage0_trace.npz"
             --stage0-csv "$run_dir/stage0/render/stage0_frame_errors.csv"
             --pair "$run_dir/pair/paired_targets.npz"
             --physics "$report_physics" --out "$run_dir/report")
if [ -n "${ik:-}" ] && [ -s "$ik" ]; then report_args+=(--ik "$ik"); fi
"$py" "$repo/scripts/unified_trajectory_report.py" "${report_args[@]}"

# ---- manifest ----------------------------------------------------------------
{
  echo '{'
  echo "  \"sample\": \"$sample\","
  echo "  \"source_video\": \"$video\","
  echo "  \"source_video_sha256\": \"$(sha256sum "$video" | cut -d' ' -f1)\","
  echo "  \"r1_runner\": \"$R1_RUNNER\","
  echo "  \"pair\": \"$pair\","
  echo "  \"pair_sha256\": \"$(sha256sum "$pair" | cut -d' ' -f1)\","
  echo "  \"r1_py\": \"$py\","
  echo "  \"git_commit\": \"$(cd "$repo" && git rev-parse HEAD)\","
  echo "  \"stages\": [\"stage0_trace\", \"stage0_render\", \"pair_freeze\", \"r1_physics\", \"four_views\", \"source_and_sim\", \"unified_report\"],"
  echo "  \"report_physics\": \"$report_physics\""
  echo '}'
} | tee "$run_dir/manifest.json"
echo "RUN_OK sample=$sample run_dir=$run_dir"
