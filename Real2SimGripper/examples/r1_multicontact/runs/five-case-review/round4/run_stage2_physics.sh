#!/usr/bin/env bash
# Shared Stage 2 physics runner (five samples, one frozen policy).
#
# Usage:
#   run_stage2_physics.sh <pair_dir> <output_dir> [--contact-policy] [--speed S] [extra runner args...]
#
# The frozen shared Stage 2 policy lives in ./shared_stage2_config.json and is passed
# to the R1 continuous runtime as --config. Per-sample geometry (supports, objects,
# mass, base_reference_xy_tolerance_m, ...) stays in the pair's geometry.json: the
# runner reads sample data there and the shared policy numbers from the config.
#
# This script only wires paths; it adds no per-sample special cases. The acceptance
# test runs the same command for every sample.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG="$HERE/shared_stage2_config.json"
REPO="$(cd "$HERE/../../../../.." && pwd)"          # repo root (Real2SimGripper)
RUNNER="$REPO/examples/r1_multicontact/replay_multicontact.py"
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python

PAIR="$1"; shift
OUT="$1"; shift

[[ -f "$PAIR/paired_targets.npz" ]] || { echo "no pair at $PAIR" >&2; exit 2; }
[[ -f "$PAIR/geometry.json" ]] || { echo "no geometry.json at $PAIR" >&2; exit 2; }
[[ -f "$RUNNER" ]] || { echo "missing runtime $RUNNER" >&2; exit 2; }

mkdir -p "$OUT"

exec "$PY" "$RUNNER" "$PAIR" "$OUT" --config "$CONFIG" "$@"
