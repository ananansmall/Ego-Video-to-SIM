#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$root"
export R1_RUN_ROOT=${R1_RUN_ROOT:-"$root/outputs/regression"}
source pipeline/portable_env.sh
python=${R1_PY:-"$HOME/miniconda3/envs/embodiedgen/bin/python"}
suite=(pipeline/validate_mobile_suite.py "${R1_SUITE_MANIFEST:-configs/mobile/mobile_suite.json}")
phase=${1:-both}

replay=()
case "$phase" in
    -h|--help)
        printf 'Usage: bash pipeline/run_mobile_suite.sh [check|both|preflight|physics] [jobs]\n'
        printf 'Default: 1 worker. Set R1_SUITE_MANIFEST to use a different frozen-input manifest.\n'
        exit 0
        ;;
    check)
        exec "${R1_PY:-python3}" "${suite[@]}" --check-inputs
        ;;
    both|preflight) ;;
    physics) replay=(--regression-replay) ;;
    *)
        printf 'Unknown phase: %s. Use check, both, preflight or physics.\n' "$phase" >&2
        exit 2
        ;;
esac

jobs=${2:-1}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ || $# -gt 2 ]]; then
    printf 'Provide a positive number of workers.\n' >&2
    exit 2
fi
run_root=${R1_RUN_ROOT:-"$root/outputs"}
mkdir -p -- "$run_root"
out=$(mktemp -d -- "$run_root/five.XXXXXXXX")
export PINK_PYTHON=${PINK_PYTHON:-"$HOME/miniconda3/envs/retargeting/bin/python"}
printf 'Run output: %s\n' "$out"
exec "$python" "${suite[@]}" --phase "$phase" --out "$out" --jobs "$jobs" "${replay[@]}"
