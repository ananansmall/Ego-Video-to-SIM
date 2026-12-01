#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data="$repo/inputs/tabletop/7/frozen"
python="${PYTHON:-python3}"
if [[ ! -f "$data/package/paired_targets.npz" || ! -f "$data/ik_plan.npz" ]]; then
  echo "Missing frozen 7 inputs at $data; see examples/tabletop/7/README.md" >&2
  exit 2
fi
export PYTHONPATH="$repo/pipeline/shared:$repo/scripts/compat${PYTHONPATH:+:$PYTHONPATH}"
"$python" "$here/replay_frozen.py" "$data/package" "$here/portable-rerun" --plan "$data/ik_plan.npz"
