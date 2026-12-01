#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "$here/../../../../pipeline/agent2/hoi/run_hoi.sh" "$@"
