#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sources=${R1_EXTERNAL_DIR:-$here/../../../third_party}
backend=${1:?Usage: run_hoi.sh agile|4dhof-init|4dhof|4dhof-bundle [backend arguments]}
shift
case "$backend" in
    agile)
        export AGILE_ROOT=${AGILE_ROOT:-$sources/AGILE}
        export AGILE_CALLER_DIR="$PWD"
        test -f "$AGILE_ROOT/optimization/pipelines/trainer.py" || { echo "Set AGILE_ROOT or fetch AGILE" >&2; exit 2; }
        cd "$AGILE_ROOT"
        exec "${AGILE_PYTHON:-python}" "$here/run_agile_window.py" "$@"
        ;;
    4dhof|4dhof-init|4dhof-bundle)
        hof_root=${HOF_ROOT:-$sources/4D-HOF}
        test -f "$hof_root/infer_ho3d.py" || { echo "Set HOF_ROOT or fetch 4D-HOF" >&2; exit 2; }
        export PYTHONPATH="$hof_root${PYTHONPATH:+:$PYTHONPATH}"
        case "$backend" in
            4dhof) entry="$hof_root/infer_ho3d.py" ;;
            4dhof-init) entry="$here/export_4dhof_init.py" ;;
            4dhof-bundle)
                export AGILE_ROOT=${AGILE_ROOT:-$sources/AGILE}
                test -f "$AGILE_ROOT/optimization/data/result_bundle.py" || {
                    echo "Set AGILE_ROOT or fetch AGILE for the portable result packer" >&2
                    exit 2
                }
                entry="$here/export_4dhof_bundle.py"
                ;;
        esac
        # Keep relative caller paths relative to the caller, including --output-dir.
        exec "${HOF_PYTHON:-python}" "$entry" "$@"
        ;;
    *) echo "Unknown HOI backend: $backend" >&2; exit 2 ;;
esac
