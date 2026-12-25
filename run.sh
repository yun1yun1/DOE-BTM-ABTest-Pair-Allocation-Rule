#!/usr/bin/env bash
# Run from a fresh directory for a fresh simulation. Reanalysis reads the saved CSVs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
action=${1:-help}
workers=${2:-4}
if [ "$action" = "theory" ]; then
    exec python code/finite_risk.py
elif [ "$action" = "simulate" ]; then
    if compgen -G "data/*.csv" >/dev/null; then
        echo 'Found existing data. Use analyze or simulate in a fresh directory.' >&2
        exit 1
    fi
    mkdir -p data results
    python code/small.py --blocks 512 --workers "$workers"
    python code/original.py --workers "$workers" original:256 equal:256
    python code/large.py --workers "$workers" factor:256 budget:256 switch:256 surface:256
    python code/analyze.py surface
    python code/large.py --use-built --workers "$workers" verify:256
elif [ "$action" = "analyze" ]; then
    for kind in original small factor equal budget switch surface verify; do
        if [ ! -f "data/$kind.csv" ]; then
            echo "Missing data/$kind.csv. Run bash run.sh simulate in a clean checkout or supply all eight CSVs." >&2
            exit 1
        fi
    done
    (cd code && python -c "import large,original; large.compile_library(); original.compile_original()")
else
    echo "Usage: bash run.sh theory  |  bash run.sh analyze  |  bash run.sh simulate 4" >&2
    exit 1
fi
python code/analyze.py
python code/inference.py
python code/ties.py
python code/validate.py | tee results/validation.txt
python code/finite_risk.py
python code/figures.py
if [ "${RENDER_PDF:-0}" = "1" ]; then
    python code/export_figures.py
fi
