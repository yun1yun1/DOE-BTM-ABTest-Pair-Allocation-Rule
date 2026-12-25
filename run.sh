#!/usr/bin/env bash
# Keep the simulations and the reanalysis of archived records separate.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
action=${1:-help}
workers=${2:-4}

# Prefer the reference kernel on compatible Linux x86 CPUs. Respect an explicit choice.
if [[ -z "${OPENBLAS_CORETYPE:-}" && "$action" != "diagnose" && "$(uname -m)" == x86_64 ]] &&
   grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo; then
    export OPENBLAS_CORETYPE=Haswell
fi

if [[ "$action" == "theory" ]]; then
    exec python code/finite_risk.py
elif [[ "$action" == "replay" || "$action" == "diagnose" ]]; then
    if [[ ! -f data/budget.csv ]]; then
        echo 'Requires data/budget.csv from an existing run.' >&2
        exit 1
    fi
    (cd code && python -c 'import large; large.compile_library()')
    if [[ "$action" == "diagnose" ]]; then
        exec python code/exposure.py --workers "$workers" --audit-only
    fi
    python code/exposure.py --workers "$workers"
    python -c 'import sys; sys.path.insert(0, "code"); import figures; figures.exposure()'
    exit 0
elif [[ "$action" == "simulate" ]]; then
    if compgen -G "data/*.csv" >/dev/null; then
        echo 'Found saved surveys. Use analyze or simulate in a fresh directory.' >&2
        exit 1
    fi
    mkdir -p data results
    python code/small.py --blocks 512 --workers "$workers"
    python code/original.py --workers "$workers" original:256 equal:256
    python code/large.py --workers "$workers" factor:256 budget:256 switch:256 surface:256
    python code/analyze.py surface
    python code/large.py --use-built --workers "$workers" verify:256
elif [[ "$action" == "analyze" ]]; then
    for kind in original small factor equal budget switch surface verify; do
        if [[ ! -f "data/$kind.csv" ]]; then
            echo "Missing data/$kind.csv. Supply all eight CSVs or simulate in a clean checkout." >&2
            exit 1
        fi
    done
    (cd code && python -c "import large,original; large.compile_library(); original.compile_original()")
else
    echo 'Usage: bash run.sh {simulate|analyze|replay|diagnose|theory} [workers]' >&2
    exit 1
fi
python code/analyze.py
python code/inference.py
python code/supplement.py
python code/ties.py
python code/validate.py | tee results/validation.txt
python code/finite_risk.py
if [[ "$action" == "simulate" || ! -s results/exposure_blocks.csv ]]; then
    python code/exposure.py --workers "$workers"
fi
python code/check_report.py
python code/figures.py
if [[ "${RENDER_PDF:-0}" == "1" ]]; then
    python code/export_figures.py
fi
