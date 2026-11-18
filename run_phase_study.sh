#!/usr/bin/env bash
# Single 48-rank pipeline: persist calibration observables before fitting.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-/home/julia/anaconda3/bin/python}
MPIEXEC=${MPIEXEC:-/home/julia/anaconda3/bin/mpiexec}
OUTPUT=${1:?Specify an output directory}
HEIGHT_MODEL=${2:-/home/j/src/meteor/fastenu2h-0.00.095.0.h5}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$MPIEXEC" -n 48 "$PYTHON" -u phase_calibration_study.py \
    --height-model "$HEIGHT_MODEL" --output "$OUTPUT" --sidecars-only
"$MPIEXEC" -n 48 "$PYTHON" -u phase_calibration_study.py \
    --height-model "$HEIGHT_MODEL" --output "$OUTPUT"
"$PYTHON" -u summarize_phase_calibration.py "$OUTPUT" --output "$OUTPUT/summary"
