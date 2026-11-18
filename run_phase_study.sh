#!/usr/bin/env bash
# Standalone Rust MPI pipeline. Python is not used for data I/O or calculations.
set -euo pipefail
cd "$(dirname "$0")"
MPIEXEC=${MPIEXEC:-/home/julia/anaconda3/bin/mpiexec}
BIN=${MAARSY_BINARY:-"$PWD/rust/target/release/maarsy-study"}
SUMMARY=${MAARSY_SUMMARY_BINARY:-"$PWD/rust/target/release/maarsy-summarize"}
OUTPUT=${1:?Specify an output directory}
HEIGHT_MODEL=${2:-/home/j/src/meteor/fastenu2h-0.00.095.0.h5}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$MPIEXEC" -n 48 "$BIN" \
    --height-model "$HEIGHT_MODEL" --output "$OUTPUT" --sidecars-only
"$MPIEXEC" -n 48 "$BIN" \
    --height-model "$HEIGHT_MODEL" --output "$OUTPUT" \
    --msis-library "${RMSIS21_LIBRARY:-$PWD/rust/target/msis21/librmsis21.so}" \
    --msis-parameters "${RMSIS21_PARAMETERS:-$PWD/rust/target/msis21/source/msis21.parm}" \
    --weather "${MAARSY_WEATHER:-/home/j/.local/lib/python3.13/site-packages/pymsis/SW-All.csv}"
"$SUMMARY" --input "$OUTPUT" --output "$OUTPUT/summary" \
    --eop "${MAARSY_EOP:-/home/julia/anaconda3/lib/python3.13/site-packages/astropy_iers_data/data/eopc04.1962-now}"
