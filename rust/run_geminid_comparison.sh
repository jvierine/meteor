#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="$1"
assets="$out/assets"
status=0
"${MPIEXEC:-mpiexec}" --bind-to none -n "${MPI_RANKS:-96}" rust/target/release/maarsy_geminid_gcrs \
    --root "$out/data" --days 20221212 20221213 20221214 20221215 20221216 \
    --max-events "${MAX_EVENTS:-0}" --max-starts "${MAX_STARTS:-4}" --output "$out/fits" \
    --calibration "$assets/phase_calibration.h5" --eop "$assets/eopc04.1962-now" \
    --height-model "$assets/height.h5" --weather "$assets/SW-All.csv" \
    --msis-library "${RMSIS21_LIBRARY:?Set RMSIS21_LIBRARY}" \
    --msis-parameters "${RMSIS21_PARAMETERS:?Set RMSIS21_PARAMETERS}" || status=$?
rust/target/release/maarsy_geminid_summary --input "$out/fits" --output "$out/summary"
exit "$status"
