#!/usr/bin/env bash
# Direct-VPN December review. Products never overwrite the accepted source data.
set -euo pipefail
out=${1:?Specify a new run directory}
bin=${MAARSY_BIN_DIR:?Specify the native executable directory}
root=${MAARSY_DATA_ROOT:-/mnt/data/juha/maarsy}
mkdir -p "$out/fits" "$out/audit"
"$bin/maarsy_catalogue_audit" --catalogue "$root/2022/12/kep_collect.h5" \
    --eop "${MAARSY_EOP:?}" --inventory-root "$root" \
    --output "$out/audit/catalogue_conventions.h5"
status=0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec --bind-to core \
    -n "${MPI_RANKS:-32}" "$bin/maarsy_geminid_gcrs" --root "$root" \
    --days 20221212 20221213 20221214 20221215 20221216 \
    --output "$out/fits" --calibration "$root/2022/12/phase_calibration.h5" \
    --eop "$MAARSY_EOP" --height-model "${MAARSY_HEIGHT_MODEL:?}" \
    --weather "${MAARSY_WEATHER:?}" --msis-library "${RMSIS21_LIBRARY:?}" \
    --msis-parameters "${RMSIS21_PARAMETERS:?}" --max-starts "${MAX_STARTS:-2}" || status=$?
"$bin/maarsy_geminid_summary" --input "$out/fits" --output "$out/summary"
exit "$status"
