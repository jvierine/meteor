#!/usr/bin/env bash
# Run only after the source manifest has finished transferring and the pilot passes.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
run=${1:?Provide the scientific run directory}
assets=${2:?Provide the shared EOP, height and weather asset directory}
bin="$repo/rust/target/release/maarsy_shower_refit"
msis="$repo/rust/target/msis21"
inputs=("$run"/inventory/*.h5)
common=(--root "$run/source" --inventory "${inputs[@]}" --output "$run/paired_fits")
status=0
"${MPIEXEC:-/usr/bin/mpiexec}" --bind-to none -n "${MPI_RANKS:-128}" "$bin" \
  "${common[@]}" --eop "$assets/eopc04.1962-now" \
  --height-model "$assets/height.h5" --weather "$assets/SW-All.csv" \
  --msis-library "$msis/librmsis21.so" --msis-parameters "$msis/source/msis21.parm" \
  < /dev/null || status=$?
"$bin" "${common[@]}" --audit || status=1
exit "$status"
