#!/usr/bin/env bash
# Read the shared archive directly; never stage copies of the source data.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
run=${1:?Provide the scientific run directory}
assets=${2:?Provide the shared EOP, height and weather asset directory}
source_root=${3:-/nfs/revontuli/data/juha/maarsy}
test -d "$source_root"
bin="$repo/rust/target/release/maarsy_shower_refit"
msis="$repo/rust/target/msis21"
inputs=("$run"/inventory/*.h5)
common=(--root "$source_root" --inventory "${inputs[@]}" --output "$run/paired_fits")
status=0
"${MPIEXEC:-/usr/bin/mpiexec}" --bind-to none -n "${MPI_RANKS:-128}" "$bin" \
  "${common[@]}" --eop "$assets/eopc04.1962-now" \
  --height-model "$assets/height.h5" --weather "$assets/SW-All.csv" \
  --msis-library "$msis/librmsis21.so" --msis-parameters "$msis/source/msis21.parm" \
  < /dev/null || status=$?
"$bin" "${common[@]}" --audit || status=1
exit "$status"
