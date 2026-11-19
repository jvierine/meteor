#!/bin/bash
set -euo pipefail
mode=${1:?pilot or full}
output=${2:?output directory}
repo=$(cd "$(dirname "$0")/../.." && pwd)
export PATH=/home/julia/anaconda3/bin:/usr/bin:/bin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
unset DISPLAY
extra=()
case "$mode" in
  pilot) ranks=4; extra=(--maximum 16 --chunk-size 4 --adapter-check) ;;
  full) ranks=48 ;;
  *) printf 'Expected pilot or full\n' >&2; exit 2 ;;
esac
exec /home/julia/anaconda3/bin/mpiexec -bind-to none -n "$ranks" \
  "$repo/rust/target/release/maarsy_wmpl_ecef_catalogue" \
  --input /home/j/src/meteor/data/neutral_density/maarsy_ecef_dataset.h5 \
  --output "$output" \
  --python /home/julia/anaconda3/bin/python \
  --worker "$repo/rust/reference/wmpl_orbit_worker.py" \
  --wmpl-root /home/j/src/wmpl_orbit_reference \
  --ephemeris /mnt/data/juha/maarsy_phase_study/wmpl_202212_20261119/de430.bsp \
  --draws 512 --months 11,12 "${extra[@]}" </dev/null
