#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="$1"
out="$2"
shift 2
if [[ $# -ne 4 ]]; then
    printf 'Expected four increasing dates within one month\n' >&2
    exit 2
fi
mkdir -p "$out"
mpi="${MPIEXEC:-/home/julia/anaconda3/bin/mpiexec}"
"$mpi" -bind-to none -n "${MPI_RANKS:-48}" "$repo/rust/target/release/maarsy-matched-filter" \
    --root "$root" --days "$@" --events-per-day 0 \
    --common-reference --output "$out/raw" > "$out/raw.log" 2>&1
"$mpi" -bind-to none -n 1 "$repo/rust/target/release/maarsy_pointing" \
    --root "$out/raw" --days "$@" --fit-channel-phases \
    --extent-deg 10 --iterations 3 --output "$out/calibration" \
    > "$out/fit.log" 2>&1
key="$(IFS=_; echo "$*")"
"$repo/rust/target/release/maarsy_publish_calibration" \
    --input "$out/calibration/$key/positions.h5" --root "$root"
printf 'Completed four-date calibration: %s\n' "$*"
