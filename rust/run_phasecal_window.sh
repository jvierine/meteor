#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
root="$1"
out="$2"
first="$3"
last="$4"
key="${first}_${last}"
mkdir -p "$out/$key"
mpi="${MPIEXEC:-/home/julia/anaconda3/bin/mpiexec}"
"$mpi" -bind-to none -n 8 "$repo/rust/target/release/maarsy-matched-filter" \
  --root "$root" --days "$first" "$last" --events-per-day 400 \
  --common-reference --output "$out/$key/raw" > "$out/$key/raw.log" 2>&1
"$mpi" -bind-to none -n 1 "$repo/rust/target/release/maarsy_pointing" \
  --root "$out/$key/raw" --days "$first" "$last" --fit-channel-phases \
  --extent-deg 10 --iterations 3 --output "$out/$key/calibration" \
  > "$out/$key/fit.log" 2>&1
printf 'Completed %s\n' "$key"
