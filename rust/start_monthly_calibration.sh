#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="$1"
mkdir -p "$out/calibration" "$out/published"
history="$out/previous_errors_$(date -u +%Y%m%dT%H%M%SZ)"
shopt -s nullglob
for error in "$out/calibration/"*.error.txt; do
    mkdir -p "$history"
    name="$(basename "$error")"
    month="${name:0:6}"
    mv "$error" "$history/"
    if [[ ! -f "$out/published/${month:0:4}/${month:4:2}/phase_calibration.h5" && -f "$out/published/$month.returned" ]]; then
        mv "$out/published/$month.returned" "$history/"
    fi
done
until [[ -f "$out/monthly_plan.h5" ]]; do sleep 5; done
exec "${MPIEXEC:-mpiexec}" --bind-to none -n "${MPI_RANKS:-128}" \
    rust/target/release/maarsy_pointing --root "$out/raw" --output "$out/calibration" \
    --job-manifest "$out/monthly_plan.h5" --wait-for-input \
    --publish-calibration-root "$out/published" --fit-channel-phases --extent-deg 10 --iterations 3
