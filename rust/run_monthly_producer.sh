#!/usr/bin/env bash
# Archive-local raw processing. Finished months are pulled by the second host.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$1"
out="$2"
mkdir -p "$out/raw"
bin="$PWD/rust/target/release"
"$bin/maarsy_monthly_plan" --root "$root" --output "$out/monthly_plan.h5" > "$out/monthly.jobs"
while read -r -a row; do
    month="${row[0]}"
    [[ -e "$out/raw/$month.ready" ]] && continue
    if "${MPIEXEC:-mpiexec}" -bind-to none -n "${MPI_RANKS:-48}" "$bin/maarsy-matched-filter" \
        --root "$root" --days "${row[@]:1}" --events-per-day 0 --common-reference \
        --output "$out/raw" > "$out/$month.raw.log" 2>&1; then
        touch "$out/raw/$month.ready"
    else
        printf 'Failed raw month: %s\n' "$month" >&2
        touch "$out/raw/$month.failed"
    fi
done < "$out/monthly.jobs"
touch "$out/producer.finished"
