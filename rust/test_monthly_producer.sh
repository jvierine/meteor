#!/usr/bin/env bash
# Regression: MPI must not drain the while-loop's remaining job records.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
mkdir -p "$temp/bin" "$temp/archive"
printf '%s\n' '#!/usr/bin/env bash' \
    'printf "%s\n" "201601 20160104" "201602 20160204" "201603 20160304"' \
    > "$temp/bin/maarsy_monthly_plan"
printf '%s\n' '#!/usr/bin/env bash' 'cat > /dev/null' > "$temp/mpi"
chmod +x "$temp/bin/maarsy_monthly_plan" "$temp/mpi"
MAARSY_BIN_DIR="$temp/bin" MPIEXEC="$temp/mpi" \
    bash "$repo/rust/run_monthly_producer.sh" "$temp/archive" "$temp/results"
for month in 201601 201602 201603; do
    test -f "$temp/results/raw/$month.ready"
done
test -f "$temp/results/producer.finished"
printf 'PASS: all three months ran despite an MPI launcher that consumes stdin\n'
