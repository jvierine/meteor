#!/usr/bin/env bash
# Pull compact derived HDF5, not voltages or source code; return monthly calibrations.
set -euo pipefail
source_host="$1"
remote="$2"
local_root="$3"
archive="$4"
mkdir -p "$local_root/raw" "$local_root/published"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
until rsync -a -e "ssh ${ssh_opts[*]}" "$source_host:$remote/monthly_plan.h5" "$local_root/"; do sleep 20; done
rsync -a -e "ssh ${ssh_opts[*]}" "$source_host:$remote/monthly.jobs" "$local_root/"
while :; do
    ready="$(ssh "${ssh_opts[@]}" "$source_host" "find '$remote/raw' -maxdepth 1 -name '*.ready' -printf '%f\\n'")"
    failed="$(ssh "${ssh_opts[@]}" "$source_host" "find '$remote/raw' -maxdepth 1 -name '*.failed' -printf '%f\\n'")"
    pending=0
    while read -r -a row; do
        month="${row[0]}"; year="${month:0:4}"; mm="${month:4:2}"
        [[ -e "$local_root/published/$month.returned" ]] && continue
        if [[ ! -e "$local_root/raw/$month.ready" && ! -e "$local_root/raw/$month.failed" ]]; then
            if grep -qx "$month.ready" <<< "$ready"; then
                mkdir -p "$local_root/raw/$year/$mm"
                rsync -a --delay-updates -e "ssh ${ssh_opts[*]}" "$source_host:$remote/raw/$year/$mm/" "$local_root/raw/$year/$mm/"
                touch "$local_root/raw/$month.ready"
            elif grep -qx "$month.failed" <<< "$failed"; then
                touch "$local_root/raw/$month.failed"
            fi
        fi
        folder="$local_root/published/$year/$mm"
        key="$(IFS=_; echo "${row[*]:1}")"
        if [[ -e "$local_root/calibration/$key.error.txt" || -e "$local_root/raw/$month.failed" ]]; then
            printf 'Month %s failed; calibration not published\n' "$month" >&2
            touch "$local_root/published/$month.returned"
            continue
        fi
        if [[ -f "$folder/phase_calibration.h5" ]]; then
            rsync -a --ignore-existing -e "ssh ${ssh_opts[*]}" "$folder/" "$source_host:$archive/$year/$mm/"
            touch "$local_root/published/$month.returned"
        else
            pending=$((pending+1))
        fi
    done < "$local_root/monthly.jobs"
    [[ "$pending" -eq 0 ]] && break
    sleep 30
done
