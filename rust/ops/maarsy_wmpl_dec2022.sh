#!/usr/bin/env bash
# Reproducible user-systemd stages; immutable source events, atomic HDF5 outputs.
set -euo pipefail
run=/mnt/data/juha/maarsy_phase_study/wmpl_202212_20261119
repo=/home/j/src/meteor_geminid_review
bin=/home/j/src/meteor_phase_study/rust/target/release
members=/mnt/data/juha/maarsy_phase_study/geminid_review_dec2022_20261118/unrestricted_selection_20261119/core/radiant_history.h5
common=(--input "$run" --eop /home/julia/anaconda3/lib/python3.13/site-packages/astropy_iers_data/data/eopc04.1962-now
    --python /home/julia/anaconda3/bin/python --worker "$repo/rust/reference/wmpl_orbit_worker.py"
    --wmpl-root /home/j/src/wmpl_orbit_reference --ephemeris "$run/de430.bsp")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:?bootstrap, validation, nominal or finalize}" in
bootstrap)
    exec mpirun -np "${RANKS:-88}" "$bin/maarsy_wmpl_uncertainty" "${common[@]}" --output "$run/bootstrap128" --draws 128 --priority-list "$members"
    ;;
validation)
    for width in 5 20; do
        mpirun -np "${RANKS:-8}" "$bin/maarsy_wmpl_uncertainty" "${common[@]}" --output "$run/validation_${width}ms" --draws 128 --block-ms "$width" --event-list "$members" --maximum 64 --save-draws
    done
    ;;
nominal)
    exec mpirun -np "${RANKS:-8}" "$bin/maarsy_wmpl_uncertainty" "${common[@]}" --output "$run/nominal_wmpl" --draws 0
    ;;
finalize)
    unit=maarsy-wmpl-bootstrap-priority-202212.service
    while systemctl --user is-active --quiet "$unit"; do sleep 20; done
    test "$(systemctl --user show "$unit" -p Result --value)" = success
    "$bin/maarsy_wmpl_catalogue" --source /mnt/data/juha/maarsy/2022/12/kep_collect.h5 --nominal-fits "$run/fits" --fits "$run/bootstrap128" --output "$run/maarsy_202212_wmpl.h5" --wmpl-root /home/j/src/wmpl_orbit_reference
    "$bin/maarsy_wmpl_extract" --catalogue "$run/maarsy_202212_wmpl.h5" --members "$members" --output "$run/geminid_plot_input.h5"
    ;;
plots)
    while systemctl --user is-active --quiet maarsy-wmpl-finalize-202212.service; do sleep 20; done
    test "$(systemctl --user show maarsy-wmpl-finalize-202212.service -p Result --value)" = success
    while systemctl --user is-active --quiet maarsy-wmpl-validation-202212.service; do sleep 20; done
    test "$(systemctl --user show maarsy-wmpl-validation-202212.service -p Result --value)" = success
    "$bin/maarsy_wmpl_validation" --run "$run"
    cd "$run"
    /home/j/src/wmpl_plotting/meteor/rust/catalogue_figures/target/release/wmpl_month "$run/geminid_plot_input.h5" "$members" /mnt/data/juha/maarsy_phase_study/geminid_review_dec2022_20261118/unrestricted_selection_20261119/gmn_reference.h5 "$run/figures"
    ;;
*) echo 'Unknown stage' >&2; exit 2;;
esac
