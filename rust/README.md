# Native MAARSY Processing

Production workers are standalone Rust executables. Matched filtering,
cross-correlations, interferometry, phase calibration, drag fitting, HDF5 I/O,
and numerical summaries run natively. Python remains a reference implementation
and may launch commands; it is not part of the production processing path.

```sh
cargo test --manifest-path rust/Cargo.toml --features pipeline
cargo build --release --manifest-path rust/Cargo.toml --features pipeline
bash rust/build_msis21.sh
bash run_phase_study.sh /mnt/data/juha/maarsy_phase_study/20261118_rust_mpi
```

The shell driver launches 48 native MPI ranks, saves calibration-day sidecars,
then fits the monthly and Geminid samples and produces a native HDF5 summary.
Set `MPIEXEC`, `MAARSY_BINARY`, `RMSIS21_LIBRARY`, `RMSIS21_PARAMETERS`,
`MAARSY_WEATHER`, and `MAARSY_EOP` to override host paths. Space-weather and
IERS tables are read as inputs, never generated as CSV.

The pinned `jvierine/rmsis` dependency supplies the native MSIS 2.1 interface.
Its separately compiled, unmodified NRL backend is an academic-use dependency;
it calls no Python. Do not silently substitute MSISE-00. The reference's
latitude/longitude reversal is available only as an explicit compatibility
option; production uses the actual station coordinates and records the choice.

## Scientific Scope

- One calendar-selected day per available month and December 12--16 per year.
- Fixed accepted-event membership: monthly catalogue and `do_orbit=True`.
- Every finite-cross-correlation detection pulse, weighted by its linear SNR.
- No event-peak sampling or old imaging-coherence selection.
- Event-held-out validation, with an explicit zenith-centering phase-gradient
  assumption. Coherence alone cannot identify that gradient.
- Full-event epoch and original trajectory pulse mask fixed between fits.
- Native Geminid comparison uses SOFA, IERS C04, shower-evolution terms,
  daily harmonics and event-bootstrap intervals. The calibration uncertainty
  is not included in those conditional sampling intervals.

The drag fitter performs propagation, atmosphere interpolation, the joint
position/pulse-Doppler objective, bounded NLopt multi-start optimisation and
reference local covariance without a Python callback. Original observations
remain read-only. Model choices and code revision are HDF5 metadata.

## Retained Observations

### Geminid Radiant Elevation

`maarsy_geminid_elevation` joins a paired radiant summary, apparent-radiant
geometry, and a legacy `std_kep_collect.h5` by event filename. It plots absolute
Sun-centered longitude and ecliptic latitude against radiant elevation, not
mean-subtracted angles. Legacy angular standard deviations weight robust
quadratic fits; paired event bootstrap intervals are conditional on the phase
calibration and trajectory model. They are not new propagated fit errors.

`rust/phase_figures/make_geminid_elevation_sweep.py` only orchestrates the native
analyzer and Rustplotlib renderer. Its disjoint uncertainty ranges use
`max(sigma_longitude, sigma_latitude)` in degrees: below 0.25, 0.25--0.5,
0.5--1, 1--2, and at least 2. The same 20--50 degree elevation interval is
used to compare fitted changes. Native HDF5 outputs retain membership masks,
missing/invalid uncertainty flags, fit coefficients, and confidence intervals.

### Monthly-Calibrated Interferometry

```sh
mpiexec -n 48 rust/target/release/maarsy_monthly_interferometry \
  --root /mnt/data/juha/maarsy --months 202212 \
  --output /path/to/new/imaging_run
```

This imaging entry point selects `YYYY/MM/phase_calibration.h5` from the
event's UTC month. Use `--calibration-root` when the calibrations and event
measurements are stored separately. Missing, rejected, wrong-month, or
incompatible channel calibrations cause an error, with no fallback to the
fixed table or another month. The monthly correction is applied exactly once
on top of the reference phases during interferometry; matched-filter raw
cross-correlations remain unchanged. Native MPI outputs retain calibrated
directions, pulse times, ranges, SNR, and calibration coefficients/path/SHA-256.
These are imaging products, not new trajectory fits. Comparison/calibration
study commands retain their explicitly supplied reference/trial phases.

Daily `sidecars/*_cross_phases.h5` files preserve raw complex correlations,
wrapped phases, per-baseline validity, linear per-pulse SNR, event IDs/epochs,
source row/pulse indices, old imaging/trajectory masks, antenna geometry,
reference phases and available background/standard-deviation estimates.
Writers use compression and atomic renames. Completed days are resumable.

`maarsy-inspect` verifies sidecars in Rust and can compare with an earlier HDF5
reference. `maarsy-atmosphere` checks a native rmsis profile against a retained
reference profile. Native unit tests exercise phase recovery, FFT/sign
conventions and trajectory kernels. Legacy Python tests are retained solely
as independent numerical references, not production entry points.
