# Python MAARSY orbits with WMPL

`wmpl_orbit_det.py` reads the `msis_xhat`, `msis_cov` and `t0` datasets
produced by `msis_trajectory.py`. It computes orbits with unmodified WMPL and
writes derived HDF5 files. `orbit_det.py` now runs this same program.
The previous REBOUND program is retained as `orbit_det_rebound.py`.

Run with base conda Python. Install WMPL's Python dependencies and provide its
source tree (or an installed package) and a DE430 ephemeris:

```sh
conda run -n base python wmpl_orbit_det.py \
    -f /data/fits/20221214_132215516_event.ud3.h5 \
    --wmpl-root /path/to/WesternMeteorPyLib \
    --ephemeris /path/to/de430.bsp \
    -o /data/wmpl
```

For a directory, replace `-f FILE` with `-d DIRECTORY`, or use the existing
`-c config.ini` with `[radar] data_path`. A directory run also writes
`catalogue.h5` in the output directory. Override its location with
`--catalogue /data/maarsy_wmpl.h5`. Source events remain read-only.
The default output directory is `wmpl` below the input directory.

There is no Rust processing or REBOUND dependency in this route. NumPy,
h5py and WMPL handle the normal orbit stage. `mpirun` is supported through
Python's `mpi4py`; serial runs do not require it. The optional atmospheric
step additionally uses the existing Python MSIS fitter and its dependencies.
`WMPL_ROOT` and `WMPL_EPHEMERIS` can supply the corresponding arguments.
For existing batch commands using only `-c`, the `[radar]` section may also
specify `wmpl_root` and `wmpl_ephemeris`. An adjacent WMPL checkout and the
existing `daniel/de430.bsp` are recognized when explicit paths are absent.

## Parameters and uncertainties

The default state is the fitted initial physical ENU position and
ground-relative velocity at `t0`. WMPL receives that epoch as Julian date UTC
and applies Earth's rotation correction once. The epoch is the event's
voltage/fit reference, with no Hill-sphere lookback. The station height is
the existing MAARSY value, 1 m in WGS84 ellipsoidal coordinates.

Important datasets:

- `wmpl_kep`: `[a, e, i, argument_of_perihelion, ascending_node, M]`,
  with `a` in AU and angles in degrees, following WMPL's J2000 conventions.
- `wmpl_vg`, `wmpl_sigma_vg`: geocentric speed and uncertainty in m/s.
- `wmpl_detect_t0`, `wmpl_orbit_t0`: Unix UTC seconds; equal for the default
  detection-state calculation.
- `wmpl_sun_long`, `wmpl_sun_sigma_long`: geocentric ecliptic radiant
  longitude minus the Sun's longitude at the orbit reference epoch, in degrees.
- `wmpl_beta`, `wmpl_sigma_beta`: geocentric ecliptic radiant latitude.
- `wmpl_ra`, `wmpl_dec`, `wmpl_solar_longitude`, `wmpl_q`, `wmpl_inv_a`,
  `wmpl_v_ground`, and their uncertainties.
- `wmpl_parameter_cov`, `wmpl_parameter_quantiles_025_50_975`,
  `wmpl_kep_cov`, `wmpl_radiant_tangent_cov_deg2` and
  `wmpl_radiant_radius_68_95_deg`: correlations, empirical intervals and
  angular error radii. Parameter order and units are HDF5 attributes.

Uncertainties use 256 Gaussian draws from the **supplied** fit covariance,
retaining correlations. Change this with `--orbit-mc-samples` (minimum 32).
They propagate that covariance; they do not rerun the trajectory fit or
replace the block-bootstrap analysis. Calibration, alias, clock and model
systematics are not included. Samples use reproducible per-event seeds.
Use `--save-samples` to retain the ensemble in each event's HDF5 sidecar.

Angles are unwrapped before covariance calculation. Undefined elliptic mean
anomaly stays NaN for hyperbolic orbits. Failed draws stay missing; valid counts
are stored, with a flag if fewer than 90% yield an unbound geocentric radiant.
Bad input covariance is rejected rather than regularized into a new estimate.

The combined catalogue keeps one row per requested input, including skipped
and failed events, with explicit status and missing values. Event products use
`wmpl_*` names; downstream code should consume these directly. The old
`collect_keps.py` reads legacy `kepler` and Hill-boundary products and is not
the collector for this route. This program's combined HDF5 is the WMPL collector.

## Optional above-atmosphere state

`--above-atmosphere` additionally runs the existing Python MSIS reverse-drag
model and writes `wmpl_above_atmos_*` parameters. Its nominal trajectory
determines the entry epoch near the model's 140 km ENU-up target; every draw
is propagated to that same epoch, retaining drag-parameter covariance.
The atmospheric profile used is retained in the event sidecar.

`wmpl_detect_t0` remains the original detection/fit epoch. The separate
`wmpl_above_atmos_orbit_t0` is the earlier atmospheric state epoch, and its
solar-relative radiant uses the Sun at that epoch. This is a reverse-drag
estimate, not an ablation correction or a propagated Hill-boundary state.

Existing MSIS fits must be rerun to benefit from the corrected latitude/
longitude ordering; changing the orbit converter does not refit their data.

## Verification

```sh
WMPL_ROOT=/path/to/WesternMeteorPyLib \
WMPL_EPHEMERIS=/path/to/de430.bsp \
conda run -n base python -m unittest discover -s tests \
    -p test_wmpl_orbit_det.py -v
```
