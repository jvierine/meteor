# MAARSY November/December catalogue

One row per accepted meteor event, with 417,621 rows across the 16 available
November/December catalogues from 2016--2024. No November/December catalogue
is available for 2021. No additional shower, speed or uncertainty cut is made.

Completed delivery on Revontuli:
`/mnt/data/juha/maarsy_phase_study/wmpl_ecef_novdec_20261119/retry_v3/maarsy_catalogue_novdec_2016_2024.h5`.
All 417,621 rows passed the structural/state/covariance audit. There are
417,584 exact legacy matches and 37 events absent from the older export.
All 37,135 existing WMPL quality flags are retained.

The HDF5 file contains the existing catalogue columns sent to Daniel Kastinen
and the new detection-reference ECEF and WMPL products. These are separate
definitions, not replacements for one another.

## Original Catalogue

Daniel received the link to Zenodo record 17139689 on 14 January 2026.
The exact published file is `maarsy_dataset.h5` (276,699,085 bytes), with
MD5 `7af722742d6a312158dc260e8dcfddd2` and verified local/server SHA-256
`28e682a1f1db4211fbf7bc01962e5f4d1517d11604b9d673236fac2f7e5fd294`.

All five original columns are preserved in `legacy_catalogue/`, aligned to
the new root `event_id` by exact event filename:

- `event_id`: unchanged original event paths.
- `kepler`: `[a, e, i, omega, Omega, nu]`; AU and degrees; `nu` is true anomaly.
- `kepler_std`: unchanged original marginal standard deviations.
- `kepler_epoch_unix_second`: unchanged original orbital epoch, Unix UTC.
- `mass_to_area_kg_per_m2`: unchanged original value and original field name.

The four numerical field names also appear as root hard-link aliases. The
root `event_id` contains the normalized filename; `legacy_event_id` preserves
the original full path. `legacy_catalogue_present` identifies matching old
records. Old records absent from the expanded current population are represented
by NaN numerical values, an empty legacy path, and `legacy_catalogue/source_row`
equal to -1. They are not dropped from the new population.

The old size-parameter exporter wrote `rho_m*r` under its mass-to-area label.
The separate new `mass_to_area_kg_m2` is spherical `m/A = (4/3)*rho_m*r` from
the current archived fit; it need not be an exact rescaling of an older fit
revision. Neither field is a direct mass estimate.

## Detection State

- `position_ecef_m`: `[x,y,z]`, metres, shape `(N,3)`.
- `velocity_ecef_m_s`: `[vx,vy,vz]`, m/s, shape `(N,3)`.
- `state_ecef`: `[x,y,z,vx,vy,vz]`, shape `(N,6)`.
- `state_covariance_ecef`: full `(N,6,6)` covariance, including cross terms.
- `position_covariance_ecef_m2`: `(N,3,3)` position block.
- `velocity_covariance_ecef_m2_s2`: `(N,3,3)` velocity block.
- `position_velocity_covariance_ecef_m2_s`: `(N,3,3)` Cov(position,velocity).

These are Earth-fixed states at `wmpl_state_epoch_unix`, identical to
`wmpl_detection_time_unix`. They use the archived near-detection fit-reference
state, with the short subsecond reference offset accepted by the user.
`wmpl_first_fitted_pulse_time_unix` separately records the first fitted pulse.
There is no above-atmosphere extrapolation or 0.01-AU backward propagation.
Earth rotation is not added to the stored ECEF velocity.

## WMPL Products

- `wmpl_kep`: `[a, e, i, omega, Omega, M]`, AU/degrees, shape `(N,6)`.
  Here `M` is **mean anomaly**, unlike the old `kepler` array's true anomaly.
- `wmpl_orbit_epoch_unix`: the detection-reference orbit epoch.
- `wmpl_v_ground`: Earth-fixed speed at that epoch, m/s.
- `wmpl_vg`: WMPL geocentric speed, m/s, with its gravity/rotation treatment.
- `wmpl_ra`, `wmpl_dec`: geocentric J2000 radiant, degrees.
- `wmpl_sun_centered_ecliptic_long`: radiant minus Sun longitude, degrees,
  wrapped to `[-180,180)` with the Sun evaluated at the detection epoch.
- `wmpl_sun_centered_ecliptic_lat`: geocentric ecliptic latitude, degrees.
- `wmpl_solar_longitude_deg`: detection-epoch solar longitude, degrees.
- `wmpl_q`, `wmpl_inv_a`: perihelion distance (AU) and inverse a (AU^-1).
- `wmpl_apparent_radiant_elevation_deg`: ground-relative radiant elevation
  above the MAARSY station's geodetic horizon.

All scalar speed, radiant and orbital fields have corresponding `_sigma` and
`_quantiles_025_50_975` datasets. The Keplerian array has `wmpl_kep_sigma`,
`wmpl_kep_cov` and `wmpl_kep_quantiles_025_50_975`.
`wmpl_parameters`, `wmpl_parameter_sigma`, `wmpl_parameter_covariance`, and
`wmpl_parameter_quantiles_025_50_975` contain the full 16-parameter output,
with ordering in the root `parameter_order` attribute. Covariance units are
products of the corresponding component units.

Uncertainties use 512 correlated Gaussian draws from the full archived state
covariance, not diagonal-only sampling or standard errors of the Monte Carlo
mean. They are conditional on that covariance and fixed calibration/model;
they do not add unmeasured calibration, clock or model systematics. Unknown
timestamp uncertainty is NaN. Undefined orbital quantities are NaN, not zero.
Finite-draw counts, empirical radiant angular radii, orbital-regime fractions,
source flags and WMPL flags are retained. A flag is diagnostic, not a new cut.

## Additional Fields

The file also retains source event paths, monthly catalogue paths, source-row
indices, source modification times, fit version, the ENU fit parameters and
covariance, the joint 7D ECEF-plus-mass-to-area covariance, detection and
reference heights/zenith angles, station position and ENU-to-ECEF rotation.
Root attributes define units, frame/epoch conventions, quality flags and
provenance. No calibration/steering correction is applied; the separate memo
discusses the radiant-variation investigation.

The generated `.keys.txt` beside the HDF5 lists every dataset and its shape.
