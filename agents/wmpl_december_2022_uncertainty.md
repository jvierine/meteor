# December 2022 WMPL uncertainty run — detached 19 November 2026

The user explicitly asked to leave the complete analysis running after closing
the session. Direct VPN SSH only, no tunnels or cron. `loginctl show-user j -p
Linger` was verified as `yes`. All heavy computation and rendering stay on
Revontuli, not the laptop or juha.no.

## Live run and outputs

Run root: `/mnt/data/juha/maarsy_phase_study/wmpl_202212_20261119`.

User services:

- `maarsy-wmpl-bootstrap-priority-202212`: 88 Rust MPI ranks, quota 8800%,
  40 GB memory limit. Processes the frozen 980 Geminids first, then all other
  accepted December detections. All December 12 events remain included.
- `maarsy-wmpl-validation-202212`: 8 ranks; 64 frozen Geminids, 128 resampled
  nonlinear fits each at residual-block widths 5 and 20 ms, compared later
  with the 10 ms main run.
- `maarsy-wmpl-finalize-202212`: waits for successful main completion, writes
  `maarsy_202212_wmpl.h5` and `geminid_plot_input.h5`. Refuses incomplete
  catalogues instead of silently dropping failures.
- `maarsy-wmpl-plots-202212`: detached native builds, waits for successful
  finalizer and validation, writes `wmpl_block_validation.h5` and the
  Rustplotlib figures/statistics in `figures/`.

Expected plots: `wmpl_uncertainty_diurnal.pdf/png/svg` and
`wmpl_parameter_uncertainty.pdf/png/svg`, with native 11 pt type. The first
contains continuous solid green elevation lines on right axes, direct hourly
radiant medians, retained event counts and elevation coverage. Its selected
sample is frozen to the existing 980-event original-phase moving selection.
The hourly radiant comparison removes only the externally tabulated GMN
solar-longitude drift and restores the reference value at 262 degrees; no
harmonic or robust trend is fitted. The second plot uses logarithmic errors
and includes all positive finite uncertainties, without a percentile crop.

Inspect service journals and the actual completed figures before adding
scientific conclusions or figures to the memo. No unattended Overleaf push
of unreviewed figures is configured.

## Completed and verified before detachment

- All **26,766** unique catalogue-accepted December sources were re-imaged
  with the published December phases and fitted by the calibrated native
  trajectory chain, with **26,766 converged**, no read/fit failures. No shower,
  radiant or speed cut precedes this monthly stage. This is not recovery of
  detections previously rejected upstream of the accepted source catalogue.
- A 64-event whole-month benchmark completed **1,024** nonlinear bootstrap
  refits and WMPL conversions with no failures; two had few time blocks under
  the first quality diagnostic. Effective occupied SNR-weighted block counts
  now replace elapsed-time counts in final flags.
- Circular wrap and undefined hyperbolic mean-anomaly tests pass. Native
  HDF5 catalogue assembly was exercised on the 64-event benchmark, preserving
  all original 26,766 rows, marking absent processing explicitly.
- The earlier chronological bootstrap unit was stopped only to reprioritize
  the Geminids. Its already complete event files are reused, with draw-count
  and block-width checks. Seeds depend on event/settings, not rank/order.

## Scientific interpretation and format

The old fit covariance is not a faithful inverse Hessian of the actual SNR-
weighted objective with the range-gate penalty. It is retained for comparison
and **not** used directly as the requested error estimate. Four-component
residual vectors (ENU positions, wrapped Doppler phase) are multiplied by
shared random signs over time blocks, then refitted with the exact original
nonlinear objective, original SNR weights and masks. This preserves observed
heteroscedasticity and cross-component/short-time correlation conditionally.

Every nominal and resampled physical ground-relative state is passed to
**unmodified WMPL `calcOrbit`**. Only that secondary adapter uses Python in
base conda; Rust owns MPI, all radar processing, all HDF5 and ensemble stats.
WMPL upstream commit: `2d51ef30a6efc34c1af873efc900252732dc2fd5`.
WMPL's eager unrelated package imports are bypassed, not its scientific code.
Earth rotation is requested exactly once. DE430 is present in the run root.

These are conditional statistical uncertainties, not validated total errors:
the receiver calibration, chosen interferometer alias, detection mask, clock,
range and atmosphere models remain fixed. A coherent wrong alias can have
small statistical errors. Block-width sensitivity is not an absolute coverage
validation. Do not claim the sidelobe issue is solved by an uncertainty cut.

Final catalogue preserves the original source row order and columns and adds
`wmpl_kep` [a AU, e, i deg, argument of perihelion deg, node deg, M deg],
`wmpl_kep_sigma`, `wmpl_kep_cov`, `wmpl_vg` [m/s], `wmpl_sigma_vg`,
`wmpl_detect_t0` [Unix UTC seconds at voltage/fit reference epoch], first/last
used pulse UTC separately, `wmpl_sun_long` [radiant minus Sun longitude at
that detection epoch], `wmpl_sun_sigma_long`, `wmpl_beta`, `wmpl_sigma_beta`,
absolute radiant longitude/RA/Dec, Sun longitude, q, 1/a, ground speed,
apparent radiant elevation, full covariance/empirical percentiles, tangent
radiant covariance/ellipse, empirical 68/95% angular radii, valid draw counts
and quality flags. Undefined elliptic mean anomaly is NaN for hyperbolic draws.
Angles are unwrapped around the nominal state for moments/quantiles. Sigma is
the ensemble standard deviation, never divided by sqrt(number of draws).

The final file is a monthly working catalogue, not a Zenodo publication.
The eventual Zenodo release remains one updated catalogue file as requested.

## First completed 980-event check (full-month job still running)

The selected sample completed 128 draws per event. Its exact 980-row small
preview sidecar was extracted and both Rustplotlib figures rendered
successfully on Revontuli. The diurnal PNG was copied locally and visually
inspected: solid continuous green elevation lines, readable type, separate
bands/right scales, retained-count and elevation-coverage panels. The 11 kB
GMN reference HDF5, previously only local at the expected path, was copied
to the corresponding remote run path before the successful render.

Counts [all, flags=0, flags=0 and r68<0.5 deg, flags=0 and r68<0.25 deg]:
980, 685, 196, 74. Median conditional sigma_beta = 0.517312 deg;
sigma_Vg = 0.405386 km/s. Only **seven** hourly bins have at least five events
under every cut. On these common bins, longitude/beta spans are
[1.814458,0.679290], [1.576226,0.463450], [0.974854,0.283951],
[0.979288,0.302400] degrees. Do not describe the strict-cut seven-hour result
as removal of a full 24-hour diurnal variation; most events are removed.

Both block-length validation stages completed 8,192 refits and WMPL
conversions each without failures. Across the 64 validation Geminids,
median sigma_beta ratios relative to 10 ms are 0.91535 at 5 ms and 0.94678
at 20 ms. This is a sensitivity result, not demonstrated absolute coverage.

Reproduction stages are in `rust/ops/maarsy_wmpl_dec2022.sh`. Source was committed
and pushed to GitHub main before deployment; the clean remote checkout is
`/home/j/src/meteor_geminid_review`. Independent figure build checkout:
`/home/j/src/wmpl_plotting/meteor`, with committed Rustplotlib
`96e8aaafce8607f8aa506cd59089255a904fc499` beside it. Unrelated dirty work in
the shared laptop repository was preserved.
