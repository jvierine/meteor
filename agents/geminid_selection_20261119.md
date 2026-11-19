# Current Geminid selection — supersedes fixed-window and archived-state cuts

The user identified that a moving window applied only after the old fixed
RA/Dec admission cannot recover previously omitted events. A second mismatch
was selecting on archived initial states while plotting re-imaged radiants.
Both paths have now been replaced for the December 5–16 comparison.

## Actual run and boundaries

- Production built from clean Git on Revontuli; working-tree changes in
  `study/alias.rs`, `study/fitting.rs` and `maarsy_geminid_gcrs.rs` belong to
  another chat and were not used or committed by this work.
- `maarsy_geminid_moving` considers every catalogue-accepted source on the 12
  dates, without an angular or speed admission cut. Original-phase imaging
  and GCRS fitting precede membership. Existing scientifically identical full
  fits are reused explicitly; their old membership flags are recalculated.
- Source catalogue root: `/mnt/data/juha/maarsy`; sources remain read-only.
- Results: `/mnt/data/juha/maarsy_phase_study/geminid_review_dec2022_20261118/unrestricted_selection_20261119`.
- Full run: 14,609 considered; 1,492 complete fits reused; 13,116 newly fitted;
  one Earth-bound fitted state cannot yield a geocentric incoming asymptote
  (`20221208_135142932_event.ud3.h5.error.txt`). No date was held out.
- Run used 48 Rust MPI ranks in a user systemd unit, CPUQuota=4800%, 24 GB
  memory limit; actual 2 min 24 s wall, 1 h 54 min aggregate CPU, 3 GB peak.
- Broad moving context is selected AFTER original-phase fitting: 15-degree
  spherical cone about interpolated GMN SCE radiant at detection solar
  longitude, 28–42 km/s Vg. It has 1,515 converged paired events.
- The comparison core is a 5-degree spherical cone and 30–40 km/s Vg, evaluated
  on `original_gcrs/radiant`, then held fixed across original/recalibrated fits.
  It has **980** converged pairs, including **224 on December 12**.
- Source-catalogue acceptance and the original pulse masks remain explicit
  completeness boundaries. This run does not recover rejected raw detections.

Core day counts (Dec 5 through 16):
9, 9, 17, 32, 31, 33, 44, 224, 294, 203, 65, 19.

Relative to the previous archived-state moving selection of 932: 59 added,
11 removed. Of the additions, 33 had no fits in the old fixed-RA/Dec admitted
1263-event sample. There are **no additions on December 5–8**; do not claim
that removing the admission cut recovered early-day events. Among the broad
paired context on Dec 5–11, 55 points within 5 deg in longitude fail the full
angular cone, and another 22 inside the cone fail the speed bounds. The former
1D plot hid those conditions. The new equidistant offset plot shows the actual
5-degree circle and marks speed-only rejection separately.

## Code and invocation

- `rust/src/bin/support/geminid_window.rs`: shared spherical selection; tests
  cover time dependence, longitude wrap, RA/Dec independence, the joint
  two-coordinate cone and the separate speed cut.
- `maarsy_geminid_summary --input .../fits --moving-reference .../gmn_reference.h5
  --selection-state original_gcrs/radiant --output .../core`.
- `maarsy_wmpl_bundle --event-list .../core/radiant_history.h5` exports exactly
  the comparison sample. The 169 MiB native HDF5 bundle stays on Revontuli;
  only small summaries and plot/state inputs were copied locally.
- The final `maarsy_geminid_summary --calibration .../phase_calibration.h5`
  audit checked every produced fit's receiver-phase vector against the input
  calibration before selecting members. It passed with the identical 980-event
  core and zero excluded pairs. Reuse now also verifies phase vectors and
  safely handles an already-present admission-provenance attribute.
- `rust/catalogue_figures/src/selection.rs` produces the new selection audit,
  original/recalibrated scatter, and actual spherical-cone illustration.
- Figures retain native 11 pt type at 179.324 mm memo linewidth. Scientific
  provenance remains in code, comments and data metadata.

## Recomputed sensitivity results

All tests below use the same 980 events, including Dec 12; 2,940 selected
steering nonlinear fits all converged.

- Fixed speed: highest original-phase well-populated hourly median is
  35.832645 km/s. Recalibrated lambda/beta hourly spans measured:
  1.817206/1.385804 degrees; fixed speed: 1.852082/1.321119 degrees.
- IRI beta-bias span 0.004083 deg; corrected beta span 1.385822.
- Dense 110 km aurora: beta-bias span 0.072977; corrected span 1.435236.
- Dense 95 km aurora: beta-bias span 0.253258; corrected span 1.623275.
- Steering zero: RMS lambda/beta 0.470548/0.352168; spans 1.820342/1.385216.
- Beta minimum E=+0.10,N=-0.35: RMS 0.529496/0.231062; spans 2.166423/0.944842.
- Joint minimum E=+0.10,N=-0.20: RMS 0.496652/0.258878; spans 2.006018/1.084080.
  Beta RMS improvement ~34%, combined RMS improvement ~5%.
- Speed-only radiant sensitivity median 0.0979 deg/(km/s), central 95%
  0.0526–0.1667; apparent radiant elevation median 33.227 degrees.
- Secondary unmodified WMPL Orbit reference, same 980 states: zero errors,
  median Vg difference 0.051122 m/s, radiant separation 0.3036 arcsec.
  A missing Paramiko import dependency was installed in base conda; no WMPL
  scientific source was modified. Production processing remains Rust.

The catalogue's archived `slon` uses the orbit-epoch solar reference. These
new fitted radiants, including the steering scan, have ALWAYS recomputed
the solar longitude at the detection epoch via `Frames::radiant`; the
archived `slon` is not used in these plotted comparisons. The memo now states
that distinction explicitly. The steering RMS still uses direct hourly
medians without a fitted harmonic or trend model.

The suspected sidelobe/alias classifier remains a proposed method, not an
implemented or validated flagger; this selection correction does not change
that status or validate the discarded illustrative phase-surface plots.

The DATE-versus-radiant panels now require the selected-event fitted-state
inputs and show solid green apparent-radiant-elevation curves, with a legend
and right-axis ticks at 0, 45, 90 degrees in all four panels. Each phase case
uses its own ground-relative incoming velocity projected on station geodetic
up. Solid lines join available observed hourly medians. Elevation 0–90 degrees
is mapped into beta 18–22 degrees and SCE longitude -145 to -135 degrees,
above the selected detections. No dashed line styles are used in this figure.
Do not confuse this requested overlay with the existing LMST/elevation panels.
