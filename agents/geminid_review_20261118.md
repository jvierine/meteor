# December 2022 Geminid review

## Latest memo update, November 18 evening

### Ionospheric sensitivity test completed November 19 local time

### Beam-center offset scan, November 19

Completed `pointing_scan_20261119`: 1,249 offsets at 0.05 deg spacing inside
the exact total-tilt <=1 deg cone, 867 fixed events including all 212 selected
December 12 meteors. Never remove December 12 or change shower selection in
this comparison. Positive E/N offsets add sin(delta) to the physical receive
direction cosines and recompute positive up; range and Doppler stay fixed.
This is the beam-centering phase-gradient ambiguity, not a rotation applied
directly to the celestial radiants or a simulation of changing TX selection.

Grid uses the native full-trajectory Jacobian, with cached exact geocentric
conversion checked against Frames::radiant within 1e-6 deg for every event.
Objective: equal-hour RMS of direct hourly medians about their mean, bins
with >=5 events, no harmonic/trend fit. Beta optimum E=+0.05,N=-0.40 deg;
joint RMS optimum E=+0.10,N=-0.20 deg. Both, and zero, were verified with
full native nonlinear fits to the actual measured LOS/range/Doppler, original
pulse masks, capped SNR and range-gate SNR penalty, saved neutral profiles,
and the original height coefficients. All 2,601 fits converged.

Zero: RMS longitude/beta 0.48956/0.33714 deg, spans 1.72377/1.27880.
Beta optimum: RMS 0.55024/0.19473, spans 2.09813/0.76322.
Joint optimum: RMS 0.51001/0.23213, spans 1.91534/0.99368.
About 42% beta RMS reduction trades against worse longitude; best combined
RMS improves about 6%. This is a sensitivity diagnostic, not a determination
of true beam pointing. Zenith refits reproduce the original medians closely.

Read-only height reference is
`/mnt/data/juha/maarsy_phase_study/20261118_rust_mpi/geminids_20221216.h5`,
dataset `height_coefficients`; these coefficients are retained in scan.h5.
Only scan.h5, verification.h5 and plot inputs were transferred locally;
per-event grid and full-fit sidecars remain on Revontuli. The 16-rank native
user service `maarsy-geminid-pointing-scan-20261119` completed in 59.585 s
wall, 853.711 s CPU and 744.5 MB peak memory. No cron or tunnel was created.
Shared native sensitivity utilities are in study/sensitivity.rs; only its
own module declaration was staged, preserving the other chat's uncommitted
consensus module change. Scientific plots are ArticleLayout 11 pt.

### Ionospheric test details

Native executable `maarsy_refraction_test` generates hourly IRI profiles and
traces finite-target spherical cold-plasma rays. Final output is
`refraction_nonlinear_20261118` on Revontuli and locally (same result root).
The 288 native IRI-2016 profiles are in `refraction_20261118/iri_profiles.h5`.
The installed iri2016 indices ended in 2020 and were rejected; current indices
and the native Fortran driver were used from the prior IRI reference build.
The exact command inputs and the unsupported lower-altitude mask are retained
in the profile HDF5. No Python ran in this experiment.

All 867 events, including December 12, and every original fitted pulse are
retained. Read-only sources: `wmpl_bundle_dec05_16.h5` and `fits/`. Scalar
collisionless unmagnetized n^2=1-80.616384 Ne/f^2, f=53.5 MHz; spherical
Snell-invariant boundary solve from station to target only. Group range and
phase Doppler are distinct. Same native GCRS/MSIS drag-gravity propagation
and smooth capped-SNR position/phase objective; gate-SNR roughness term omitted
for these synthetic data. Geodetic height is approximated with a local
second-order Earth-curvature polynomial shared by both forward cases.
Jacobian start followed by bounded nonlinear refinement; all cases completed
without reaching the iteration limit. Approximate inverse parameter-bias
corrections are diagnostics, not new catalogue solutions.

Gaussian additions: sigma=8 km, peak 1e11 and 1e12 m^-3 at 110 km, and peak
1e12 at 95 km. Also retain artificial angle-only and group/phase-only
components for the latter; do not present them as physical ionospheres.
IRI beta-bias q2.5/50/97.5: -0.00502/-0.000936/+0.000167 deg.
Strong 110 km: -0.360/-0.0562/+0.0228 deg; strong 95 km:
-0.742/-0.252/+0.0567 deg. Angle-only 95 km beta bias is
+0.0091/+0.0305/+0.0570 deg, so most larger bias is dispersive range/Doppler.
Hourly beta-bias spans: IRI 0.003824, 110 km strong 0.073253, 95 km strong
0.252519 deg. Measured beta span 1.279692; estimated corrected spans
1.279667,1.228880,1.494467 deg, respectively. These stationary scenarios do
not remove the cycle. No inference of actual aurora or its temporal variation
is supported. Horizontal gradients, magnetoionic splitting, scintillation,
and Cas A calibration-ray effects are not modeled. The Doppler path
perturbation uses native one-way-delayed positions (approximately 0.3 ms
timing approximation), documented in HDF5.

Eight Rust MPI ranks under the user service
`maarsy-geminid-refraction-nonlinear-20261118` completed in 45.45 s wall,
244.08 s CPU, 1.3 GB peak memory. Only summary HDF5 and plot inputs were
copied back; the 210 MB source bundle stayed on Revontuli. Rustplotlib figures
`refraction_profiles` and `refraction_radiants` are article-sized at 11 pt.

The user explicitly requires INCLUDING December 12 even though it contributed
to phase calibration. Do not reintroduce an independent-date exclusion.
The current narrower reference selection is `dec05_16_strict_all`: 867 paired
events including 212 on December 12, versus 655 in the superseded excluded-day
experiment. `speed_strict_all_dec05_16` contains the corresponding updated
fixed-speed test. Upper original-phase hourly-median speed is 35.7417 km/s.
Measured/fixed recalibrated hourly spans are 1.7238/1.7749 deg in longitude
and 1.2797/1.2508 deg in latitude. The pattern remains. Angular speed
sensitivity is median 0.0992 deg/(km/s), 95% range 0.0529--0.1693.
The memo no longer calls this sample independent or discusses excluding
calibration dates. The older excluded-day results below are historical only.

The displayed range is now December 5--16: 1,263 broad paired events and
655 strict independent-date events (excluding calibration date December 12).
New results are in `dec05_16_full`, `dec05_16_independent`,
`audit/catalogue_dec05_16.h5`, and `wmpl_bundle_dec05_16.h5` (170,100 pulses).
The same-state WMPL check covers all 1,263 events; median Vg difference is
0.05145 m/s and radiant separation 0.3042 arcsec. This is not a fresh
independent WMPL trajectory fit or a full archived REBOUND-element comparison.

At the user's request the memo no longer uses the harmonic/trend fit or its
amplitudes. Figure summaries use direct hourly medians, centered by the overall
median only, with event-bootstrap intervals. Earlier harmonic products below
are retained as superseded experiments, not the current displayed result.
The orbit-lookback/solar-reference panel and the unverified public-catalogue
units-error discussion have been removed from the memo.

`speed_upper_hourly_dec05_16/speed_hypothesis.h5` retains the final 655 paired
fixed-speed counterfactuals. Both fitted directions and positions stay fixed,
with no refit/reselection. The reference 35.7384 km/s is the maximum of the
original-phase hourly median ground speeds over bins with at least ten
meteors. The user rejected the prior literal individual maximum 42.3542 km/s,
which is an outlying fit, as a representative Geminid speed. Do not restore
that comparison in the memo. Recalibrated direct hourly-median spans
(longitude, latitude) are (1.8438,1.0638) deg at measured speeds and
(1.8748,1.1296) at the final fixed reference. The daily pattern is essentially
unchanged. HDF5 retains exact
event radiants, epochs, bin medians and uncertainties; Rustplotlib renders
`geminid_fixed_speed.pdf`. The measured-speed recalculation matches the
existing paired radiant datasets within 1e-8 in their stored units.

The public comparison text describes MAARSY's REBOUND numerical propagation
and WMPL's analytic corrections, without implementation-language discussion.
One updated Zenodo catalogue file is planned; no Zenodo changes have been made.

Development is on `main`; the phase-calibration branch was fast-forwarded into
main and pushed. Preserve the unrelated local Python edits and the offloaded
`data` symlink; do not stage the apparent data-file deletions.

The published comparison is the original-pulse-mask baseline, not the ongoing
consensus-mask experiment. Its fitter was built from clean main at 848a1fc.
The preserved executable SHA-256 is
`1171a8d899004253aff27fe804d0323755fcb21dc4b13474f50286286f1f17c7`.
Both receiver-phase cases use the same re-imaging procedure and original pulse
mask. Do not identify these refits with the original archived orbit catalogue.

## Access and products

Use the direct VPN route from the global AGENTS instructions:
`ssh -o ProxyJump=none -o ProxyCommand=none -o ControlPath=none -o BatchMode=yes j@revontuli.uit.no`.
No reverse tunnel or cron job was created. The bounded MPI runs used 32 ranks
under user systemd services; the WMPL observation export used one core.

The clean main deployment is `/home/j/src/meteor_geminid_review` on Revontuli.
GitHub access from that host was unavailable; code was deployed with a normal
Git push over direct SSH into this clean checkout using updateInstead.
Data were copied with rsync without permissions/ownership preservation.

Remote products are under
`/mnt/data/juha/maarsy_phase_study/geminid_review_dec2022_20261118`:

- `fits`: December 8--16, 12,981 accepted source events; one Earth-bound
  source state is recorded in an error file. There are 1,203 paired Geminids.
- `extended_full`: 10-degree, 28--42 km/s reference selection.
- `extended_independent`: 5-degree, 30--40 km/s reference selection, excluding
  calibration date December 12. There are 640 paired events.
- `audit/catalogue_dec08_16.h5`: corrected catalogue columns, explicit units,
  legacy values and excluded-event diagnostics. 1,201 catalogue-state Geminids
  contribute to its speed/epoch summaries; this is distinct from the per-event
  refit sample, and the catalogue can be stale relative to event states.
- `catalogue_epochs_2016_2023.h5`: 81 monthly groups, 1,403,407 finite orbit
  epochs, original row order, event names, detection time and `kep_t0`.
- `wmpl_bundle_dec08_16.h5`: 1,203 events and 162,072 pulses; raw visibilities,
  uncertainties, measured range/Doppler, timing, original masks, original and
  calibrated LOS, calibration corrections and fitted states/covariances.
  This approximately 200 MB observation bundle remains on Revontuli.
- `wmpl_bundle_dec08_16.wmpl_input.json`: small Rust-emitted interchange for
  the secondary Python reference. The HDF5 bundle remains the science product.

Local data and figures use the matching `results/` directory. Earlier
December 12--16 pilots and summaries are retained but are superseded by the
extended products for this memo.

## Scientific findings

`vels` is fitted ground-relative speed at voltage epoch t0, not Vg. The initial
detection time can be slightly later and is retained separately. True
two-body detected-state Vg and finite-distance orbit-epoch relative speed are
separate fields; above-atmosphere extrapolation is separate again.

The archived helper passes AU semimajor axes as metres and uses a north-based
azimuth convention. The native literal-call reproduction matches December
slon within about 3.3e-5 degrees. Do not describe this monthly field as ordinary
lambda-minus-solar-longitude, or presume a separately generated public export
uses exactly the same field mapping. Original catalogues were not modified.

The solar-reference epoch difference is real: median 12.47 h and 0.528 degrees.
The calibration does not eliminate the diurnal latitude variation. Beam
centering is an imposed pointing constraint, not independent absolute proof.
The December 8--11 and 13--16 independent sample has daily amplitudes
0.630 to 0.487 degrees in longitude, and 0.527 to 0.609 in latitude, comparing
original and calibrated phases with GCRS propagation. Event bootstrap uses
identical resampling indices across cases; systematic errors are excluded.

## Secondary WMPL check

WMPL checkout: `/Users/jvi019/src/WesternMeteorPyLib`, unmodified commit
`2d51ef30a6efc34c1af873efc900252732dc2fd5`. Use base conda. The wrapper is
`rust/reference/wmpl_orbit_check.py`; it reads JSON only, not HDF5, and does not
modify or translate WMPL. An existing DE430 kernel is supplied explicitly.

For the same ECEF fitted states, rotate into WMPL's equatorial frame of date,
then call calcOrbit with stations_fixed=True and rotation_correction=True.
WMPL performs the rotation correction exactly once. Its zenithal-attraction
step is the closed-form two-body correction, preserving azimuth. The extended
comparison has no failures; calibrated-case median differences are 0.0514 m/s
in Vg and 0.303 arcsec in radiant direction. This is not an independent WMPL
trajectory fit: the stock trajectory solver requires two physical stations.

The standalone Python example printed in the memo was extracted and executed
successfully. Production processing and HDF5 I/O remain Rust.

## Memo publication

The planned Zenodo delivery is one updated catalogue file on the existing
record, not a separate v2 file or public sidecars. Planned column names are
`speed_ground_km_s`, `speed_geocentric_km_s`, and `kep_t0_unix` (UTC Unix
seconds at the orbit epoch, not detection). Peter requested either this orbit
epoch or slon referred to detection time; the memo now promises detection-time
referenced `slon_detection_deg` as well as the explicit orbit epoch. No extra detection-time
column was requested by that sentence. The printed WMPL example takes fitted-state variables directly;
do not include JSON loading or interchange-file instructions in the memo.
Displayed calibration comparisons contain only original and recalibrated GCRS
cases. Calibration figures show the central +/-7.5 degree beam region;
receiver phase corrections are radians, while beam-center angles remain degrees.
The existing Cassiopeia A radio-source calibration is the primary calibration,
expected to be accurate (Renkwitz et al. 2012; Chau et al. 2014). The Chau and
Clahsen meteor calibration is a secondary check, conditional on the meteor
distribution being centered on the radar beam. Keep this assumption explicit.

The exact UiT style and seal come from `jvierine/uit-memo-style`, commit
`06dd4b15d32ddeaf06f6c9df583079b84f494c87`, vendored without edits. Rendered
provenance is disabled. Figures use ArticleLayout at 179.324 mm manuscript
linewidth and 11 pt body text; include generated TeX contracts without scaling.

The Overleaf project is `67e129f221687be27ce5903f`; a clean independent clone
is `/Users/jvi019/src/maarsy_catalogue_geminid_memo`. Do not overwrite the dirty
older catalogue-paper checkout or the existing phase memo. The new root is
`memo_geminid_velocity_radiants.tex`, with assets confined to `geminid_memo/`.
The Overleaf canonical branch is master; meteor development remains on main.
